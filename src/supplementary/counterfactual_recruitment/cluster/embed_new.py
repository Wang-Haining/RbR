"""SPECTER2 vectors (base + proximity adapter, the revisions of build/embed_full.py) for scanned works that have no stored vector.

    uv run python -I embed_new.py SHARD NSHARDS   ->  emb/new-PART.parquet (id, embedding float16[768], unit length), one per scanned part

Text is the title and the abstract rebuilt in word order, as in embed_full.py. Gate: 500 works that have a stored vector are embedded again
and compared with the stored one. Works dated outside any five-year window of the study (before 2008-10-01 or after 2025-11-05) are skipped."""
import glob, json, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
import torch, torch.nn.functional as F
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T, W
SHARD, NSHARDS = int(sys.argv[1]), int(sys.argv[2])
dev = torch.device("cuda")
t0 = time.time()


def abstract(inv) -> str:
    if not isinstance(inv, str) or not inv:
        return ""
    try:
        d = json.loads(inv)
    except ValueError:
        return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in d.items() for p in ps))


tok = AutoTokenizer.from_pretrained("allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83")
model = AutoAdapterModel.from_pretrained("allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83")
model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True, revision="2081559630a80fc5851d8f798a05ba81e9468089")
assert list(model.active_adapters.flatten()) == ["specter2"]
model.eval().to(dev)


def encode(titles, abstracts):
    out = []
    order = np.argsort([len(t) + len(a) for t, a in zip(titles, abstracts, strict=False)])
    for s in range(0, len(order), 256):
        idx = order[s : s + 256]
        enc = tok([titles[i] + tok.sep_token + abstracts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt", return_token_type_ids=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v = model(**enc).last_hidden_state[:, 0, :]
        out.append((idx, F.normalize(v.float(), dim=1).half().cpu().numpy()))
    emb = np.zeros((len(titles), 768), dtype=np.float16)
    for idx, v in out:
        emb[idx] = v
    return emb


stored = {}
for f in sorted(glob.glob(f"{W}/emb/specter2/works-*.parquet")):
    stored[f] = set(pq.read_table(f, columns=["id"]).column("id").to_pylist())
have = set().union(*stored.values())
print("stored vectors", len(have), f"{time.time() - t0:.0f}s", flush=True)
done = set()        # works embedded in an earlier call are not embedded again
for f in sorted(glob.glob(f"{T}/emb/new-*.parquet")):
    done |= set(pq.read_table(f, columns=["id"]).column("id").to_pylist())
print("vectors of earlier passes", len(done), f"{time.time() - t0:.0f}s", flush=True)
parts = sorted(glob.glob(f"{T}/works/part_*.parquet"))
GATED = False
import os
for k, f in enumerate(parts):
    if k % NSHARDS != SHARD:
        continue
    name = f.split("/")[-1].replace("part_", "new-")
    if os.path.exists(f"{T}/emb/{name}"):
        print(name, "exists, skipped", flush=True)
        continue
    w = pq.read_table(f, columns=["work_id", "publication_date", "title", "abstract_inverted_index"]).to_pandas().drop_duplicates("work_id")
    d = w["publication_date"].astype("datetime64[ns]")
    w = w[(d >= np.datetime64("2008-10-01")) & (d <= np.datetime64("2025-11-05"))]
    old = w["work_id"].isin(have)
    if not GATED and old.any():  # gate, on the first part this run embeds
        GATED = True
        g = w[old].sort_values("work_id").iloc[:: max(1, int(old.sum()) // 500)].head(500)
        e = encode(g["title"].fillna("").tolist(), [abstract(x) for x in g["abstract_inverted_index"]]).astype(np.float32)
        ref = {}
        for sf, ids in stored.items():
            need = [i for i in g["work_id"] if i in ids]
            if need:
                tb = pq.read_table(sf, filters=[("id", "in", need)])
                ref.update(dict(zip(tb.column("id").to_pylist(), np.stack(tb.column("embedding").to_numpy(zero_copy_only=False)), strict=True)))
        cos = np.array([float(e[i] @ ref[x].astype(np.float32)) for i, x in enumerate(g["work_id"]) if x in ref])
        print(f"gate: {len(cos)} stored works embedded again, cosine min {cos.min():.4f}, 1st percentile {np.quantile(cos, 0.01):.4f}, median {np.median(cos):.4f}", flush=True)
        assert np.median(cos) > 0.999 and np.quantile(cos, 0.01) > 0.99
    w = w[~old & ~w["work_id"].isin(done)].sort_values("work_id")
    titles = w["title"].fillna("").tolist()
    abstracts = [abstract(x) for x in w["abstract_inverted_index"]]
    emb = encode(titles, abstracts)
    pq.write_table(pa.table({"id": pa.array(w["work_id"].tolist()), "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 768)}), f"{T}/emb/tmp-{name}", compression="zstd")
    os.replace(f"{T}/emb/tmp-{name}", f"{T}/emb/{name}")
    print(name, "works", len(w), "| stored already", int(old.sum()), "| with abstract text", int(sum(bool(a) for a in abstracts)), "| empty title", int(sum(not t for t in titles)), f"| {time.time() - t0:.0f}s", flush=True)
open(f"{T}/emb/done-{SHARD}.txt", "w").write("ok\n")
