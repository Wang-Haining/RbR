"""Embed reviewer papers and applications with SPECTER2 (base + proximity adapter) or MedCPT (article
encoder).

    uv run python -I src/build/embed_full.py MODEL SHARD NSHARDS        MODEL in {specter2, medcpt}

Papers: reviewer works that are research articles or preprints with at most 50 authors, published 2008 on.
Text is the title and the abstract rebuilt in word order from OpenAlex's inverted index. Applications:
RePORTER title and abstract (shard 0 only). Output: {G}/emb/{MODEL}/works-{SHARD}.parquet and apps.parquet
with (id, embedding float16[768]), unit length."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import EMB, IN  # noqa: E402

MODEL, SHARD, NSHARDS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = EMB / MODEL
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")


def abstract(inv) -> str:
    if not isinstance(inv, str) or not inv:
        return ""
    try:
        d = json.loads(inv)
    except ValueError:
        return ""
    pos = sorted((p, w) for w, ps in d.items() for p in ps)
    return " ".join(w for _, w in pos)


if MODEL == "specter2":
    from adapters import AutoAdapterModel

    tok = AutoTokenizer.from_pretrained(
        "allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83"
    )
    model = AutoAdapterModel.from_pretrained(
        "allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83"
    )
    model.load_adapter(
        "allenai/specter2",
        source="hf",
        load_as="specter2",
        set_active=True,
        revision="2081559630a80fc5851d8f798a05ba81e9468089",
    )
    assert list(model.active_adapters.flatten()) == ["specter2"]
else:
    tok = AutoTokenizer.from_pretrained(
        "ncbi/MedCPT-Article-Encoder", revision="d05a736da4bb84ee4057b7f7999485be6ed85465"
    )
    model = AutoModel.from_pretrained(
        "ncbi/MedCPT-Article-Encoder", revision="d05a736da4bb84ee4057b7f7999485be6ed85465"
    )
model.eval().to(dev)


def encode(titles, abstracts):
    out = []
    order = np.argsort([len(t) + len(a) for t, a in zip(titles, abstracts, strict=False)])
    for s in range(0, len(order), 256):
        idx = order[s : s + 256]
        if MODEL == "specter2":
            text = [titles[i] + tok.sep_token + abstracts[i] for i in idx]
            enc = tok(
                text,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
                return_token_type_ids=False,
            )
        else:
            enc = tok(
                [[titles[i], abstracts[i]] for i in idx],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v = model(**enc).last_hidden_state[:, 0, :]
        out.append((idx, F.normalize(v.float(), dim=1).half().cpu().numpy()))
    emb = np.zeros((len(titles), 768), dtype=np.float16)
    for idx, v in out:
        emb[idx] = v
    return emb


def write(path, ids, emb):
    pq.write_table(
        pa.table(
            {
                "id": pa.array(ids),
                "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 768),
            }
        ),
        path,
        compression="zstd",
    )


w = pq.read_table(
    OUT / "reviewer_works.parquet",
    columns=["work_id", "type", "authors_count", "publication_year", "title", "abstract_inverted_index"],
).to_pandas()
w = w[
    w["type"].isin(["article", "preprint"])
    & (w["authors_count"].fillna(0) <= 50)
    & (w["publication_year"] >= 2008)
].drop_duplicates("work_id")
w = w.sort_values("work_id").iloc[SHARD::NSHARDS]
titles = w["title"].fillna("").tolist()
abstracts = [abstract(x) for x in w["abstract_inverted_index"]]
write(OUT / f"works-{SHARD}.parquet", w["work_id"].tolist(), encode(titles, abstracts))
if SHARD == 0:
    a = (
        pq.read_table(IN / "awards.parquet", columns=["project_num", "title", "abstract"])
        .to_pandas()
        .drop_duplicates("project_num")
    )
    write(
        OUT / "apps.parquet",
        a["project_num"].tolist(),
        encode(a["title"].fillna("").tolist(), a["abstract"].fillna("").tolist()),
    )
(OUT / f"done-{SHARD}.txt").write_text(f"works {len(w)}\n")
