"""Works since 2008 that acknowledge an NIH award of a scientist without a linked author record and carry an author of the same name key.

    [LINKDIR=linkall] uv run python -I ack_scan.py TASK NTASKS   ->  LINKDIR/hits_TASK.parquet (pi_id, oa_id, work_id, afn = first name on the author record)
The rule of the first build of the links (works acknowledging the PI's own award, same surname and first initial); works from 2008 instead of 2012."""
import glob, os, sys, time
import duckdb, numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import OPENALEX, T
from link_common import NIH_FUNDER, core_of, name_key, norm
task, ntask = int(sys.argv[1]), int(sys.argv[2])
files = sorted(glob.glob(f"{OPENALEX}/data/parquet/works/*/*.parquet"))
size = {f: os.path.getsize(f) for f in files}
bins = [[0, []] for _ in range(ntask)]
for f in sorted(files, key=lambda f: -size[f]):
    b = min(bins, key=lambda b: b[0]); b[0] += size[f]; b[1].append(f)
mine = bins[task][1]
LD = os.environ.get("LINKDIR", "link2")
tg = pd.read_parquet(f"{T}/{LD}/targets.parquet")[["pi_id", "core", "key"]].drop_duplicates()
cores, keys = set(tg.core), set(tg.key)
con = duckdb.connect(); con.execute("SET threads TO 8; SET memory_limit='40GB'; SET preserve_insertion_order=false")
t0, out, n_ack = time.time(), [], 0
for k, f in enumerate(mine):
    d = con.execute(f"""SELECT replace(id, 'https://openalex.org/', '') AS work_id,
            list_transform(list_filter(awards, lambda x: regexp_matches(coalesce(x.funder_display_name, ''), '{NIH_FUNDER}')), lambda x: lower(x.funder_award_id)) AS aw,
            list_transform(authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')) AS aid,
            list_transform(authorships, lambda x: x.author.display_name) AS an
        FROM read_parquet('{f}') WHERE publication_year >= 2008 AND len(awards) > 0
          AND len(list_filter(awards, lambda x: regexp_matches(coalesce(x.funder_display_name, ''), '{NIH_FUNDER}'))) > 0""").df()
    n_ack += len(d)
    if not len(d):
        continue
    a = d[["work_id", "aw"]].explode("aw").dropna()
    u = pd.Series(a["aw"].unique())
    cm = dict(zip(u, u.map(core_of)))
    a["core"] = a["aw"].map(cm)
    a = a[a["core"].isin(cores)][["work_id", "core"]].drop_duplicates()
    if not len(a):
        continue
    d = d[d.work_id.isin(set(a.work_id))]
    au = pd.DataFrame({"work_id": np.repeat(d.work_id.values, d.aid.map(len).values), "oa_id": np.concatenate(d.aid.values), "name": np.concatenate(d.an.values)}).dropna()
    un = pd.Series(au["name"].unique())
    km = {n: name_key(n, (norm(n).split() or [""])[-1]) for n in un}
    au["key"] = au["name"].map(km)
    au = au[au["key"].isin(keys)].copy()
    au["afn"] = au["name"].map({n: (norm(n).split() or [""])[0] for n in au["name"].unique()})
    h = a.merge(au[["work_id", "oa_id", "key", "afn"]], on="work_id").merge(tg, on=["core", "key"])
    out.append(h[["pi_id", "oa_id", "work_id", "afn"]].drop_duplicates(["pi_id", "oa_id", "work_id"]))
    if k % 25 == 0:
        print(k, f"{time.time() - t0:.0f}s", "NIH-acknowledging works", n_ack, "| hits", sum(len(x) for x in out), flush=True)
H = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["pi_id", "oa_id", "work_id", "afn"])
H.to_parquet(f"{T}/{LD}/hits_{task:02d}.parquet", index=False)
print("done | files", len(mine), "| NIH-acknowledging works", n_ack, "| hits", len(H), "| persons", H.pi_id.nunique(), f"| {time.time() - t0:.0f}s", flush=True)
