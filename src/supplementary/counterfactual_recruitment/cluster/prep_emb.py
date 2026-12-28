"""One matrix of SPECTER2 vectors for the papers of tab/papers.parquet: stored vectors (work/emb/specter2) and new ones (emb/new-*).

    uv run python -I prep_emb.py   ->  emb/all.npy (float16, one row per work, last row zeros), emb/all_ids.parquet (work_id, row, found)
"""
import glob, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T, W
t0 = time.time()
need = pd.read_parquet(f"{T}/tab/papers.parquet", columns=["work_id"])["work_id"].drop_duplicates().sort_values().reset_index(drop=True)
row = pd.Series(np.arange(len(need), dtype=np.int64), index=need.values)
M = np.lib.format.open_memmap(f"{T}/emb/all.npy", mode="w+", dtype=np.float16, shape=(len(need) + 1, 768))
found = np.zeros(len(need), dtype=bool)
src = np.zeros(len(need), dtype=np.int8)
files = sorted(glob.glob(f"{W}/emb/specter2/works-*.parquet")) + sorted(glob.glob(f"{T}/emb/new-*.parquet"))
for f in files:
    pf = pq.ParquetFile(f)
    n = 0
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg)
        r = row.reindex(tb.column("id").to_pandas().values).values
        ok = ~np.isnan(r)
        if ok.any():
            v = tb.column("embedding").combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 768)
            ri = r[ok].astype(np.int64)
            M[ri] = v[ok]
            found[ri] = True
            src[ri] = 2 if "/new-" in f else 1
            n += int(ok.sum())
    print(f.split("/")[-1], "rows used", n, f"{time.time() - t0:.0f}s", flush=True)
M[len(need)] = 0
M.flush()
nrm = np.linalg.norm(M[: min(len(need), 200000)].astype(np.float32), axis=1)
pd.DataFrame({"work_id": need.values, "row": np.arange(len(need)), "found": found, "src": src}).to_parquet(f"{T}/emb/all_ids.parquet", index=False)
print("works needed", len(need), "| with a vector", int(found.sum()), "| stored", int((src == 1).sum()), "| new", int((src == 2).sum()), "| missing", int((~found).sum()),
      "| norm of the first rows with a vector: min", round(float(nrm[found[: len(nrm)]].min()), 4), "max", round(float(nrm.max()), 4), f"| {time.time() - t0:.0f}s", flush=True)
