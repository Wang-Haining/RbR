"""Slim copy of the works found by copi_works_scan.py: the affiliation strings, to tell campuses apart.

    uv run python -I src/build/copi_works_slim.py [known]

Reads out/copi_works[_known]/part_*.parquet and writes out/copi_works_slim[_known].parquet.
"""

import glob
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import OUT  # noqa: E402

K = "_known" if sys.argv[1:] == ["known"] else ""
w = pd.concat(
    [
        pd.read_parquet(f, columns=["tkey", "route", "wid", "pd", "dn", "insts", "ras"])
        for f in sorted(glob.glob(f"{OUT}/copi_works{K}/part_*.parquet"))
    ],
    ignore_index=True,
)
w = w.drop_duplicates(["tkey", "route", "wid"])
w["inst_names"] = w["insts"].map(lambda v: [i.get("display_name") for i in v] if v is not None else [])
w["ras"] = w["ras"].map(lambda v: list(v) if v is not None else [])
w.drop(columns=["insts"]).to_parquet(f"{OUT}/copi_works_slim{K}.parquet", index=False)
print(len(w))
