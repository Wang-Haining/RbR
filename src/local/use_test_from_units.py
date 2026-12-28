"""The NIH test by attendance (Extended Data Table 4), from the stored units.

    uv run python -I src/local/use_test_from_units.py <units.parquet> <out dir>

One row is an application and the institution of a reviewer, as stored by build/strategic_full.py. Writes the shares by
group and band of fit (hit_rates.csv) and the estimates (use_test.csv). The model is lpm() of that script, taken from its
source because the script reads the linked tables when it runs.
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "build" / "strategic_full.py"
tree = ast.parse(SRC.read_text())
tree.body = [n for n in tree.body if getattr(n, "name", "") == "lpm"]
ns = {"np": np, "pd": pd, "DRY": False}
exec(compile(tree, str(SRC), "exec"), ns)

units, out = pd.read_parquet(sys.argv[1]), Path(sys.argv[2])
rate = units.groupby(["unit", "band"])["hit"].agg(["size", "sum"])
rate["per_1000"] = 1000 * rate["sum"] / rate["size"]
rate.to_csv(out / "hit_rates.csv")
T = ns["lpm"](units)
T.to_csv(out / "use_test.csv", index=False)
print(T[T["term"].str.startswith("on:")].round(2).to_string(index=False))
