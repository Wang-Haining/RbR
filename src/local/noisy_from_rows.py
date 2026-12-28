"""The cost to the NIH panel when assignment does not follow fit exactly, from the stored rows.

    uv run python -I src/local/noisy_from_rows.py <noisy_by_application.parquet> <loophole_by_application.parquet> <out.csv>

One row is an application, a way of forming the panel and a route, as stored by panelfit_noisy.py; the second table
gives the study section of each application. The shares and intervals are those of table() of that script, taken from its
source because the script reads the linked tables when it runs.
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "panelfit_noisy.py"
NAMES = {"NOISY", "VARIANTS", "DRAWS", "draws", "share", "table"}
tree = ast.parse(SRC.read_text())
tree.body = [
    n
    for n in tree.body
    if getattr(n, "name", "") in NAMES or isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in NAMES
]
assert len(tree.body) == len(NAMES)
ns = {"np": np, "pd": pd}
exec(compile(tree, str(SRC), "exec"), ns)

sections = pd.read_parquet(sys.argv[2]).set_index("project_num")["code"]
T = ns["table"](pd.read_parquet(sys.argv[1]), sections)
T.to_csv(sys.argv[3], index=False)
print(T[T["route"] == "B"][["variant", "n", "pct", "lo", "hi"]].round(1).to_string(index=False))
