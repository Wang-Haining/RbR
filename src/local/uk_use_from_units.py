"""The test for use at BBSRC and MRC with former members as the comparison, from the stored units.

    uv run python -I src/local/uk_use_from_units.py <units.parquet> <estimates.csv>

One row is an application and an organization with a committee member, as stored by uk_unified/uk_use_unified.py with
UKU_PAST=1. The estimates are those of its estimates(), taken from its source because that script reads the linked tables
when it runs.
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "uk_unified" / "uk_use_unified.py"
NAMES = {"SEED, DRAWS", "BANDS", "YS", "EST", "fifths", "variant", "in_model", "fit", "estimates"}


def name(node: ast.stmt) -> str:
    if isinstance(node, ast.Assign):
        return ast.unparse(node.targets[0]).strip("()")
    return ast.unparse(node.target) if isinstance(node, ast.AnnAssign) else getattr(node, "name", "")


tree = ast.parse(SRC.read_text())
tree.body = [n for n in tree.body if name(n) in NAMES]
assert len(tree.body) == len(NAMES)
ns = {"np": np, "pd": pd, "PAST": True}
exec(compile(tree, str(SRC), "exec"), ns)

units = pd.read_parquet(sys.argv[1])
units = {(c, x): ns["variant"](units, c, x) for c in ("meeting", "page") for x in ("ex_any", "ex_20")}
E = ns["estimates"](units)
E.round(3).to_csv(sys.argv[2], index=False)
main = E.query(
    "comparison == 'meeting' and sample == 'all funded' and variant == 'main' and controls and not org_fe"
)
main = main[main["exclusion"].str.contains("main") & (main["outcome"] == "coi")]
print(main[["funder", "n_apps", "n_meetings", "per_1000", "lo", "hi"]].to_string(index=False))
