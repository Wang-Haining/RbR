"""The two ways of excluding the highest-fit reviewer by adding one team member, on the ranked applications
where both can be counted.

    uv run python -I src/collab_aim_joined.py

A candidate team member at the reviewer's institution can be found only when that institution is joined to
NIH's award records: an application whose highest-fit reviewer's institution is not joined counts as having
none (build/strategic_full.py), while a recent collaborator of that reviewer can still be found
(build/collab_aim.py). This script keeps the applications whose highest-fit reviewer's institution is joined
and gives, for that reviewer, the share with a candidate at the institution (inst), the share with a recent
collaborator who is a candidate (col) and the difference in percentage points (inst_minus_col). Intervals
resample study sections (2,000 draws, seed 42).

Reads work/out/open/collab_aim/by_application.parquet and
work/out/open/strategic_B_past_school/loophole_by_application.parquet. Writes
work/out/open/collab_aim/joined.csv."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT_PAST  # noqa: E402

DRAWS = 2000
COLS = ["inst", "col", "inst_minus_col"]

B = pd.read_parquet(OUT_PAST / "collab_aim/by_application.parquet").set_index("project_num")
L = pd.read_parquet(OUT_PAST / "strategic_B_past_school/loophole_by_application.parquet")
L = L.set_index("project_num")
assert len(B) == len(L) and set(B.index) == set(L.index), "the two tables hold different ranked applications"
L = L.loc[B.index]
assert (L["reachable"].to_numpy(bool) == B["inst"].to_numpy(bool)).all(), "the institutional flag differs"
joined = L["target_linked"].to_numpy(bool)
assert not B.loc[~joined, "inst"].any(), "an institution that is not joined holds a candidate"

J = B.loc[joined, ["inst", "col", "code"]].astype({"inst": float, "col": float})
J["inst_minus_col"] = J["inst"] - J["col"]
g = J.groupby("code")
s, n = g[COLS].sum().to_numpy(), g.size().to_numpy()
d = np.random.default_rng(42).integers(0, len(n), size=(DRAWS, len(n)))
q = np.percentile(100 * s[d].sum(1) / n[d].sum(1)[:, None], [2.5, 97.5], axis=0)
res = pd.DataFrame(
    {"n": len(J), "ranked": len(B), "pct": 100 * s.sum(0) / n.sum(), "lo95": q[0], "hi95": q[1]},
    index=pd.Index(COLS, name="measure"),
)
res.round(4).to_csv(OUT_PAST / "collab_aim/joined.csv")
print(
    f"ranked {len(B)} | highest-fit reviewer's institution joined {len(J)} | not joined "
    f"{int((~joined).sum())}, of which with a recent collaborator {int(B.loc[~joined, 'col'].sum())}"
)
print(res.round(2).to_string())
