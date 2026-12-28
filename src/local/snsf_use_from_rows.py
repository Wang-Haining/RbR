"""The SNSF test for use (Fig. 4c and the other estimates of its table), from the stored rows.

    uv run python -I src/local/snsf_use_from_rows.py <use_rows_past.parquet> <out.csv>

One row is a grant and a unit of a council member, as built by snsf_use.py with SNSF_PAST=1. The estimates are those of
snsf_use.py: its list of estimates, its model and its resamples.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snsf_use import SPECS, estimate, runs_of  # noqa: E402

table, est = pd.read_parquet(sys.argv[1]), []
for label, col, level in SPECS:
    rows = table[table["level"] == label]
    for name, outcome, d in runs_of(rows, col, level):
        est.append({"level": label, "outcome": name, "resampled": "units"} | estimate(d, outcome, "cluster"))
    if level == "exact":
        r = estimate(rows, "co", "round")
        est.append({"level": label, "outcome": "co-applicant", "resampled": "division-rounds"} | r)
E = pd.DataFrame(est).round(3)
E.to_csv(sys.argv[2], index=False)
print(
    E[["level", "outcome", "grants", "estimate_per_1000", "lo_per_1000", "hi_per_1000"]].to_string(
        index=False
    )
)
