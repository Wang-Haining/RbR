"""Panel fit of panels of three as a percentile of the roster, before and after one institution leaves.

    uv run python -I src/panelfit_pc.py FUNDER by_application.parquet out.csv

A reviewer's percentile is the share of the roster's fit scores below the reviewer's (ties count half), and a
panel's percentile is the mean over its members, on the fixed panels of panelfit_eval.py. Rows: the costliest
institution among those that hold a candidate (maxc) and one of those institutions at random (cmean), for the
main variant (NIH `main`; BBSRC, MRC and SNSF `all`) and panels of three. Columns: applications, mean
percentile before and after, mean fall in percentile points."""

import sys

import pandas as pd

funder, src, out = sys.argv[1:4]
d = pd.read_parquet(src, columns=["variant", "k", "route", "fix_pc", "panel_pc"])
d = d[(d["variant"] == {"NIH": "main"}.get(funder, "all")) & (d["k"] == "3")].dropna(subset=["fix_pc"])
rows = []
for route in ("maxc", "cmean"):
    x = d[d["route"] == route]
    before, fall = x["panel_pc"].mean(), x["fix_pc"].mean()
    rows.append((funder, route, len(x), before, before - fall, fall))
pd.DataFrame(rows, columns=["funder", "route", "n", "before", "after", "fall"]).to_csv(out, index=False)
