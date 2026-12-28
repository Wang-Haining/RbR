"""Counts for the sample flow of the NIH test for use: the applications of the study, the first meeting of the test
and the applicant institution, with the filters of strategic_full.py.

    uv run python -I src/build/use_flow_counts.py

Writes out/collab_timing/use_flow.csv."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import IN, OUT  # noqa: E402

CANON = json.loads((IN / "canon.json").read_text())
ror = cc.load_ror()
r = cc.load_rosters(ror)
a = cc.load_awards(ror, cc.load_meetings())
a["akey"] = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
a["cid"] = a["akey"].map(lambda k: CANON.get("A:" + k, ""))
P = pd.read_parquet(
    OUT / "pairs_full.parquet", columns=["project_num", "person", "pi_is_reviewer", "temp", "mdate"]
)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
bs = a.set_index("project_num")["budget_start"]
late = set(P.loc[pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(bs)), "project_num"])
print(
    "awards loaded",
    len(a),
    "| in pairs",
    a["project_num"].isin(set(P["project_num"])).sum(),
    "| a PI is a standing reviewer",
    len(drop),
    "| meeting on or after the budget start",
    len(late),
    "| both",
    len(drop & late),
)
a = a[a["project_num"].isin(set(P["project_num"]) - drop - late)]
rmin, rmax = r["date"].min(), r["date"].max()
Y = pd.DateOffset(years=1)
print("study", len(a), "| rosters", rmin.date(), "to", rmax.date())
early = a["mdate"] < rmin + 3 * Y
w = a[~early]
print(
    "before the window",
    int(early.sum()),
    "| in the window",
    len(w),
    w["mdate"].min().date(),
    w["mdate"].max().date(),
)
c = w[w["cid"] != ""]
print("applicant institution not joined", len(w) - len(c), "| left", len(c))
pd.Series(
    {
        "study": len(a),
        "before_window": int(early.sum()),
        "in_window": len(w),
        "applicant_institution_not_joined": len(w) - len(c),
        "window_start": str(w["mdate"].min().date()),
        "window_end": str(w["mdate"].max().date()),
    },
    name="value",
).rename_axis("key").to_csv(OUT / "collab_timing" / "use_flow.csv")
