"""Counts behind the Data section of Methods: ROR coverage and the award-to-meeting sample flow.

    uv run python -I src/build/data_counts.py

Reads the assembled inputs (in/rosters.csv, in/meetings.csv, in/awards.parquet, in/ror_cache.json) and writes
out/data_counts.csv. The cycle rule is the one in coi_common.load_awards.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, OUT  # noqa: E402

OUT_CSV = OUT / "data_counts.csv"
with open(IN / "ror_cache.json") as fh:
    ror = json.load(fh)
out = {}

r = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("")
key = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
rule = key.map(lambda k: ror.get(k, {}).get("rule", ""))
out["roster_seats"] = len(r)
out["mail_reviewer_seats"] = int((r["section"] == "MAIL REVIEWER").sum())
out["roster_ror_%"] = 100 * (rule == "ror").mean()
out["roster_place_%"] = 100 * rule.isin(["place", "place2"]).mean()

a = pd.read_parquet(IN / "awards.parquet").drop_duplicates("project_num").copy()
org = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
arule = org.map(lambda k: ror.get(k, {}).get("rule", ""))
out["awards_standing"] = len(a)
out["awards_ror_%"] = 100 * (arule == "ror").mean()
out["awards_place_%"] = 100 * arule.isin(["place", "place2"]).mean()

n, st = (
    pd.to_datetime(a["notice"]),
    pd.to_datetime(a["budget_start"]),
)  # start of the current competing segment
m, y, sm = n.dt.month, n.dt.year, st.dt.month
a["cyc"], a["cyc_year"] = 0, 0
rules = [
    (m.isin([10, 11, 12]), 2, y),
    (m.isin([1, 2, 3]) & sm.between(4, 9), 6, y - 1),
    (m.isin([1, 2, 3]) & ~sm.between(4, 9), 2, y - 1),
    (m.isin([4, 5]), 6, y - 1),
    ((m == 6) & (sm >= 7), 10, y - 1),
    ((m == 6) & (sm < 7), 6, y - 1),
    (m.isin([7, 8, 9]), 10, y - 1),
]
for mask, c, yy in rules:
    a.loc[mask, "cyc"], a.loc[mask, "cyc_year"] = c, yy[mask]
mt = pd.read_csv(IN / "meetings.csv", dtype={"agenda": str}).rename(columns={"code": "srg_key"})
mt["ambiguous"] = mt["ambiguous"].astype(str) == "True"
k = ["srg_key", "cyc", "cyc_year"]
one = mt[~mt["ambiguous"]][k].drop_duplicates().assign(one=True)
two = mt[mt["ambiguous"]][k].drop_duplicates().assign(two=True)
a = a.merge(one, on=k, how="left").merge(two, on=k, how="left")
a["one"], a["two"] = a["one"].fillna(False).astype(bool), a["two"].fillna(False).astype(bool)
out["assigned"] = int(a["one"].sum())
out["left_out"] = int((~a["one"]).sum())
pre = (~a["one"]) & (a["cyc_year"] == 2013) & a["cyc"].isin([2, 6])
late = (~a["one"]) & (a["cyc_year"] == 2025) & a["cyc"].isin([6, 10])
out["left_out_2013"] = int(pre.sum())
out["left_out_2025_26"] = int(late.sum())
out["left_out_other"] = int(((~a["one"]) & ~pre & ~late).sum())
out["ambiguous_section_cycles"] = len(two)
pd.Series(out).to_csv(OUT_CSV, header=["value"])
print(pd.Series(out).to_string())
