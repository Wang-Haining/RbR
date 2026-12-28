"""Composition of the NIH samples for the table of baseline characteristics: the funded applications of
the study and those compared in the test by earlier rosters. Run after src/use_exante/all_funded.py.

    uv run python -I src/build/table1_counts.py work/out/use_exante/records/due_all_funded.parquet <out.csv>

The study sample is rebuilt as in use_flow_counts.py; the compared applications have a listed and an
off-roster institution among their units, as in compared() of src/use_exante/model.py. Writes one row per
sample, variable and level: a count and a percentage for a category, a median and quartiles for a number per
application.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import OUT  # noqa: E402

units, out = Path(sys.argv[1]), Path(sys.argv[2])
ror = cc.load_ror()
a = cc.load_awards(ror, cc.load_meetings())
P = pd.read_parquet(
    OUT / "pairs_full.parquet",
    columns=["project_num", "agenda", "srg", "person", "pi_is_reviewer", "temp", "mdate", "sim_specter2"],
)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
bs = a.set_index("project_num")["budget_start"]
late = set(P.loc[pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(bs)), "project_num"])
a = a[a["project_num"].isin(set(P["project_num"]) - drop - late)].copy()
assert a["project_num"].is_unique
U = pd.read_parquet(units, columns=["project_num", "unit"])
g = U.groupby("project_num")["unit"].agg(lambda s: (s != "off").any() and (s == "off").any())
compared = set(g.index[g])
assert compared <= set(a["project_num"]), "a compared application is outside the study"
print("study", len(a), "| compared", len(compared))

# ---- one column per attribute
assert (a["project_num"].str[0] == a["award_type"].astype(str)).all(), (
    "award type and the first character disagree"
)
a["type"] = a["award_type"].astype(str).map({"1": "new", "2": "renewal"})
assert a["type"].notna().all(), a["award_type"].value_counts(dropna=False)
sfx = a["project_num"].str.extract(r"-\d\d(.*)$")[0].fillna("")
print("suffixes after the support year:\n" + sfx.value_counts().head(8).to_string())
assert sfx.isin(["", "A1"]).all(), "a suffix other than A1"
a["version"] = sfx.map({"": "first", "A1": "resubmission"})
a["fiscal_year"] = pd.cut(
    a["fy"].astype(int),
    [2013, 2016, 2019, 2022, 2026],
    labels=["2014-2016", "2017-2019", "2020-2022", "2023-2026"],
).astype(str)
assert a["fy"].astype(int).between(2014, 2026).all()
a["pis"] = a["n_pis"].astype(int).clip(upper=3).map({1: "1", 2: "2", 3: "3+"})
a["institute"] = a["core"].str[3:5]
assert (a["core"].str[:3] == a["activity"]).all()
a["organization"] = a["org_type"].fillna("not given")
S = P[P["project_num"].isin(set(a["project_num"])) & ~P["temp"]]
a["standing"] = a["project_num"].map(S.groupby("project_num")["person"].nunique()).fillna(0).astype(int)
a["scored"] = (
    a["project_num"]
    .map(S[S["sim_specter2"].notna()].groupby("project_num")["person"].nunique())
    .fillna(0)
    .astype(int)
)
a["section"] = a["project_num"].map(S.groupby("project_num")["srg"].first())
a["meeting"] = a["project_num"].map(S.groupby("project_num")["agenda"].first())
assert (S.groupby("project_num")["agenda"].nunique() == 1).all() and a["meeting"].notna().all()

rows = []
for name, d in (("study", a), ("compared", a[a["project_num"].isin(compared)])):
    n = len(d)
    rows.append((name, "applications", "", n, 100.0, None, None, None))
    for v in ("section", "meeting"):
        rows.append((name, v + "s", "", d[v].nunique(), None, None, None, None))
    for v in ("activity", "type", "version", "fiscal_year", "pis", "institute", "organization"):
        c = d[v].value_counts()
        assert c.sum() == n
        rows += [(name, v, str(k), int(x), 100 * x / n, None, None, None) for k, x in c.items()]
    for v in ("standing", "scored"):
        q = d[v].quantile([0.25, 0.5, 0.75])
        rows.append((name, v, "", n, None, q[0.5], q[0.25], q[0.75]))
T = pd.DataFrame(rows, columns=["sample", "variable", "level", "n", "pct", "median", "q1", "q3"])
out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out, index=False)
print(T.to_string(index=False))
