"""Composition of the funded applications at BBSRC, MRC and SNSF for the table of characteristics: the
applications of the study at each funder and, at BBSRC and MRC, those compared in the test for use.

    uv run python -I src/table1_funders.py work/out/table1/table1_funders.csv

Applications come from the tables the analyses read (work_bbsrc/in, work_mrc/fit/in, work_snsf/fit/in). The
compared applications are those in the model the paper reports for the funder, built from the units of the
meeting comparison (work/uk_unified/past/units.parquet) and checked against the estimates beside them:
at BBSRC the fit of listed members against first-time members of the same meeting (uk_seen_unseen.py
--strict), at MRC the fit against former members. Ranked applications and their scored reviewers come from
the opportunity tables of the working folders. Writes one row per funder, sample, variable and level; counts
only.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("uk_seen_unseen", ROOT / "src/uk_unified/uk_seen_unseen.py")
SU = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SU)
out = Path(sys.argv[1])
APPS = {
    "BBSRC": pd.read_parquet(ROOT / "work_bbsrc/in/apps.parquet"),
    "MRC": pd.read_parquet(ROOT / "work_mrc/fit/in/apps.parquet"),
    "SNSF": pd.read_parquet(ROOT / "work_snsf/fit/in/apps.parquet"),
}
U = pd.read_parquet(ROOT / "work/uk_unified/past/units.parquet")
U = U[U["comparison"] == "meeting"]
E = pd.read_csv(ROOT / "work/uk_unified/past/estimates.csv")
E = E[
    (E["comparison"] == "meeting")
    & (E["sample"] == "all funded")
    & (E["variant"] == "main")
    & E["exclusion"].str.contains("main")
    & E["controls"]
    & ~E["org_fe"]
    & (E["outcome"] == "coi")
].set_index("funder")
COMPARED = {}
# MRC: the model of the comparison with former members
u = U[(U["funder"] == "MRC") & U["in_model"]]
got = (u["app"].nunique(), u["meeting"].nunique(), len(u))
assert got == tuple(int(E.loc["MRC", k]) for k in ("n_apps", "n_meetings", "n_units")), got
COMPARED["MRC"] = set(u["app"])
# BBSRC: the fit against first-time members of the same meeting, as uk_seen_unseen.py --strict builds it
S = (
    pd.read_csv(ROOT / "work/uk_unified/past/seen_unseen_strict.csv")
    .set_index(["funder", "outcome"])
    .loc[("BBSRC", "coi")]
)
u = U[(U["funder"] == "BBSRC") & U["arm"].isin(["listed", "new"]) & ~U["ex_name"] & ~U["ex_any"]]
u = SU.unseen_only(u, SU.tables(ROOT / "src/uk_unified/uk_use_unified.py"))
u = u[u.groupby("app")["arm"].transform(lambda s: (s == "listed").any() and (s == "new").any())]
got = (u["app"].nunique(), u["meeting"].nunique(), len(u))
assert got == tuple(int(S[k]) for k in ("apps", "meetings", "units")), got
COMPARED["BBSRC"] = set(u["app"])
for f in COMPARED:
    assert COMPARED[f] <= set(APPS[f]["app"]), f"{f}: a compared application is outside the study"

# ranked applications and the reviewers with a fit score on each
bo = pd.read_parquet(ROOT / "work_bbsrc/out_pub/opportunity_by_application.parquet")
bp = pd.read_parquet(ROOT / "work_bbsrc/out_pub/pairs.parquet")
mo = pd.read_parquet(ROOT / "work_mrc/out/opportunity_by_application.parquet")
so = pd.read_parquet(ROOT / "work/out/snsf/opportunity_by_application.parquet")
so = so[so["target"].notna()]
SCORED = {
    "BBSRC": bp[bp["sim"].notna() & bp["app"].isin(set(bo["app"]))].groupby("app")["person"].nunique(),
    "MRC": mo.set_index("app")["n_scored"],
    "SNSF": so.assign(app=so["app"].astype(str)).set_index("app")["n_scored"],
}
assert set(SCORED["BBSRC"].index) == set(bo["app"]) and SCORED["BBSRC"].min() >= 5

rows = []
for f, a in APPS.items():
    a = a.assign(app=a["app"].astype(str))
    assert a["app"].is_unique and set(SCORED[f].index) <= set(a["app"]), f
    a["year"] = a["round"].str[:4].astype(int)
    # BBSRC awards without a Gateway to Research record carry no list of people
    a["people"] = a["n_people"].clip(upper=3).map({0: "no record", 1: "1", 2: "2", 3: "3+"})
    assert a["people"].notna().all()
    a["meeting"] = a["round"] + (
        a["committee"] if f == "BBSRC" else ""
    )  # a BBSRC round holds one meeting per committee
    a["scored"] = a["app"].map(SCORED[f])
    for name, d in [("study", a)] + ([("compared", a[a["app"].isin(COMPARED[f])])] if f in COMPARED else []):
        n = len(d)
        rows.append((f, name, "applications", "", n, 100.0, None, None, None))
        rows.append((f, name, "meetings", "", d["meeting"].nunique(), None, None, None, None))
        rows.append((f, name, "rounds", "", d["round"].nunique(), None, None, None, None))
        rows.append((f, name, "fields", "", d["committee"].nunique(), None, None, None, None))
        for v in ("committee", "year", "people"):
            c = d[v].value_counts()
            assert c.sum() == n
            rows += [
                (f, name, v, str(k), int(x), 100 * x / n, None, None, None) for k, x in c.sort_index().items()
            ]
        r = d[d["scored"].notna()]
        q = r["scored"].quantile([0.25, 0.5, 0.75])
        rows.append((f, name, "ranked", "", len(r), 100 * len(r) / n, q[0.5], q[0.25], q[0.75]))
T = pd.DataFrame(rows, columns=["funder", "sample", "variable", "level", "n", "pct", "median", "q1", "q3"])
out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out, index=False)
print(T.to_string(index=False))
