"""Counts of the flow diagram of the BBSRC, MRC and SNSF applications (Extended Data Fig. 2), one row per box or
exclusion.

    uv run python -I src/flow_funders.py results/table1_funders/flow.csv

Every sample is built as a set of applications and tested to lie inside the sample it is drawn from, and the
reasons for an exclusion must split what that sample loses. Every total is also compared with the stored results.
Applications come from the tables the analyses read (work_bbsrc, work_mrc, work_snsf, work/uk_unified/past and
work/out). Writes counts only.
"""

import csv
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
rows, sets = [], {}


def add(funder, key, kind, parent, n, rule, source, units=""):
    rows.append(
        {"funder": funder, "key": key, "kind": kind, "parent": parent, "n": int(n), "rule": rule, "units": units, "made_by": source}
    )


def sample(funder, key, ids, parent, rule, source, units="", parts=()):
    """A sample: tested to lie inside its parent; `parts` (key, ids, rule) must split what the parent loses."""
    ids = set(ids)
    if parent:
        up = sets[funder, parent]
        assert ids <= up, (funder, key, "is not inside", parent)
        lost, seen = up - ids, set()
        for k, x, r in parts:
            x = set(x)
            assert x <= lost and not (x & seen), (funder, k)
            seen |= x
            add(funder, k, "excluded", parent, len(x), r, source)
        assert not parts or seen == lost, (funder, key, "the reasons do not add up")
    sets[funder, key] = ids
    add(funder, key, "sample" if parent else "funded", parent or "", len(ids), rule, source, units)


def routes(name):
    """Applications with a value of the share lost, by variant and kind of exclusion (panels of three)."""
    d = pd.read_parquet(ROOT / f"work/out/panel_fit_routes_pub/{name}_by_application.parquet")
    d = d[d["k"].astype(str) == "3"]
    s = {}
    for v, x in d.groupby("variant"):
        base = x[x["route"] == "max"].dropna(subset=["fix", "panel", "roster_mean"]).set_index("app")["roster_mean"]
        for r in ("max", "maxc"):
            s[v, r] = set(x[x["route"] == r].dropna(subset=["fix", "panel", "roster_mean"])["app"])
        for r in ("A", "B"):
            y = x[(x["route"] == r) & (x["n_removed"] > 0)].dropna(subset=["fix", "panel"])
            s[v, r] = set(y["app"]) & set(base.index)
    return s


def fit(funder, s):
    """The two ordinary exclusions and the applications on which a targeted and a collaborator exclusion are compared."""
    src = "src/panelfit_edge.py"
    sample(funder, "institutional", s["all", "B"], "ranked", "an institutional tie excluded at least one reviewer", src)
    sample(funder, "collaborator", s["all", "A"], "ranked", "a collaborative tie excluded at least one reviewer", src)
    both = s["all", "A"] & s["all", "maxc"]
    sample(funder, "both", both, "collaborator", "also has an outside institution with a potential recruit", src)
    assert both <= sets[funder, "targeted"]


def plain(v):
    """Letters of a name without accents, in lower case."""
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", v or "").encode("ascii", "ignore").decode().lower())


def stored(path, **where):
    x = pd.read_csv(ROOT / path, dtype=str)
    for k, v in where.items():
        x = x[x[k] == v]
    assert len(x) == 1, (path, where, len(x))
    return x.iloc[0]


# ---------------------------------------------------------------- BBSRC
A = pd.read_parquet(ROOT / "work_bbsrc/in/apps.parquet")
price = pd.read_parquet(ROOT / "work_bbsrc/out_pub/price_by_application.parquet")
opp = pd.read_parquet(ROOT / "work_bbsrc/out_pub/opportunity_by_application.parquet").set_index("app")
funded, ranked = set(A["app"]), set(price["app"])
short = set(A.loc[A["abstract"].fillna("").str.len() < 200, "app"])
assert set(opp.index) == ranked and (A["abstract"].fillna("").str.len().loc[A["app"].isin(short)] == 0).all()
sample("BBSRC", "funded", funded, None, "funded responsive-mode applications, first round of 2018 to first round of 2022", "src/build/bbsrc_apps.py", "52 committee meetings")
assert A[["round", "committee"]].drop_duplicates().shape[0] == 52
sample("BBSRC", "ranked", ranked, "funded", "at least five members with fit scores", "src/build/bbsrc_fit.py", parts=[
    ("no_abstract", short, "no abstract"),
    ("names_member", funded - ranked - short, "names a member of the meeting"),
])
two = set(opp.index[opp["t_two"].notna()])
assert min(opp.loc[list(two), "round"]) == "2020RM2" and (opp.loc[list(ranked - two), "round"] < "2020RM2").all()
sample("BBSRC", "opportunity", two, "ranked", "two years of prior funding records (six eligible rounds), from the second round of 2020", "src/build/bbsrc_opportunity.py", parts=[
    ("opportunity_out", ranked - two, "less than two years of records (fewer than six eligible rounds)"),
])
s = routes("bbsrc")
assert s["all", "max"] == ranked
first = {a for a in ranked if opp.at[a, "round"] in ("2018RM1", "2018RM2")}
sample("BBSRC", "targeted", s["all", "maxc"], "ranked", "an outside institution with a potential recruit from any eligible round", "src/panelfit_bbsrc.py", parts=[
    ("targeted_out", first, "no prior funding records (first two rounds of 2018)"),
])

# why 82 of them have no value when only core members' institutions can be targeted
# the first part of bbsrc_opportunity.py defines the potential recruits of each organization, as in the study
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/build")]
code = (ROOT / "src/build/bbsrc_opportunity.py").read_text().split("rec = []")[0]
opportunity = {"__file__": str(ROOT / "src/build/bbsrc_opportunity.py")}
exec(compile(code, "bbsrc_opportunity", "exec"), opportunity)
P = pd.read_parquet(ROOT / "work_bbsrc/out_pub/pairs.parquet")
P = P[P["app"].isin(s["all", "maxc"]) & P["sim"].notna()].copy()
S, IX = np.load(ROOT / "work_bbsrc/out_pub/split_scores.npy"), pd.read_parquet(ROOT / "work_bbsrc/out_pub/split_index.parquet")
IX["row"] = np.arange(len(IX))
P = P.merge(IX[["app", "person", "row"]].drop_duplicates(["app", "person"]), on=["app", "person"], how="left")
P["half"] = (np.isfinite(S[P["row"].astype(int), 2]) & np.isfinite(S[P["row"].astype(int), 3])).any(1)
core = pd.read_csv(ROOT / "work_bbsrc/in/core.csv", dtype=str).fillna("")
core["k"] = core["last"].map(plain) + "|" + core["first"].map(plain).str[:1]
pages = {c: {d: set(x["k"]) for d, x in g.groupby("captured")} for c, g in core.groupby("committee")}
q = P["person"].str.split("|", expand=True)
P["k"] = q[1].map(plain) + "|" + q[2].map(plain).str[:1]
none, few = set(), set()
for a, X in P[P["app"].isin(s["all", "maxc"] - s["core", "maxc"])].groupby("app"):
    r, c = X["round"].iat[0], X["committee"].iat[0]
    page = pages[c][max(d for d in pages[c] if d <= bd.due_compact(r))]
    X = X[X["k"].isin(page) & ~(X["inst"] | X["co"] | X["self"])]
    has = np.array([opportunity["has"](a, c, opportunity["ridx"][r], o, True) for o in X["okey"]], dtype=bool)
    assert not (has & X["half"]).any()
    (few if has.any() else none).add(a)
sample("BBSRC", "core", s["core", "maxc"], "targeted", "also a potential recruit at the institution of a core member who attended", "src/panelfit_bbsrc_common.py", parts=[
    ("core_no_recruit", none, "no potential recruit at the institution of a core member who attended"),
    ("core_few_papers", few, "that core member has too few papers for two separate sets of five"),
])
fit("BBSRC", s)
units = pd.read_parquet(ROOT / "work/uk_unified/past/units.parquet")
units = units[units["comparison"] == "meeting"]
strict = pd.read_parquet(ROOT / "work/uk_unified/past/strict_rows.parquet")
arms = strict[strict["funder"] == "BBSRC"].groupby("app")["arm"].agg(set)
compared = set(arms.index[arms.map(lambda v: {"listed", "new"} <= v)])
usable = set(units.loc[units["funder"] == "BBSRC", "app"])
assert usable <= ranked and compared <= usable
sample("BBSRC", "comparison", compared, "ranked", "at least one institution of a returning member and one of new members only", "src/uk_unified/uk_seen_unseen.py", "52 committee meetings", parts=[
    ("comparison_record", ranked - usable, "one of its award records is empty"),
    ("comparison_none", usable - compared, "no institution of a new member to compare"),
])
assert strict[(strict["funder"] == "BBSRC") & strict["app"].isin(compared)]["meeting"].nunique() == 52

# ---------------------------------------------------------------- MRC
A = pd.read_parquet(ROOT / "work_mrc/fit/in/apps.parquet")
opp = pd.read_parquet(ROOT / "work_mrc/out/opportunity_by_application.parquet").set_index("app")
funded, ranked = set(A["app"]), set(opp.index)
meeting = A.set_index("app")["round"]
listed = set(meeting[list(ranked)])  # every meeting with an archived list has ranked applications
no_list = {a for a in funded if meeting[a] not in listed}
assert meeting.nunique() == 40 and len({meeting[a] for a in no_list}) == 7
sample("MRC", "funded", funded, None, "funded applications at board meetings with a closing date, June 2018 to March 2022", "src/mrc_apps.py", "40 board meetings")
sample("MRC", "ranked", ranked, "funded", "at least five members with fit scores", "src/mrc_opportunity.py", parts=[
    ("no_list", no_list, "no archived list of the board (seven meetings)"),
    ("names_member", funded - ranked - no_list, "names a member of the board"),
])
two = set(opp.index[opp["t_two"].notna()])
sample("MRC", "opportunity", two, "ranked", "two years of funding decisions before the closing date", "src/mrc_opportunity.py", parts=[
    ("opportunity_out", ranked - two, "less than two years of records"),
])
s = routes("mrc")
assert s["all", "max"] == ranked and s["all", "maxc"] == two
sample("MRC", "targeted", s["all", "maxc"], "ranked", "an outside institution with a potential recruit, two years of prior funding records", "src/panelfit_funders.py", parts=[
    ("targeted_out", ranked - two, "less than two years of records"),
])
fit("MRC", s)
u = units[units["funder"] == "MRC"]
kinds = u.groupby("app")["arm"].agg(set)
assert set(kinds.index) == ranked
compared = set(u.loc[u["in_model"], "app"])
no_former = {a for a in ranked if "off" not in kinds[a]}
no_recent = {a for a in ranked if "listed" not in kinds[a]}
assert no_recent < no_former  # where no list was archived in the year before the closing date, no former member can be identified either
sample("MRC", "comparison", compared, "ranked", "at least one institution of a serving member who was also listed in the year before the closing date, and one of a former member", "src/uk_unified/uk_use_unified.py", "16 board meetings", parts=[
    ("comparison_former", no_former, "archived board lists incomplete, no former member can be identified: no archived list ends a year before the closing date, or a year of lists is missing"),
    ("comparison_joint", ranked - no_former - compared, "the only former member had published with an applicant elsewhere"),
])
add("MRC", "comparison_recent", "of these", "comparison_former", len(no_recent), "nor a serving member who was listed before: no capture of the board page in the year before the closing date", "src/uk_unified/uk_use_unified.py")
assert u.loc[u["in_model"], "meeting"].nunique() == 16 and compared <= two

# ---------------------------------------------------------------- SNSF
A = pd.read_parquet(ROOT / "work_snsf/fit/in/apps.parquet", columns=["app", "abstract", "committee", "round"])
A["app"] = A["app"].astype(int)
opp = pd.read_parquet(ROOT / "work/out/snsf/opportunity_by_application.parquet").set_index("app")
funded, kept, ranked = set(A["app"]), set(opp.index), set(opp.index[opp["target"].notna()])
length = A.set_index("app")["abstract"].fillna("").str.len()
assert kept <= funded and (length[list(kept - ranked)] < 200).all()
rounds = pd.read_csv(ROOT / "work_snsf/fit/in/rounds.csv", dtype=str)
sample("SNSF", "funded", funded, None, "funded project applications, call deadlines January 2015 to October 2024", "src/snsf_apps.py", "61 funding rounds")
assert A["round"].nunique() == 61, A["round"].nunique()
sample("SNSF", "ranked", ranked, "funded", "at least five members with fit scores", "src/snsf_opportunity.py", parts=[
    ("names_member", funded - kept, "names a serving member"),
    ("no_abstract", kept - ranked, "abstract missing or shorter than 200 characters"),
])
sample("SNSF", "opportunity", ranked, "ranked", "all ranked applications (awards of the five years before the deadline)", "src/snsf_opportunity.py")
s = routes("snsf")
assert s["all", "max"] == ranked
sample("SNSF", "targeted", s["all", "maxc"], "ranked", "all ranked applications", "src/panelfit_funders.py")
fit("SNSF", s)
both = pd.concat([pd.read_parquet(x, columns=["app", "i_after", "u_after"]) for x in sorted((ROOT / "work/out/supplementary/unit_of_exclusion").glob("snsf_same_start_main_*of6.parquet"))])
assert (both.groupby("app").size() == 40).all() and both[["i_after", "u_after"]].notna().all().all()  # 20 splits, both directions, one row for both rules
sample("SNSF", "rules", both["app"].unique().tolist(), "targeted", "the institute rule and the university rule applied to the same panels", "src/supplementary/unit_of_exclusion/snsf_same_start.py")
r = pd.read_parquet(ROOT / "work/out/snsf/use_rows_past.parquet")
r = r[(r["level"] == "institute, same unit key") & (r["listed"] >= 0)]
kinds = r.groupby("GrantNumber")["listed"].agg(["min", "max"])
assert (kinds["min"] == 0).all() and (kinds["max"] == 1).all()  # every application has institutes of both kinds
sample("SNSF", "comparison", kinds.index, "funded", "all funded applications, ranked or not", "src/snsf_use.py", "165 institutes")
assert sets["SNSF", "comparison"] == funded and r["cluster"].nunique() == 165, r["cluster"].nunique()
add("SNSF", "comparison_unranked", "of these", "comparison", len(funded - ranked), "not ranked", "src/snsf_use.py")

# ---------------------------------------------------------------- the same totals in the stored results
n = {(x["funder"], x["key"]): x["n"] for x in rows}
T = "results/table1_funders/table1_funders.csv"
for f in ("BBSRC", "MRC", "SNSF"):
    assert int(stored(T, funder=f, sample="study", variable="applications")["n"]) == n[f, "funded"]
    assert int(stored(T, funder=f, sample="study", variable="ranked")["n"]) == n[f, "ranked"]
    if f != "SNSF":
        assert int(stored(T, funder=f, sample="compared", variable="applications")["n"]) == n[f, "comparison"]
    E = "results/nih/panel_fit/routes/edge_table.csv"
    for key, route in (("ranked", "max"), ("targeted", "maxc"), ("institutional", "B"), ("collaborator", "A"), ("both", "A_common"), ("both", "maxc_common")):
        assert int(float(stored(E, funder=f, variant="all", k="3", route=route)["n"])) == n[f, key], (f, key)
c = pd.read_csv(ROOT / "results/nih/panel_fit/routes/bbsrc_core_common.csv")
assert set(c.loc[c["sample"] == "common", "applications"]) == {n["BBSRC", "core"]}
with OUT.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for x in rows:
    print(x["funder"], x["kind"], x["key"], "<-", x["parent"], x["n"], "|", x["rule"], "|", x["units"])
