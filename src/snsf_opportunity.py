"""SNSF opportunity: does the institute of the highest-fit division member hold a candidate to add?

    uv run python -I src/snsf_opportunity.py

The count of build/strategic_full.py (NIH) and build/bbsrc_opportunity.py, on SNSF project funding. The open
data name no panel, so the reviewers of an application are the members of its division of the Research
Council who are in office at the call deadline (snsf_use.in_office; a member whose printed dates cannot
settle it is left out of that round). Applications: funded project-funding grants with a call deadline from
2015-01 to 2024-10 whose main discipline maps to division I, II or III, as in snsf_use.py. An application
with a member in office among its responsible applicant and co-applicants is left out.

A member has a fixed tie when the member's institute is the institute of the grant (snsf_units.unit_key),
or, once the fit scores exist, when the member coauthored with an applicant. The highest-fit member is
the scored member with the highest fit and no fixed tie; a ranked application has at least five scored
members. A candidate is the responsible applicant of another project-funding grant of the same division
whose grant started in the five years before the call deadline, at the member's institute, who is not on
the application (responsible applicant, co-applicant or project partner) and not a member in office. A
member without an institute has no candidate. The comparison is the mean over the members with no fixed
tie, the highest-fit one included. A division spans many fields, so the share is also given for
candidates whose grant has the application's group of disciplines (27 groups) or its main discipline (152).

Without work_snsf/fit/out/use_pairs_all.parquet (snsf_fit.py) only the comparison is computed, over the
members in office with no institute tie. With valid_pairs.parquet, the script first asks whether the text
finds a member's field: on the applications whose responsible applicant is a member in office, scored with
the member's own papers kept, how often that member has the highest fit of the scored members in office,
against one in the number scored. Writes work/out/snsf/opportunity_by_application.parquet and
opportunity_summary.txt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snsf_units import DISC, OUT, ROOT, explode, read_tables, unit_key, year_frac  # noqa: E402
from snsf_use import in_office  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "work" / "out" / "snsf"
PAIRS = ROOT / "fit" / "out" / "use_pairs_all.parquet"
VALID = ROOT / "fit" / "out" / "valid_pairs.parquet"
YEARS = 5.0
L: list[str] = []


def say(s: str) -> None:
    print(s, flush=True)
    L.append(s)


g, p = read_tables()
g = g[(g["FundingInstrumentPublished"] == "Project funding") & g["MainDiscipline_Level1"].isin(DISC)].copy()
g["div"] = g["MainDiscipline_Level1"].map(DISC)
g["unit"] = [unit_key(a, b) for a, b in zip(g["ResearchInstitution"], g["Institute"], strict=True)]
g["start"] = year_frac(g["EffectiveGrantStartDate"])
lead = explode(p, "ResponsibleApplicantGrantNumber").drop_duplicates("GrantNumber")
g = g.merge(lead.rename(columns={"PersonNumber": "applicant"}), on="GrantNumber", how="left")
A = g[g["CallEndDate"].notna() & (g["t"] >= 2015) & (g["t"] < 2024.85)].copy()
on_app: dict = {}
for col in ("ResponsibleApplicantGrantNumber", "CoApplicantGrantNumber", "ProjectPartnerGrantNumber"):
    e = explode(p, col)
    for gn, pn in zip(e["GrantNumber"], e["PersonNumber"], strict=True):
        on_app.setdefault(gn, [set(), set()])[col.startswith("Project")].add(pn)

mem = pd.read_csv(OUT / "members.csv")
mem["unit"] = mem["unit"].fillna("")
rounds = A[["div", "t"]].drop_duplicates()
office = {  # members in office at each round of each division
    (d, t): [m for m in mem[mem["div"] == d].itertuples() if in_office(m, t) == 1]
    for d, t in zip(rounds["div"], rounds["t"], strict=True)
}
BREADTH = (("", None, "same division"), ("_group", 2, "same group"), ("_disc", 3, "same discipline"))
pool = {  # awards by division and institute: start, responsible applicant, group, discipline, grant
    k: tuple(
        v[c].to_numpy()
        for c in ("start", "applicant", "MainDiscipline_Level2", "MainDisciplineNumber", "GrantNumber")
    )
    for k, v in g[g["unit"] != ""].dropna(subset=["start", "applicant"]).groupby(["div", "unit"])
}
say(
    f"project-funding grants in divisions I-III {len(g)} | applications with a call deadline 2015-01 to "
    f"2024-10: {len(A)} in {len(rounds)} division-rounds | members in office per round: median "
    f"{np.median([len(v) for v in office.values()]):.0f} (min {min(len(v) for v in office.values())}, max "
    f"{max(len(v) for v in office.values())}) | members without an institute "
    f"{int((mem['unit'] == '').sum())} of {len(mem)}"
)
say(
    f"groups of disciplines among the applications {A['MainDiscipline_Level2'].nunique()} | main disciplines "
    f"{A['MainDisciplineNumber'].nunique()}"
)


def shares(a, members: list, out: set) -> dict:
    """For each breadth of the pool, whether each member's institute holds a candidate for application a."""
    res = {lab: [] for lab, _, _ in BREADTH}
    for m in members:
        v = pool.get((a.div, m.unit)) if m.unit else None
        ok = None
        if v is not None:
            ok = (v[0] < a.t) & (v[0] >= a.t - YEARS) & (v[4] != a.GrantNumber) & ~np.isin(v[1], list(out))
        for lab, col, _ in BREADTH:
            same = True if col is None else (a.MainDiscipline_Level2, a.MainDisciplineNumber)[col - 2]
            res[lab].append(
                False if ok is None else bool((ok if col is None else ok & (v[col] == same)).any())
            )
    return res


def scores(path: Path) -> dict:
    """Fit pairs of the pipeline by application, indexed by the member's id in members.csv."""
    key = pd.read_csv(ROOT / "fit" / "in" / "roster_key.csv").rename(columns={"div": "committee"})
    f = pd.read_parquet(path).merge(key[["committee", "person", "who"]], on=["committee", "person"])
    f["app"] = f["app"].astype(int)
    assert not f.duplicated(["app", "who"]).any()
    return {k: v.set_index("who") for k, v in f.groupby("app")}


if VALID.exists():
    own_fit, rows = scores(VALID), []
    for a in A[A["GrantNumber"].isin(own_fit)].itertuples():
        f = own_fit[a.GrantNumber]
        s = {m.who: f.at[m.who, "sim"] for m in office[(a.div, a.t)] if m.who in f.index}
        s = {k: v for k, v in s.items() if v == v}
        me = [m.who for m in office[(a.div, a.t)] if m.PersonNumber == a.applicant]
        if me and me[0] in s and len(s) >= 5:
            rows.append(
                (a.div, len(s), s[me[0]] == max(s.values()), 1 + sum(v > s[me[0]] for v in s.values()))
            )
    V = pd.DataFrame(rows, columns=["div", "n", "first", "rank"])
    for lab, d in [("all divisions", V)] + [(f"division {k}", v) for k, v in V.groupby("div")]:
        say(
            f"a member's own application, {lab}: n {len(d)} | the member has the highest fit "
            f"{d['first'].mean():.1%} | by chance {(1 / d['n']).mean():.1%} | median rank "
            f"{d['rank'].median():.0f} of {d['n'].median():.0f}"
        )
fit = scores(PAIRS) if PAIRS.exists() else None
if fit is not None:
    scored = set().union(*(set(v.index[v["sim"].notna()]) for v in fit.values()))
    say(f"members with a fit score on some application {len(scored)} of {len(mem)}")
rec, own = [], 0
for a in A.itertuples():
    sit = office[(a.div, a.t)]
    ids = {m.PersonNumber for m in sit if m.PersonNumber == m.PersonNumber}
    named, partners = on_app.get(a.GrantNumber, [set(), set()])
    if named & ids:
        own += 1
        continue
    out = named | partners | ids
    free = [m for m in sit if not (m.unit and m.unit == a.unit)]  # no institute tie
    row = {"app": a.GrantNumber, "div": a.div, "t": a.t, "n_office": len(sit), "n_no_inst_tie": len(free)}
    for lab, v in shares(a, free, out).items():
        row["r_office" + lab] = float(np.mean(v)) if v else np.nan
    if fit is not None and a.GrantNumber in fit:
        f = fit[a.GrantNumber]
        X = [(f.at[m.who, "sim"], bool(f.at[m.who, "co"]), m) for m in sit if m.who in f.index]
        X = sorted([x for x in X if x[0] == x[0]], key=lambda x: -x[0])
        el = [m for s, co, m in X if not co and not (m.unit and m.unit == a.unit)]
        row["n_scored"], row["n_no_tie"] = len(X), len(el)
        if len(X) >= 5 and el:
            for lab, v in shares(a, el, out).items():
                row["target" + lab], row["random" + lab] = float(v[0]), float(np.mean(v))
            row["target_unit"] = el[0].unit
    rec.append(row)
D = pd.DataFrame(rec)
RES.mkdir(parents=True, exist_ok=True)
D.to_parquet(RES / "opportunity_by_application.parquet", index=False)
say(f"applications with a member in office among the applicants (left out) {own} | kept {len(D)}")
for lab, d in [("all divisions", D)] + [(f"division {k}", v) for k, v in D.groupby("div")]:
    say(
        f"{lab}: n {len(d)} | a member in office with no institute tie, drawn at random: "
        + ", ".join(f"{name} {d['r_office' + c].mean():.1%}" for c, _, name in BREADTH)
    )
if "target" in D:
    R = D[D["target"].notna()]
    say(f"ranked applications (five scored members in office, one with no fixed tie) {len(R)} of {len(D)}")
    for lab, d in [("all divisions", R)] + [(f"division {k}", v) for k, v in R.groupby("div")]:
        say(
            f"{lab}: n {len(d)} | scored members median {d['n_scored'].median():.0f} | most qualified member "
            f"without an institute {(d['target_unit'] == '').mean():.1%} | most qualified member against a "
            "random member with no fixed tie: "
            + ", ".join(
                f"{name} {d['target' + c].mean():.1%} against {d['random' + c].mean():.1%}"
                for c, _, name in BREADTH
            )
        )
(RES / "opportunity_summary.txt").write_text("\n".join(L) + "\n")
