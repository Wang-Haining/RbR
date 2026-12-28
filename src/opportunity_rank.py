"""Opportunity down the ranking by fit: does the unit of each of the highest-fit reviewers hold a candidate?

    UNIT=school USE_PAST=1 COPI=B uv run python -I src/opportunity_rank.py nih
    uv run python -I src/opportunity_rank.py bbsrc | mrc | snsf

The settings at NIH are those of the run that wrote the NIH opportunity table (build/strategic_full.py).

For each ranked application, the reviewers with a fit score and no fixed tie are ordered by fit as in the
funder's own opportunity script (build/strategic_full.py section A with units by school,
build/bbsrc_opportunity.py, mrc_opportunity.py, snsf_opportunity.py), whose setup this script runs unchanged.
It records whether the unit of each of the reviewers ranked first to fourth holds a candidate team member and
how many of the three with the highest fit do (the panel of three of the cost analysis). The comparison is
three reviewers drawn at random without replacement from those with no fixed tie, computed exactly: with c
of n such reviewers at a unit with a candidate, k of the three are with probability
C(c,k) C(n-c,3-k) / C(n,3), and the expected share of the three is c/n. Fit by rank is in s.d. of the fit
scores of the application's scored reviewers: above their median, and as gaps between neighboring ranks.

Check, application by application: the reviewer ranked first and one reviewer drawn at random reproduce the
funder's opportunity_by_application table (the two-year pool at BBSRC and MRC, the division at SNSF).

Writes work/out/opportunity_rank/{funder}_by_application.parquet and {funder}_summary.csv.
"""

import os
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from paths import OUT as WORK_OUT  # noqa: E402
from paths import ROOT  # noqa: E402

RANKS = 4
PANEL = 3


def setup(path: Path, marker: str) -> dict:
    """The names a script defines before `marker`: its inputs and its rules, and none of its outputs."""
    src = path.read_text()
    assert src.count(marker) == 1, f"{path.name}: the marker is not unique"
    ns: dict = {"__file__": str(path), "__name__": "setup"}
    exec(compile(src.split(marker)[0], str(path), "exec"), ns)  # noqa: S102
    return ns


def record(app, fit: np.ndarray, cand: np.ndarray, roster: np.ndarray) -> dict:
    """fit, cand: the reviewers with no fixed tie, highest fit first; roster: the fit of every scored one."""
    n, c = len(fit), int(np.sum(cand))
    sd, med = float(np.std(roster, ddof=1)), float(np.median(roster))
    row = {"app": app, "n_scored": len(roster), "n_no_tie": n, "n_cand": c, "random_one": c / n}
    for k in range(RANKS):
        row[f"cand_{k + 1}"] = float(cand[k]) if n > k else np.nan
        row[f"fit_{k + 1}"] = (float(fit[k]) - med) / sd if n > k and sd > 0 else np.nan
    row["top"] = float(np.sum(cand[:PANEL])) if n >= PANEL else np.nan
    for k in range(PANEL + 1):
        row[f"random_{k}"] = comb(c, k) * comb(n - c, PANEL - k) / comb(n, PANEL) if n >= PANEL else np.nan
    return row


def nih() -> tuple[pd.DataFrame, pd.DataFrame]:
    assert os.environ.get("UNIT") == "school", "NIH opportunity is counted with units by school"
    ns = setup(HERE / "build" / "strategic_full.py", '\nst = P[~P["temp"]]\n')
    P = ns["P"]
    S = P[~P["temp"] & P["sim_specter2"].notna()].copy()
    S["n"] = S.groupby("project_num")["sim_specter2"].transform("size")
    S = S[S["n"] >= 5]
    S["rank"] = S.groupby("project_num")["sim_specter2"].rank(ascending=False, method="first")
    rows = []
    for pn, X in S.groupby("project_num", sort=False):
        el = X[X["untied_u"]].sort_values("rank")
        if len(el):
            rows.append(
                record(
                    pn,
                    el["sim_specter2"].to_numpy(),
                    el["cand_u"].to_numpy(dtype=bool),
                    X["sim_specter2"].to_numpy(),
                )
            )
    D = pd.DataFrame(rows)
    ref = pd.read_parquet(ns["OUT"] / "loophole_by_application.parquet").rename(
        columns={"project_num": "app", "reachable": "first", "reachable_random_untied": "random"}
    )
    return D, ref[["app", "first", "random"]]


def bbsrc() -> tuple[pd.DataFrame, pd.DataFrame]:
    ns = setup(HERE / "build" / "bbsrc_opportunity.py", "\nrec = []\n")
    has, ridx, lag, two = ns["has"], ns["ridx"], ns["LAG"], ns["TWO_YEARS"]
    rows = []
    for app, X in ns["pairs"].groupby("app"):
        X = X[X["sim"].notna()].sort_values("sim", ascending=False)
        el = X[~(X["inst"] | X["co"] | X["self"])]
        com, ri = X["committee"].iat[0], ridx[X["round"].iat[0]]
        first = ri - lag - two + 1
        if not len(el) or first < 0:  # the two-year pool needs six rounds assessed before the deadline
            continue
        cand = np.array([has(app, com, ri, o, True, first) for o in el["okey"]])
        rows.append(record(app, el["sim"].to_numpy(), cand, X["sim"].to_numpy()))
    ref = pd.read_parquet(ns["OUT"] / "opportunity_by_application.parquet")
    ref = ref[ref["t_two"].notna()].rename(columns={"t_two": "first", "r_two": "random"})
    return pd.DataFrame(rows), ref[["app", "first", "random"]]


def mrc() -> tuple[pd.DataFrame, pd.DataFrame]:
    ns = setup(HERE / "mrc_opportunity.py", "\nrec, stale, no_list, few, own = [], set(), 0, 0, 0\n")
    Q, keys, names, full, has = ns["Q"], ns["keys"], ns["names"], ns["full"], ns["has"]
    rows = []
    for app, X in ns["P"].groupby("app"):
        rnd, com = X["round"].iat[0], X["committee"].iat[0]
        due, met = pd.Timestamp(Q.at[rnd, "closing"]), pd.Timestamp(Q.at[rnd, "meets"])
        here = ns["in_force"](com, met)
        if here is None:
            continue
        X = X.merge(here[["nkey", "ikey", "okey"]], on="nkey")
        if X["self"].any() or (full[app] & set(here["nkey"])):
            continue
        X = X[X["sim"].notna()].sort_values("sim", ascending=False)
        if len(X) < 5:
            continue
        same_org = pd.Series([bool(set(keys[app][0]) & set(k)) for k in X["okey"]], index=X.index)
        el = X[~(same_org | X["co"])]
        if not len(el) or due - ns["WINDOW"] < ns["first_meeting"][com]:  # two years of outcome workbooks
            continue
        out = names[app] | set(here["ikey"])
        cand = np.array([has(app, com, due, o, out, True) for o in el["okey"]])
        rows.append(record(app, el["sim"].to_numpy(), cand, X["sim"].to_numpy()))
    ref = pd.read_parquet(ROOT / "work_mrc" / "out" / "opportunity_by_application.parquet")
    ref = ref[ref["t_two"].notna()].rename(columns={"t_two": "first", "r_two": "random"})
    return pd.DataFrame(rows), ref[["app", "first", "random"]]


def snsf() -> tuple[pd.DataFrame, pd.DataFrame]:
    ns = setup(HERE / "snsf_opportunity.py", "\nrec, own = [], 0\n")
    fit, office, on_app, shares = ns["fit"], ns["office"], ns["on_app"], ns["shares"]
    rows = []
    for a in ns["A"].itertuples():
        sit = office[(a.div, a.t)]
        ids = {m.PersonNumber for m in sit if m.PersonNumber == m.PersonNumber}
        named, partners = on_app.get(a.GrantNumber, [set(), set()])
        if named & ids or a.GrantNumber not in fit:
            continue
        f = fit[a.GrantNumber]
        X = [(f.at[m.who, "sim"], bool(f.at[m.who, "co"]), m) for m in sit if m.who in f.index]
        X = sorted([x for x in X if x[0] == x[0]], key=lambda x: -x[0])
        el = [(s, m) for s, co, m in X if not co and not (m.unit and m.unit == a.unit)]
        if len(X) < 5 or not el:
            continue
        cand = np.array(shares(a, [m for _, m in el], named | partners | ids)[""])
        rows.append(record(a.GrantNumber, np.array([s for s, _ in el]), cand, np.array([s for s, _, _ in X])))
    ref = pd.read_parquet(ns["RES"] / "opportunity_by_application.parquet")
    ref = ref[ref["target"].notna()].rename(columns={"target": "first"})
    return pd.DataFrame(rows), ref[["app", "first", "random"]]


def summary(D: pd.DataFrame) -> pd.DataFrame:
    """One row per measure: its value and the number of applications it rests on."""
    out = []

    def add(measure: str, values: pd.Series, how: str = "mean") -> None:
        v = values.dropna()
        out.append((measure, float(getattr(v, how)() if how != "p75" else v.quantile(0.75)), len(v)))

    for k in range(1, RANKS + 1):
        add(f"reviewer ranked {k}: unit holds a candidate, %", 100 * D[f"cand_{k}"])
    add("one reviewer at random: unit holds a candidate, %", 100 * D["random_one"])
    T = D[D["top"].notna()]
    add("three highest-fit reviewers: share with a candidate, %", 100 * T["top"] / PANEL)
    add("three reviewers at random: share with a candidate, %", 100 * T["n_cand"] / T["n_no_tie"])
    add("three highest-fit reviewers: at least one with a candidate, %", 100 * (T["top"] > 0))
    add("three reviewers at random: at least one with a candidate, %", 100 * (1 - T["random_0"]))
    for k in range(PANEL + 1):
        add(f"three highest-fit reviewers: exactly {k} with a candidate, %", 100 * (T["top"] == k))
        add(f"three reviewers at random: exactly {k} with a candidate, %", 100 * T[f"random_{k}"])
    for k in range(1, RANKS + 1):
        add(f"reviewer ranked {k}: fit above the roster median, s.d., median", D[f"fit_{k}"], "median")
    for k in range(1, RANKS):
        gap = D[f"fit_{k}"] - D[f"fit_{k + 1}"]
        add(f"fit gap, rank {k} to {k + 1}, s.d., median", gap, "median")
        add(f"fit gap, rank {k} to {k + 1}, s.d., 75th percentile", gap, "p75")
    add("reviewers with no fixed tie per application, median", D["n_no_tie"], "median")
    return pd.DataFrame(out, columns=["measure", "value", "applications"])


if __name__ == "__main__":
    funder = sys.argv[1]
    D, ref = {"nih": nih, "bbsrc": bbsrc, "mrc": mrc, "snsf": snsf}[funder]()
    m = D.merge(ref, on="app", how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), "the ranked applications are those of the opportunity table"
    assert (m["cand_1"] == m["first"].astype(float)).all(), "the reviewer ranked first is the table's"
    assert np.allclose(m["random_one"], m["random"].astype(float)), "one reviewer at random is the table's"
    dest = WORK_OUT / "opportunity_rank"
    dest.mkdir(parents=True, exist_ok=True)
    D.to_parquet(dest / f"{funder}_by_application.parquet", index=False)
    T = summary(D)
    T.insert(0, "funder", funder)
    T.to_csv(dest / f"{funder}_summary.csv", index=False)
    print(T.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
