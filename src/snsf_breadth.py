"""SNSF: opportunity down the ranking by fit, and the cost of the aimed tie when a candidate must have been
funded in the application's own discipline.

    uv run python -I src/snsf_breadth.py

Opportunity: for each ranked application of snsf_opportunity.py, the share of members with no fixed tie whose
institute holds a candidate, among the member with the highest fit, the members ranked second and third,
fourth to tenth, and eleventh and below, and among all of them (the member drawn at random); averaged over
applications, at the three breadths of snsf_opportunity.py (a candidate's grant in the same division, the
same group of disciplines or the same main discipline).

Cost: the fixed panels and routes of panelfit_funders.py (snsf), with a candidate counted at the breadth of
the main discipline. For panels of three, the share of the fit advantage lost (as in panelfit_benchmark.py)
by the costliest institute among those that hold a candidate (aimed), one of them at random (random), and
the same when as many institutes hold a candidate but are drawn at random among those that could hold one
(labels exchanged), on the applications that have every route; beside them the aimed share with candidates
from the whole division (snsf_by_application.parquet) on the same applications, over the fit advantage of its
own starting panel as in panelfit_edge.py. Intervals resample meetings (a division and a call deadline),
2,000 draws, seed 42.

Checks, on every application: the share of the highest-fit member and of the member at random reproduce
opportunity_by_application.parquet at each breadth, and so does the share of members at random whose
institute holds a candidate of the discipline in the cost rows.

Reads as panelfit_funders.py; writes snsf_by_application_disc.parquet in bbsrc_dates.ROUTES and
work/out/snsf/{opportunity_by_rank.parquet,breadth_table.csv}.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panelfit_funders as pf  # noqa: E402
from paths import ROOT  # noqa: E402

RES = ROOT / "work" / "out" / "snsf"
BREADTHS = (("division", ""), ("group", "_group"), ("discipline", "_disc"))
BANDS = (
    ("highest-fit member", 0, 1),
    ("members ranked 2-3", 1, 3),
    ("members ranked 4-10", 3, 10),
    ("members ranked 11 and below", 10, None),
    ("member at random", 0, None),
)
ROUTES = (
    ("aimed", "maxc"),
    ("random", "cmean"),
    ("aimed, labels exchanged", "maxs"),
    ("random, labels exchanged", "smean"),
)
DRAWS = 2000


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    ns = pf.setup(
        "snsf_opportunity.py",
        "rec, own = [], 0",
        "f = pd.read_parquet(path).merge(",
        "f = pd.read_parquet(path).assign(row=lambda d: np.arange(len(d))).merge(",
    )
    A, office, on_app, fit, shares = ns["A"], ns["office"], ns["on_app"], ns["fit"], ns["shares"]
    S, SIM, CO = pf.halves("snsf")
    old = pd.read_parquet(RES / "opportunity_by_application.parquet").set_index("app")
    old = old[old["target"].notna()]
    rows, ranks = [], []
    for a in A.itertuples():  # the filters of panelfit_funders.snsf, in the same order
        sit = office[(a.div, a.t)]
        ids = {m.PersonNumber for m in sit if m.PersonNumber == m.PersonNumber}
        named, partners = on_app.get(a.GrantNumber, [set(), set()])
        if named & ids or a.GrantNumber not in fit:
            continue
        out = named | partners | ids
        f = fit[a.GrantNumber]
        X = [
            (f.at[m.who, "sim"], bool(f.at[m.who, "co"]), m, int(f.at[m.who, "row"]))
            for m in sit
            if m.who in f.index
        ]
        X = sorted([x for x in X if x[0] == x[0]], key=lambda x: -x[0])
        co = np.array([x[1] for x in X], bool)
        same = np.array([bool(x[2].unit and x[2].unit == a.unit) for x in X], bool)
        el = ~(co | same)
        if len(X) < 5 or not el.any():
            continue
        mem, r = [x[2] for x in X], np.array([x[3] for x in X])
        assert (
            len(set(r)) == len(r) and (SIM[r] == np.array([x[0] for x in X])).all() and (CO[r] == co).all()
        ), a.GrantNumber
        grp, gmap = pf.groups([m.unit for m in mem])
        rep = {}
        for m in mem:
            if m.unit:
                rep.setdefault(m.unit, m)
        free = [m for m, e in zip(mem, el, strict=True) if e]
        sh = shares(a, free, out)
        rank = {"app": a.GrantNumber, "cluster": f"{a.div}|{a.t}", "n_free": len(free)}
        for name, b in BREADTHS:
            c = np.array(sh[b], dtype=bool)
            assert float(c[0]) == old.at[a.GrantNumber, "target" + b], (a.GrantNumber, name)
            assert np.isclose(c.mean(), old.at[a.GrantNumber, "random" + b]), (a.GrantNumber, name)
            for band, lo, hi in BANDS:
                rank[f"{name}|{band}"] = c[lo:hi].mean() if len(c[lo:hi]) else np.nan
        ranks.append(rank)
        cand = {gmap[u] for u, m in rep.items() if shares(a, [m], out)["_disc"][0]}
        assert np.isclose(np.isin(grp[el], list(cand)).mean(), old.at[a.GrantNumber, "random_disc"])
        rows += pf.price(a.GrantNumber, rank["cluster"], S[r], el, co, same & ~co, grp, cand)
    R = pd.DataFrame(ranks)
    assert set(R["app"]) == set(old.index), "the ranked applications differ from the opportunity table"
    return pd.DataFrame(rows), R


def table(T: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, _ in BREADTHS:
        for band, _, _ in BANDS:
            v = R[f"{name}|{band}"].dropna()
            out.append((name, "opportunity", band, len(v), 100 * v.mean(), np.nan, np.nan))
    key, cols = "app", ["fix", "panel", "roster_mean"]
    x = T[T["k"] == "3"]
    w = x.dropna(subset=cols).pivot(index=key, columns="route", values="fix")[[r for _, r in ROUTES]].dropna()
    m = x[x["route"] == "maxc"].set_index(key).reindex(w.index)
    w["adv"], w["cluster"] = m["panel"] - m["roster_mean"], m["cluster"]
    d = pd.read_parquet(pf.DEST / "snsf_by_application.parquet", columns=[key, "k", "route", *cols])
    d = d[(d["k"] == "3") & (d["route"] == "maxc")].set_index(key).reindex(w.index)
    w["division"], w["adv_division"] = d["fix"], d["panel"] - d["roster_mean"]
    assert w.notna().all().all()
    num = [r for _, r in ROUTES] + ["division"]
    base = {c: "adv_division" if c == "division" else "adv" for c in num}
    cols = [*num, "adv", "adv_division"]
    s = w.groupby("cluster")[cols].sum().to_numpy()
    ix = np.random.default_rng(42).integers(0, len(s), size=(DRAWS, len(s)))
    b = s[ix].sum(1)
    est = {c: 100 * w[c].sum() / w[base[c]].sum() for c in num}
    bs = {c: 100 * b[:, cols.index(c)] / b[:, cols.index(base[c])] for c in num}
    named = [(lab, est[r], bs[r]) for lab, r in ROUTES]
    named.append(("aimed minus labels exchanged", est["maxc"] - est["maxs"], bs["maxc"] - bs["maxs"]))
    named.append(("aimed, candidates from the division", est["division"], bs["division"]))
    for lab, p, bb in named:
        out.append(("discipline", "cost, panel of three", lab, len(w), p, *np.percentile(bb, [2.5, 97.5])))
    return pd.DataFrame(out, columns=["breadth", "measure", "row", "n", "pct", "lo", "hi"])


if __name__ == "__main__":
    T, R = run()
    T.to_parquet(pf.DEST / "snsf_by_application_disc.parquet", index=False)
    R.to_parquet(RES / "opportunity_by_rank.parquet", index=False)
    out = table(T, R)
    out.to_csv(RES / "breadth_table.csv", index=False)
    print(f"ranked applications {len(R)} | meetings {R['cluster'].nunique()}")
    print(out.round(2).to_string())
