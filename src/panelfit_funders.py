"""Fit loss at MRC and SNSF: the fixed panels of panelfit_eval.py, as panelfit_bbsrc.py does at BBSRC.

    uv run python -I src/panelfit_funders.py mrc | snsf

A panel is the k members with the highest fit and no fixed tie (k = 1, 3, 5). Whoever is chosen is chosen on
one half of each member's papers and valued on the other (five papers a half, 20 splits, both directions;
funders_split_scores.py). Routes: A, the collaborative tie as the rule works; B, the institutional tie as
the rule works; maxc, the costliest institution among those that hold a candidate; cmean, one of those at
random; max, the costliest of all outside institutions. panelfit_edge.py turns the rows into shares of the
fit advantage.

Who the reviewers are, which ties are fixed and which institutions hold a candidate come from the funder's
opportunity script, run up to its loop over applications, with its filters in the same order:
  MRC   mrc_opportunity.py: the members on the board's list in force on the meeting day; fixed tie, the lead
        organization or a coauthored paper; candidate, a PI the same board funded in the two years before
        the closing date (applications whose two years are covered by the published funding decisions; the
        others have no maxc or cmean row). A list line that names two organizations counts under the first,
        because a removal takes one institution. A meeting is a board and a meeting date.
  SNSF  snsf_opportunity.py: the members of the division in office at the call deadline; fixed tie, the
        institute of the grant or a coauthored paper; candidate, the responsible applicant of a grant of the
        same division that started in the five years before the call deadline, at the member's institute.
        The unit removed is the institute. A meeting is a division and a call deadline.

Checks, on every application: the rows of the half scores are the pairs ranked on (same fit score and
coauthor flag); the highest-fit member's institution and whether it holds a candidate are those of the
opportunity table; the share of members with no fixed tie whose institution holds a candidate is that
table's share for a member drawn at random (at MRC wherever no such member's line names two organizations).

Reads work_{mrc,snsf}/fit/out/use_pairs_all.parquet and fit/out_split/{split_index.parquet,split_scores.npy}
and the opportunity tables; writes {mrc,snsf}_by_application.parquet and {mrc,snsf}_price_counts.txt in
bbsrc_dates.ROUTES (work/out/panel_fit_routes_pub).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import bbsrc_dates as bd  # noqa: E402
import panelfit_eval as pe  # noqa: E402
from paths import ROOT  # noqa: E402

DEST = bd.ROUTES
KS = (1, 3, 5)
IA, IB = 2, 3  # the two halves of five papers in split_scores.npy


def setup(script: str, stop: str, row_from: str, row_to: str) -> dict:
    """Run an opportunity script up to its loop over applications, with the row of each pair kept."""
    path = SRC / script
    src = path.read_text()
    assert src.count(stop) == 1 and src.count(row_from) == 1, script
    ns = {"__file__": str(path), "__name__": "setup"}
    exec(compile(src.split(stop)[0].replace(row_from, row_to), script, "exec"), ns)  # noqa: S102
    return ns


def halves(fund: str) -> tuple:
    d = ROOT / f"work_{fund}" / "fit"
    ix = pd.read_parquet(d / "out_split" / "split_index.parquet")
    assert ix.equals(pd.read_parquet(d / "out" / "use_pairs_all.parquet")), "half scores are not row for row"
    S = np.load(d / "out_split" / "split_scores.npy")
    assert len(S) == len(ix)
    return S, ix["sim"].to_numpy(), ix["co"].to_numpy(bool)


def groups(keys: list) -> tuple:
    """One group per institution; a member without one stands alone."""
    gmap, g = {}, np.zeros(len(keys), dtype=int)
    for i, c in enumerate(keys):
        g[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    return g, gmap


def price(app, cluster: str, Sx, el, co, inst, grp, cand: set) -> list:
    """Rows of one application: Sx members x 4 x splits; el, co, inst boolean; grp the institution group."""
    rows = []
    pool = set(grp[grp > 0].tolist())  # institutions with a key: the ones that can hold a candidate
    for k in KS:
        acc = pe.Acc()
        for j in range(Sx.shape[2]):
            for a, b in ((IA, IB), (IB, IA)):
                sel, mea = Sx[:, a, j], Sx[:, b, j]
                fin = np.isfinite(sel) & np.isfinite(mea)
                if fin.sum() < 5:
                    continue
                s, m, e, g = sel[fin], mea[fin], el[fin], grp[fin]
                st = np.ones(int(fin.sum()), bool)
                if e.any():
                    t = pe.choose(s, e, g, k, aim=st, cand=cand, scale=s.std(ddof=1), pool=pool)
                    ga = g[e]
                    acc.add_targets(pe.evaluate(s, m, e, g, st, k, t, ga, np.unique(ga), k + 1))
                    acc.add_targets(pe.rank_only(s, m, e, g, st, k, cand, pool, k + 1, aim=st))
                acc.add_recusal("A", pe.recusal(s, m, e, co[fin], st, k))
                acc.add_recusal("B", pe.recusal(s, m, e, inst[fin], st, k))
        r, _ = acc.rows(
            {"app": app, "cluster": cluster, "variant": "all", "k": str(k), "has_candidate": bool(cand)}
        )
        rows += r
    return rows


def mrc() -> None:
    ns = setup(
        "mrc_opportunity.py",
        "rec, stale, no_list, few, own = [], set(), 0, 0, 0",
        'P = pd.read_parquet(W / "fit" / "out" / "use_pairs_all.parquet").drop(columns="okey")',
        'P = pd.read_parquet(W / "fit" / "out" / "use_pairs_all.parquet").drop(columns="okey")\nP["row"] ='
        " np.arange(len(P))",
    )
    P, Q, keys, names, full = ns["P"], ns["Q"], ns["keys"], ns["names"], ns["full"]
    in_force, has, WINDOW, first_meeting = ns["in_force"], ns["has"], ns["WINDOW"], ns["first_meeting"]
    S, SIM, CO = halves("mrc")
    old = pd.read_parquet(ROOT / "work_mrc" / "out" / "opportunity_by_application.parquet").set_index("app")
    rows, seen, lines, two, off = [], [], 0, 0, 0
    for app, X in P.groupby("app"):
        rnd, com = X["round"].iat[0], X["committee"].iat[0]
        due, met = pd.Timestamp(Q.at[rnd, "closing"]), pd.Timestamp(Q.at[rnd, "meets"])
        here = in_force(com, met)
        if here is None:
            continue
        X = X.merge(here[["nkey", "ikey", "okey"]], on="nkey")
        assert not X["nkey"].duplicated().any()
        if X["self"].any() or (full[app] & set(here["nkey"])):
            continue
        X = X[X["sim"].notna()].sort_values("sim", ascending=False)
        if len(X) < 5:
            continue
        same_org = np.array([bool(set(keys[app][0]) & set(k)) for k in X["okey"]])
        co = X["co"].to_numpy(bool)
        el = ~(same_org | co)
        if not el.any():
            continue
        r = X["row"].to_numpy()
        assert len(set(r)) == len(r) and (SIM[r] == X["sim"].to_numpy()).all() and (CO[r] == co).all(), app
        out = names[app] | set(here["ikey"])
        covered = due - WINDOW >= first_meeting[com]
        t = X["okey"][el].iat[0]
        assert "; ".join(t) == old.at[app, "target_okey"], app
        grp, gmap = groups([k[0] if k else "" for k in X["okey"]])
        cand = {g for o, g in gmap.items() if has(app, com, due, (o,), out, True)} if covered else set()
        if covered:
            assert float(has(app, com, due, t, out, True)) == old.at[app, "t_two"], app
            share = float(np.isin(grp[el], list(cand)).mean())
            if any(len(k) > 1 for k in X["okey"][el]):
                off += int(not np.isclose(share, old.at[app, "r_two"]))
            else:
                assert np.isclose(share, old.at[app, "r_two"]), app
        seen.append((app, covered))
        lines += len(X)
        two += int(sum(len(k) > 1 for k in X["okey"]))
        rows += price(app, rnd, S[r], el, co, same_org & ~co, grp, cand)
    assert {a for a, _ in seen} == set(old.index), "the ranked applications differ from the opportunity table"
    assert {a for a, c in seen if c} == set(old.index[old["t_two"].notna()])
    A = pd.DataFrame(rows)
    A.to_parquet(DEST / "mrc_by_application.parquet", index=False)
    log = [
        (
            f"MRC: ranked applications {len(seen)} | with two years of funding decisions"
            f" {sum(c for _, c in seen)} | meetings {A['cluster'].nunique()}"
        ),
        f"scored member lines {lines} | naming two organisations {two} (counted under the first)",
        (
            "applications whose share for a member drawn at random differs from the opportunity table"
            f" because of such a line {off}"
        ),
    ]
    (DEST / "mrc_price_counts.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


def snsf() -> None:
    ns = setup(
        "snsf_opportunity.py",
        "rec, own = [], 0",
        "f = pd.read_parquet(path).merge(",
        "f = pd.read_parquet(path).assign(row=lambda d: np.arange(len(d))).merge(",
    )
    A, office, on_app, fit, shares = ns["A"], ns["office"], ns["on_app"], ns["fit"], ns["shares"]
    S, SIM, CO = halves("snsf")
    old = pd.read_parquet(ROOT / "work" / "out" / "snsf" / "opportunity_by_application.parquet").set_index(
        "app"
    )
    old = old[old["target"].notna()]
    rows, seen, held = [], [], 0
    for a in A.itertuples():
        sit = office[a.div, a.t]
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
        free = [m for m, e in zip(mem, el, strict=True) if e]
        assert float(shares(a, free[:1], out)[""][0]) == old.at[a.GrantNumber, "target"], a.GrantNumber
        assert free[0].unit == old.at[a.GrantNumber, "target_unit"], a.GrantNumber
        grp, gmap = groups([m.unit for m in mem])
        rep = {}
        for m in mem:
            if m.unit:
                rep.setdefault(m.unit, m)
        cand = {gmap[u] for u, m in rep.items() if shares(a, [m], out)[""][0]}
        assert np.isclose(np.isin(grp[el], list(cand)).mean(), old.at[a.GrantNumber, "random"]), a.GrantNumber
        seen.append(a.GrantNumber)
        held += int((same & ~co).any())
        rows += price(a.GrantNumber, f"{a.div}|{a.t}", S[r], el, co, same & ~co, grp, cand)
    assert set(seen) == set(old.index), "the ranked applications differ from the opportunity table"
    T = pd.DataFrame(rows)
    T.to_parquet(DEST / "snsf_by_application.parquet", index=False)
    log = [
        (
            f"SNSF: ranked applications {len(seen)} | meetings (division and call deadline)"
            f" {T['cluster'].nunique()}"
        ),
        f"ranked applications with a scored member whose only fixed tie is the institute {held}",
    ]
    (DEST / "snsf_price_counts.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    {"mrc": mrc, "snsf": snsf}[sys.argv[1]]()
