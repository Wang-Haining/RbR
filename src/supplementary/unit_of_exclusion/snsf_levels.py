"""SNSF: the institutional tie drawn at the institute (the main analysis) against the same tie drawn at the university.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_levels.py        # half an hour; SHARD=i/n runs part of the applications

The same applications, members in office at the call deadline, fit scores and records of funded grants. Only the unit changes: the institute
(snsf_units.unit_key) or the research institution named on the grant record. Everything else follows src/snsf_opportunity.py and
src/panelfit_funders.py, whose set-up is loaded without running them. Research institutions that are not one institution ("Unassignable",
"Companies", "Other hospitals", "Other research institutes", the class of non-profit organizations) carry no tie and no candidate at the
university level. A member's institution is read from the same record as the member's institute.

Writes snsf_levels.parquet and snsf_levels_cost.parquet, by application, to work/out/supplementary/unit_of_exclusion/."""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]
import panelfit_funders as pf  # noqa: E402

KEEP = ROOT / "work" / "out" / "supplementary" / "unit_of_exclusion"
KEEP.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
CLASS = re.compile(r"unassignable|companies|other |non-profit|not assigned|foreign", re.I)
ns = pf.setup(
    "snsf_opportunity.py",
    "rec, own = [], 0",
    "f = pd.read_parquet(path).merge(",
    "f = pd.read_parquet(path).assign(row=lambda d: np.arange(len(d))).merge(",
)
A, g, office, on_app, fit, shares, YEARS = (
    ns[k] for k in ("A", "g", "office", "on_app", "fit", "shares", "YEARS")
)
S, SIM, CO = pf.halves("snsf")
pf.KS = (3,)  # panels of three only
SFX = ""
if os.environ.get("SHARD"):
    _i, _n = (int(x) for x in os.environ["SHARD"].split("/"))
    A, SFX = A.iloc[_i::_n], f"_{_i}of{_n}"


def univ(x) -> str:
    return "" if not isinstance(x, str) or not x.strip() or CLASS.search(x) else x.strip()


g["uni"] = g["ResearchInstitution"].map(univ)
A["uni"] = A["ResearchInstitution"].map(univ)
pool_u = {
    k: (v["start"].to_numpy(), v["applicant"].to_numpy(), v["GrantNumber"].to_numpy())
    for k, v in g[g["uni"] != ""].dropna(subset=["start", "applicant"]).groupby(["div", "uni"])
}


def has_uni(a, u: str, out: set) -> bool:
    v = pool_u.get((a.div, u)) if u else None
    if v is None:
        return False
    return bool(
        ((v[0] < a.t) & (v[0] >= a.t - YEARS) & (v[2] != a.GrantNumber) & ~np.isin(v[1], list(out))).any()
    )


def designated(Sx, el, grp, cand) -> tuple:
    """Fig. 2c at this funder: the best-matched eligible member on one half; excluded when that member's unit has a candidate and the
    member sits on the panel of three formed on the other half. And the same for an eligible member drawn at random."""
    t, r = [], []
    for j in range(Sx.shape[2]):
        for a, b in ((pf.IA, pf.IB), (pf.IB, pf.IA)):
            sel, mea = Sx[:, a, j], Sx[:, b, j]
            ok = np.isfinite(sel) & np.isfinite(mea)
            e = np.flatnonzero(ok & el)
            if ok.sum() < 5 or len(e) < 4:
                continue
            panel = set(e[np.argsort(-mea[e], kind="stable")][:3].tolist())
            can = np.array([(grp[i] in cand) and (i in panel) for i in e])
            t.append(can[np.argmax(sel[e])])
            r.append(can.mean())
    return (float(np.mean(t)), float(np.mean(r))) if t else (np.nan, np.nan)


rows, cost, check = [], [], []
old = pd.read_parquet(ROOT / "work" / "out" / "snsf" / "opportunity_by_application.parquet").set_index("app")
old = old[old["target"].notna()]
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
    if len(X) < 5:
        continue
    co = np.array([x[1] for x in X], bool)
    mem, r = [x[2] for x in X], np.array([x[3] for x in X])
    assert (SIM[r] == np.array([x[0] for x in X])).all() and (CO[r] == co).all()
    for level in ("institute", "university"):
        key = [m.unit for m in mem] if level == "institute" else [univ(m.univ) for m in mem]
        home = a.unit if level == "institute" else a.uni
        same = np.array([bool(u and u == home) for u in key], bool)
        el = ~(co | same)
        if not el.any():
            continue
        grp, gmap = pf.groups(key)
        if level == "institute":
            rep = {}
            for m in mem:
                if m.unit:
                    rep.setdefault(m.unit, m)
            cand = {gmap[u] for u, m in rep.items() if shares(a, [m], out)[""][0]}
        else:
            cand = {i for u, i in gmap.items() if has_uni(a, u, out)}
        c = np.isin(grp[el], list(cand))
        t_, r_ = designated(S[r], el, grp, cand)
        rows.append(
            {
                "app": a.GrantNumber,
                "level": level,
                "cluster": f"{a.div}|{a.t}",
                "div": a.div,
                "members": len(mem),
                "tied": int((same & ~co).sum()),
                "eligible": int(el.sum()),
                "no_unit": int(sum(not u for u in key)),
                "home_known": bool(home),
                "units": len(set(grp[el])),
                "top_unit_size": int((grp[el] == grp[el][0]).sum()),
                "opportunity": float(c[0]),
                "opportunity_random": float(c.mean()),
                "designated_excluded": t_,
                "random_excluded": r_,
            }
        )
        if level == "institute" and a.GrantNumber in old.index:
            check.append(
                (
                    float(c[0]) == old.at[a.GrantNumber, "target"],
                    np.isclose(c.mean(), old.at[a.GrantNumber, "random"]),
                )
            )
        for row in pf.price(a.GrantNumber, f"{a.div}|{a.t}", S[r], el, co, same & ~co, grp, cand):
            if row["k"] == "3" and row["route"] in ("A", "B", "maxc", "cmean", "max"):
                cost.append(row | {"level": level})
R, C = pd.DataFrame(rows), pd.DataFrame(cost)
R.to_parquet(KEEP / f"snsf_levels{SFX}.parquet", index=False)
C.to_parquet(KEEP / f"snsf_levels_cost{SFX}.parquet", index=False)
ck = np.array(check, bool)
print(
    "applications",
    R.groupby("level").size().to_dict(),
    "| institute rows equal to the stored opportunity table",
    ck.all(0).tolist(),
    len(ck),
)
B = pd.read_parquet(pf.DEST / "snsf_by_application.parquet")
B = B[(B["k"] == "3") & B["route"].isin(["A", "B", "maxc", "cmean", "max"])]
if SFX:
    B = B[B["app"].isin(set(A["GrantNumber"]))]
J = C[C["level"] == "institute"].merge(
    B, on=["app", "route"], suffixes=("", "_s"), how="outer", indicator=True
)
print(
    "cost rows against the stored run",
    J["_merge"].value_counts().to_dict(),
    "| largest difference",
    float((J["fix"].fillna(0) - J["fix_s"].fillna(0)).abs().max()),
)
