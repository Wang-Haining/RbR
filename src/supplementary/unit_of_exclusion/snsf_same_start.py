"""SNSF: institutional tie at the institute against the university, with every loss measured from the same panel.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_same_start.py        # 6 minutes; SHARD=i/n for parts, PLACE=record for the second placement

Same applications, members in office, fit scores, grants and halves of papers as snsf_levels.py, whose set-up is reused. Before any institutional exclusion the panel is the three best-matched members without a collaborative tie. In each evaluation (a
random half of ten papers chooses, the other half values) and at each level:

ord      the members at the applicant's own unit leave that panel
after    one more unit, the costliest with a candidate, leaves the panel that `ord` left (the measure of the main analysis; the levels start apart)
same     the costliest unit with a candidate leaves the panel before any institutional exclusion (the levels start together)
rnd      as `same`, the mean over the units with a candidate
size     how many members leave with the unit of `same`
panel    how many of the panel's three members leave with the unit of `same`
group    `same_group`: as `same`, with candidates whose grant is in the application's group of disciplines (27 groups)
disc     `same_disc`: as `same`, with candidates whose grant is in the application's main discipline (152 disciplines)
uni      `i_same_uni`: as `same` at the institute, the choice limited to institutes of the university that `same` takes at the university
adv      the panel before any institutional exclusion minus the mean of the scored members

An evaluation needs five scored members, and for `ord` four members left, for `after` four before and three after, for `same` three after.
`same_group`, `same_disc` and `i_same_uni` are zero in an evaluation in which no unit has such a candidate.
PLACE=main places members as in the main analysis; PLACE=record replaces the placement by grants with the workplace on record where both exist.
SHARD=i/n runs part of the applications. Writes snsf_same_start_{PLACE}{shard}.parquet to
work/out/supplementary/unit_of_exclusion/ (application-level)."""

# ruff: noqa: E741

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]
import panelfit_eval as pe  # noqa: E402
import panelfit_funders as pf  # noqa: E402

KEEP = ROOT / "work" / "out" / "supplementary" / "unit_of_exclusion"
KEEP.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
PLACE = os.environ.get("PLACE", "main")
CLASS = re.compile(r"unassignable|companies|other |non-profit|not assigned|foreign", re.I)
FIELD = {"group": "MainDiscipline_Level2", "disc": "MainDisciplineNumber"}
ns = pf.setup(
    "snsf_opportunity.py",
    "rec, own = [], 0",
    "f = pd.read_parquet(path).merge(",
    "f = pd.read_parquet(path).assign(row=lambda d: np.arange(len(d))).merge(",
)
A, g, office, on_app, fit, YEARS, p = (ns[k] for k in ("A", "g", "office", "on_app", "fit", "YEARS", "p"))
S, SIM, CO = pf.halves("snsf")
i_, n_ = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
A = A.iloc[i_::n_].copy()


def univ(x) -> str:
    return "" if not isinstance(x, str) or not x.strip() or CLASS.search(x) else x.strip()


g["uni"], A["uni"] = g["ResearchInstitution"].map(univ), A["ResearchInstitution"].map(univ)
POOLS = {}
for col in ("unit", "uni"):
    POOLS[col] = {
        k: tuple(v[c].to_numpy() for c in ("start", "applicant", "GrantNumber", *FIELD.values()))
        for k, v in g[g[col] != ""].dropna(subset=["start", "applicant"]).groupby(["div", col])
    }
rec = p.drop_duplicates("PersonNumber").set_index("PersonNumber")["ResearchInstitution"]


def has(a, u: str, out: set, col: str, field: str = "") -> bool:
    """Whether the unit has a candidate; with a field, one whose grant shares that field with the application."""
    v = POOLS[col].get((a.div, u)) if u else None
    if v is None:
        return False
    ok = (v[0] < a.t) & (v[0] >= a.t - YEARS) & (v[2] != a.GrantNumber) & ~np.isin(v[1], list(out))
    if field:
        ok &= v[3 + list(FIELD).index(field)] == getattr(a, FIELD[field])
    return bool(ok.any())


def place(m) -> tuple:
    """unit and university of a member; whether a grant near the date placed the member; whether the record replaces it."""
    dated = m.source == "own grant near the date"
    swap = PLACE == "record" and dated and isinstance(m.record_unit, str) and m.record_unit != ""
    return (
        (m.record_unit, univ(rec.get(m.PersonNumber)), dated, True)
        if swap
        else (m.unit, univ(m.univ), dated, False)
    )


def loss(v: np.ndarray, gone: np.ndarray, before: float) -> float:
    k = v[~gone][:3]
    return before - float(k.mean()) if len(k) == 3 else np.nan


def pick(o_sel: np.ndarray, grp: np.ndarray, cand: set, no: np.ndarray) -> tuple:
    """The costliest unit with a candidate on the choosing half and all units with a candidate that leave three; no: members who cannot be targeted."""
    base, first, out = float(o_sel[:3].mean()), {}, []
    for c, x in zip(grp[~no].tolist(), o_sel[~no].tolist(), strict=True):
        first.setdefault(c, x)
    for c, x in first.items():
        if c in cand:
            r = pe.after(grp, o_sel, c, 3, base)
            if np.isfinite(r):
                out.append((base - r, x, c))
    out.sort()
    return (out[-1][2], [x[2] for x in out]) if out else (None, [])


rows, info = [], []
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
    co, r = np.array([x[1] for x in X], bool), np.array([x[3] for x in X])
    pl = [place(x[2]) for x in X]
    unit, uni = [x[0] if isinstance(x[0], str) else "" for x in pl], [x[1] for x in pl]
    lev = {"institute": (unit, a.unit, "unit"), "university": (uni, a.uni, "uni")}
    L, near = {}, {}
    for name, (key, home, col) in lev.items():
        grp, gmap = pf.groups(key)
        cand = {i for u, i in gmap.items() if u != home and has(a, u, out, col)}
        L[name] = (np.array([bool(u and u == home) for u in key], bool), grp, cand)
        near[name] = {f: {i for u, i in gmap.items() if u != home and has(a, u, out, col, f)} for f in FIELD}
    if not all((~(co | L[k][0])).any() for k in L):
        continue
    hi, hu = L["institute"][0], L["university"][0]
    uni_of = dict(zip(L["institute"][1].tolist(), L["university"][1].tolist(), strict=True))
    c_inst = np.isin(L["institute"][1], list(L["institute"][2]))
    c_uni = np.isin(L["university"][1], list(L["university"][2]))
    free = ~co
    info.append(
        {
            "app": a.GrantNumber,
            "cluster": f"{a.div}|{a.t}",
            "members": len(X),
            "no_collab": int(free.sum()),
            "home_inst": int((hi & free).sum()),
            "home_uni": int((hu & free).sum()),
            "tied_inst_not_uni": int((hi & ~hu & free).sum()),
            "units_inst": len({k for k, e in zip(unit, free, strict=True) if e and k}),
            "units_uni": len({k for k, e in zip(uni, free, strict=True) if e and k}),
            "cand_units_inst": len({k for k, e, c in zip(unit, free, c_inst, strict=True) if e and c}),
            "cand_units_uni": len({k for k, e, c in zip(uni, free, c_uni, strict=True) if e and c}),
            "members_cand_inst": int((c_inst & free).sum()),
            "members_cand_uni": int((c_uni & free).sum()),
            "cand_inst_not_uni": int((c_inst & ~c_uni & free & ~hu).sum()),
            "dated": int(sum(x[2] for x in pl)),
            "swapped": int(sum(x[3] for x in pl)),
            "home_unit_known": bool(a.unit),
            "home_uni_known": bool(a.uni),
        }
    )
    Sx = S[r]
    for j in range(Sx.shape[2]):
        for x_, y_ in ((pf.IA, pf.IB), (pf.IB, pf.IA)):
            sel, mea = Sx[:, x_, j], Sx[:, y_, j]
            fin = np.isfinite(sel) & np.isfinite(mea)
            if fin.sum() < 5:
                continue
            e = np.flatnonzero(fin & free)
            if len(e) < 4:
                continue
            o = e[np.argsort(-sel[e], kind="stable")]
            s, v = sel[o], mea[o]
            b0 = float(v[:3].mean())
            q = {"app": a.GrantNumber, "adv": b0 - float(mea[fin].mean())}
            took = {}
            for name, (home, grp, cand) in L.items():
                t = "i" if name == "institute" else "u"
                h, gg = home[o], grp[o]
                left = ~h
                q[t + "_left"] = int(left.sum())
                q[t + "_hit"] = float(h[:3].any())
                q[t + "_ord"] = loss(v, h, b0) if left.sum() >= 4 else np.nan
                q[t + "_gone"] = int(h.sum())
                # the measure of the main analysis: from the panel after the ordinary exclusions of this level
                q[t + "_after"], q[t + "_adv"] = np.nan, np.nan
                q[t + "_any_after"] = 0.0
                if left.sum() >= 4:
                    s1, v1, g1 = s[left], v[left], gg[left]
                    b1 = float(v1[:3].mean())
                    q[t + "_adv"] = b1 - float(mea[fin].mean())
                    c1, _ = pick(s1, g1, cand, np.zeros(len(s1), bool))
                    if c1 is not None:
                        q[t + "_after"], q[t + "_any_after"] = loss(v1, g1 == c1, b1), 1.0
                # from the panel before any institutional exclusion; the applicant's own unit cannot be targeted
                c0, every = pick(s, gg, cand, h)
                q[t + "_any"] = float(c0 is not None)
                q[t + "_same"] = loss(v, gg == c0, b0) if c0 is not None else np.nan
                q[t + "_size"] = int((gg == c0).sum()) if c0 is not None else np.nan
                q[t + "_panel"] = int((gg[:3] == c0).sum()) if c0 is not None else np.nan
                z = [loss(v, gg == c, b0) for c in every]
                q[t + "_rnd"] = float(np.nanmean(z)) if z and np.isfinite(z).any() else np.nan
                took[t] = c0
                for f, units in near[name].items():
                    c, _ = pick(s, gg, units, h)
                    q[f"{t}_same_{f}"] = loss(v, gg == c, b0) if c is not None else 0.0
            home, grp, cand = L["institute"]
            c, _ = pick(s, grp[o], {i for i in cand if uni_of[i] == took["u"]}, home[o])
            q["i_same_uni"] = loss(v, grp[o] == c, b0) if c is not None else 0.0
            rows.append(q)
R, I = pd.DataFrame(rows), pd.DataFrame(info)
SFX = f"_{i_}of{n_}" if n_ > 1 else ""
R.to_parquet(KEEP / f"snsf_same_start_{PLACE}{SFX}.parquet", index=False)
I.to_parquet(KEEP / f"snsf_same_start_info_{PLACE}{SFX}.parquet", index=False)
print(
    PLACE, "applications", len(I), "with evaluations", R["app"].nunique(), "evaluations", len(R), flush=True
)
