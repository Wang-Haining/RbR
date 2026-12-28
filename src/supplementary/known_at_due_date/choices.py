"""NIH, panels of three: the targeted institution chosen from the earlier rosters, with schools and candidates
read from records dated before the due date.

    COI_SRC=<src/> COI_WORK=<work folder> COPI=B UNIT=school
    uv run python -I src/supplementary/known_at_due_date/choices.py STORED OUT_DIR TABLES_DIR

In the scenarios with earlier rosters (exante_year and exante_year_temp of panelfit_nih.py), the listed
reviewers, their institutions, their fit, their papers and grants with the team, and the candidates' awards all
date from before the due date. Three inputs of the choice can be later:

    screen       candidates leave out the standing reviewers of the meeting that reviewed the application
    candidates   the candidates' schools come from award records within three years on either side of the
                 meeting, else from the nearest one
    reviewers    the listed reviewers' schools come from the roster of the meeting, else from their other roster
                 lines at the institution, else from their award records

Each is replaced by what was on record before the due date: candidates leave out the reviewers with a standing
seat in the year before the due date, and schools come from roster lines and award records up to the day before
it (award_before, rev_before and pi_before of build/use_members.py). The rest is as in panelfit_nih.py: the
panels at the meeting and their valuation, the ties at the applicant's own university, and the universities
that are counted by school.

The choice of the main analysis is rebuilt first. The script stops unless units and candidates equal
out/school_rule/units.parquet and the loss, the panel fit and the roster mean of every application equal STORED.
DRY=n takes about n applications.

STORED      nih_by_application.parquet of panelfit_nih.py with UNIT=school
OUT_DIR     by_application.parquet: the loss of every application under each choice (read by common_sample.py)
TABLES_DIR  foresight_temp.csv: the share of the fit advantage lost, on the applications of Fig. 5c

In foresight_temp.csv, scenario exante_year has panels of standing reviewers and exante_year_temp also has
temporary reviewers in the pool. replaced names the input that was replaced: `as stored` is the main analysis and
`all three` the choice with every input before the due date. change_points is the share lost minus the share as
stored, in percentage points, with its interval in change_lo and change_hi. Intervals resample study sections,
2,000 draws, seed 42, and a change is taken inside each draw. The intervals as stored come from these draws as
well; those printed in Fig. 5c are in results/nih/panel_fit/routes/foresight_temp.csv. random_share_pct is the
share lost when one of the institutions with a candidate, drawn at random, leaves, and target_in_pool_pct the
share of evaluations in which the targeted institution has an eligible reviewer in the pool at the meeting.
"""

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ["COI_SRC"])
stored, out, tables = (Path(x) for x in sys.argv[1:4])
sys.path[:0] = [str(SRC), str(SRC / "build")]
os.environ["USE_SYM"] = "0"
t0 = time.time()


def say(*x) -> None:
    print(*x, f"[{time.time() - t0:.0f}s]", flush=True)


import panelfit_eval as pe  # noqa: E402
import panelfit_foresight_temp as ft  # noqa: E402
import panelfit_nih as pf  # noqa: E402
import school_units as su  # noqa: E402
from paths import IN, OUT  # noqa: E402

say("scores and units loaded")
ns = {"__file__": str(SRC / "build" / "strategic_full.py"), "__name__": "setup"}
exec((SRC / "build" / "strategic_full.py").read_text().split("stand_cnt = ")[0], ns)
r, ai, cred_pool, focal_lf = ns["r"], ns["ai"], ns["cred_pool"], ns["focal_lf"]
say("set-up done")

# ---- schools, as in school_rule.py, and as of a day, as in build/use_members.py
SC = su.Schools(pd.read_parquet(OUT / "dept_rule" / "pi_dept.parquet"))
rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk = pd.read_csv(IN / "pi_links_all.csv", dtype=str)
rev = rm.merge(lk, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rev["pi_id"] = rev["pi_id"].astype(float).astype("int64")
SC.set_rosters(r, rev.groupby("person")["pi_id"].agg(list).to_dict())
text = (SRC / "build" / "use_members.py").read_text()
text = text[text.index("def award_before") : text.index("on_by = {pn_")]
exec(text)  # award_before, rev_before, pi_before
MULTI, ALL = SC.multi, su.ALL

IX = pf.IX
U0 = pd.read_parquet(OUT / "school_rule" / "units.parquet")
keys = ["project_num", "person", "kind"]
U0 = U0.drop_duplicates(keys).set_index(keys).reindex(pd.MultiIndex.from_frame(IX[keys]))
UID0, CAND0 = U0["uid"].to_numpy(dtype=object), U0["cand"].to_numpy(dtype=bool)
person_, cid0_, kind_ = (IX[c].to_numpy(dtype=object) for c in ("person", "cid", "kind"))
D64 = "datetime64[D]"
mday = dict(zip(ai.index, ai["mdate"].values.astype(D64).astype(np.int64), strict=True))
dday = dict(zip(ai.index, ai["due"].values.astype(D64), strict=True))
AG, CODE = ai["agenda"].to_dict(), ai["code"].to_dict()
OWN = {k: {int(i) for i in v if i is not None and not pd.isna(i)} for k, v in ai["all_pi_ids"].items()}
APP = ai["cid"].to_dict()
rs = r[~r["temp"]]
seats = {
    k: (v["date"].values.astype(D64), v["last_first"].to_numpy(dtype=object)) for k, v in rs.groupby("code")
}
YEAR = np.timedelta64(365, "D")
_listed = {}


def listed(code: str, due: np.datetime64) -> set:
    """Reviewers with a standing seat on the study section in the year before the due date (surname and first name)."""
    if (code, due) not in _listed:
        d, lf = seats.get(code, (np.array([], dtype=D64), np.array([], dtype=object)))
        _listed[code, due] = set(lf[(d >= due - YEAR) & (d < due)])
    return _listed[code, due]


def cands(pn: str, cid: str, screen: set) -> np.ndarray:
    """cands_at of school_rule.py with the reviewers to leave out given."""
    v = cred_pool.get((cid, CODE[pn]))
    if v is None:
        return np.array([], dtype=np.int64)
    due = np.datetime64(dday[pn])
    m = (v[0] < due) & (v[0] >= due - np.timedelta64(5 * 365, "D"))
    return np.unique(
        [int(p) for p, lf in zip(v[1][m], v[2][m], strict=True) if int(p) not in OWN[pn] and lf not in screen]
    ).astype(np.int64)


def flag(rs_: int, um: int, cu: list, cid: str) -> bool:
    """Whether the unit holds a candidate: school_flags of school_rule.py, its upper rule."""
    if not cu:
        return False
    if cid not in MULTI or rs_ < 2:
        return True
    return any(u[0] < 2 or (u[1] & um) > 0 for u in cu)


# mode -> (reviewers' schools, candidates' schools, screen); 0 as stored, 1 before the due date
MODES = {
    "as stored": (0, 0, 0),
    "screen": (0, 0, 1),
    "candidates": (0, 1, 0),
    "reviewers": (1, 0, 0),
    "all three": (1, 1, 1),
}


def units(pn: str) -> dict:
    """mode -> (unit of every row of the application, whether the unit holds a candidate, for rows of kind due)."""
    rows = pf.groups[pn]
    per, cid, kd = person_[rows], cid0_[rows], kind_[rows]
    day, due = mday[pn], dday[pn]
    before = int(due.astype(np.int64)) - 1
    screens = focal_lf.get(AG[pn], set()), listed(CODE[pn], due)
    info = [None, None]
    info[0] = [SC.rev_unit(AG[pn], p, c, day) if c else (-2, 0) for p, c in zip(per, cid, strict=True)]
    info[1] = [
        i if k == "meet" or not c else rev_before(p, c, before)  # noqa: F821
        for i, p, c, k in zip(info[0], per, cid, kd, strict=True)
    ]
    names = [None, None]
    for w in (0, 1):
        comp = {}
        for c in {c for c in cid if c in MULTI}:
            comp[c] = su.components({i[1] for i, x in zip(info[w], cid, strict=True) if x == c and i[0] >= 2})
        u, m = [], []
        for p, c, (s, k) in zip(per, cid, info[w], strict=True):
            if not c:
                u.append(""), m.append(0)
            elif c not in MULTI:
                u.append(c), m.append(ALL)
            elif s >= 2:
                g = next(g for g in comp[c] if g & k)
                u.append(f"{c}|{su.name(g)}"), m.append(g)
            else:
                u.append(f"{c}|?{p}"), m.append(0)
        names[w] = (np.array(u, dtype=object), m)
    res, memo = {}, {}
    isdue = kd == "due"
    for mode, (w, y, z) in MODES.items():
        u, m = names[w]
        f = np.zeros(len(rows), bool)
        for i in np.flatnonzero(isdue):
            c = cid[i]
            if not c:
                continue
            if (c, y, z) not in memo:
                L = cands(pn, c, screens[z])
                memo[c, y, z] = [
                    (pi_before(int(q), c, before) if y else SC.pi_unit(int(q), c, day))  # noqa: F821
                    for q in L
                ]
            f[i] = flag(info[w][i][0], m[i], memo[c, y, z], c)
        res[mode] = (u, f)
    return res


def app(pn: str) -> tuple:
    rows = pf.groups[pn]
    res = units(pn)
    due = kind_[rows] == "due"
    dm, d = rows[~due], rows[due]
    U = res["as stored"]
    same = bool((U[0] == UID0[rows]).all() and (U[1][due] == CAND0[d]).all())
    n = {"due_rows": int(due.sum()), "at_own_university": int((cid0_[d] == APP[pn]).sum())}
    for mode, (u, f) in res.items():
        n["flag|" + mode] = int((f[due] != U[1][due]).sum())
        n["unit|" + mode] = int((u[due] != U[0][due]).sum())
        own = (cid0_[d] == APP[pn]) & (cid0_[d] != "")
        n["own|" + mode] = int((own & (u[due] != U[0][due])).sum())
    ev = []
    if len(d):
        Sm, Sd = np.asarray(pf.S[dm]), np.asarray(pf.S[d])
        el, tmp, per = pf.el_[dm], pf.tmp_[dm], person_[dm]
        d_el, d_per = pf.el_[d], person_[d]
        pos = {p: i for i, p in enumerate(per)}
        done = {}
        for mode, (u, f) in res.items():
            if done and (u == U[0]).all() and (f == U[1]).all():  # nothing changes for this application
                ev += [(q[0], q[1], mode, *q[3:]) for q in done["as stored"]]
                continue
            cid, d_cid, d_f = u[~due], u[due], f[due]
            gmap, grp = {}, np.zeros(len(dm), dtype=int)
            for i, c in enumerate(cid):
                grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
            loc, d_loc = {}, np.zeros(len(d), dtype=int)
            for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
                d_loc[i] = loc.setdefault(c or "|" + p, len(loc))
            to_meet = np.zeros(len(loc) + 1, dtype=int)
            for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
                g = gmap.get(c, 0) if c else (int(grp[pos[p]]) if p in pos else 0)
                if (
                    c and not g and "|?" in c and p in pos
                ):  # the school became known on the roster of the meeting
                    g = int(grp[pos[p]]) if str(cid[pos[p]]).split("|")[0] == c.split("|")[0] else 0
                to_meet[d_loc[i]] = g
            d_cand = {int(x) for x in d_loc[d_f]}
            acc = {"exante_year": pe.Acc(), "exante_year_temp": pe.Acc()}
            for j in range(pf.K):
                for a, b in ((pf.IA, pf.IB), (pf.IB, pf.IA)):
                    sel, mea = Sm[:, a, j], Sm[:, b, j]
                    fin = np.isfinite(sel) & np.isfinite(mea)
                    st = fin & ~tmp
                    if st.sum() < 5:
                        continue
                    ds = Sd[:, a, j]
                    keep = np.isfinite(ds)
                    c = keep & d_el
                    if keep.sum() < 5 or not c.any():
                        continue
                    t = pe.choose(ds, c, d_loc, 3, cand=d_cand, scale=None)
                    t = pf.remap({q: t[q] for q in ("maxc", "cmean") if q in t}, to_meet)
                    if not t:
                        continue
                    rr, rg = to_meet[d_loc[c]], to_meet[np.unique(d_loc[c])]
                    acc["exante_year"].add_targets(
                        pe.evaluate(
                            sel[st], mea[st], el[st], grp[st], np.ones(st.sum(), bool), 3, t, rr, rg, 4
                        )
                    )
                    acc["exante_year_temp"].add_targets(
                        pe.evaluate(sel[fin], mea[fin], el[fin], grp[fin], ~tmp[fin], 3, t, rr, rg, 4)
                    )
            done[mode] = [
                (pn, v, mode, q["route"], q["n_eval"], q["fix"], q["panel"], q["roster_mean"], q["hit"])
                for v, ac in acc.items()
                for q in ac.rows({"project_num": pn, "variant": v, "mode": mode})[0]
                if q["route"] in ("maxc", "cmean")
            ]
            ev += done[mode]
    return same, n, ev


def chunk(pns: list) -> tuple:
    x = [app(pn) for pn in pns]
    return sum(not i[0] for i in x), pd.DataFrame([i[1] for i in x]).sum(), [e for i in x for e in i[2]]


if __name__ == "__main__":
    pns = [pn for pn in pf.groups if pn in mday]
    if os.environ.get("DRY"):
        pns = pns[:: max(1, len(pns) // int(os.environ["DRY"]))]
    parts = [pns[i : i + 100] for i in range(0, len(pns), 100)]
    bad, N, rows = 0, 0, []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        for b, n, e in pool.imap_unordered(chunk, parts):
            bad, N, rows = bad + b, N + n, rows + e
    say(f"applications {len(pns)}; units and candidates differ from the stored table in {bad}")
    E = pd.DataFrame(
        rows,
        columns=["project_num", "variant", "mode", "route", "n_eval", "fix", "panel", "roster_mean", "hit"],
    )
    S = pd.read_parquet(
        stored,
        columns=["project_num", "variant", "k", "route", "n_eval", "fix", "panel", "roster_mean", "hit"],
    )
    S = S[(S["k"] == "3") & S["route"].isin(["maxc", "cmean"]) & S["variant"].isin(ft.CASES)].drop(
        columns="k"
    )
    key = ["project_num", "variant", "route"]
    A = E[E["mode"] == "as stored"].drop(columns="mode").set_index(key).sort_index()
    B = (
        S[S["variant"].isin(["exante_year", "exante_year_temp"]) & S["project_num"].isin(pns)]
        .set_index(key)
        .sort_index()
    )
    ok = A.index.equals(B.index)
    gap = {c: float(np.abs(A[c].to_numpy() - B.reindex(A.index)[c].to_numpy()).max()) for c in B.columns}
    say(f"stored rows {len(B)}, rebuilt {len(A)}, same keys {ok}, largest gaps {gap}")
    assert bad == 0 and ok and max(gap.values()) < 1e-6

    # ---- the applications ranked in all four scenarios of Fig. 5c
    m = S[S["route"] == "maxc"].dropna(subset=["fix", "panel", "roster_mean"])
    common = set.intersection(*[set(m.loc[m["variant"] == v, "project_num"]) for v in ft.CASES])
    code = ai["code"]
    res = []
    for v in ("exante_year", "exante_year_temp"):
        W = {}
        for mode in MODES:
            x = E[(E["variant"] == v) & (E["mode"] == mode)]
            t, c = (x[x["route"] == q].set_index("project_num") for q in ("maxc", "cmean"))
            W[mode] = pd.DataFrame(
                {
                    "loss": t["fix"],
                    "adv": t["panel"] - t["roster_mean"],
                    "rloss": c["fix"].reindex(t.index),
                    "hit": t["hit"],
                }
            )
        for mode in MODES:
            on = W[mode].index.intersection(sorted(common))
            both = on.intersection(W["as stored"].index)
            z, y = W[mode].loc[both], W["as stored"].loc[both]
            w = pd.concat([z[["loss", "adv"]].add_suffix("|1"), y[["loss", "adv"]].add_suffix("|0")], axis=1)
            w["cluster"] = code.reindex(both).to_numpy()
            b = ft.resample(w, ["loss|1", "adv|1", "loss|0", "adv|0"], np.random.default_rng(42))
            q = lambda s: np.percentile(s, [2.5, 97.5])  # noqa: E731
            res.append(
                {
                    "scenario": v,
                    "replaced": mode,
                    "applications": len(both),
                    "mean_loss": z["loss"].mean(),
                    "mean_loss_as_stored": y["loss"].mean(),
                    "share_lost_pct": 100 * z["loss"].sum() / z["adv"].sum(),
                    "share_lo": q(100 * b[:, 0] / b[:, 1])[0],
                    "share_hi": q(100 * b[:, 0] / b[:, 1])[1],
                    "share_lost_as_stored_pct": 100 * y["loss"].sum() / y["adv"].sum(),
                    "change_points": 100
                    * (z["loss"].sum() / z["adv"].sum() - y["loss"].sum() / y["adv"].sum()),
                    "change_lo": q(100 * (b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]))[0],
                    "change_hi": q(100 * (b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]))[1],
                    "random_share_pct": 100 * z["rloss"].sum() / z["adv"].sum(),
                    "target_in_pool_pct": 100 * z["hit"].mean(),
                    "applications_with_the_same_loss_pct": 100
                    * (np.abs(z["loss"] - y["loss"]) < 1e-12).mean(),
                }
            )
    R = pd.DataFrame(res)
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    R.to_csv(tables / "foresight_temp.csv", index=False)
    E[E["route"] == "maxc"].to_parquet(out / "by_application.parquet", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(N.astype(int).to_string())
    print(R.set_index(["scenario", "replaced"]).T.to_string())
    say("done")
