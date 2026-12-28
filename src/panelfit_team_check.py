"""Check for the aimed institutional tie at NIH: institutions that already host a team member.

    UNIT=school COPI=B uv run python -I src/panelfit_team_check.py

panelfit_nih.py leaves standing reviewers at a co-PI institution in the pool, so the institution removed for
the aimed tie can be one where the application already has a team member. For panels of three and the main
variant, this script repeats the aimed tie three ways:
  main    as in panelfit_nih.py (must reproduce its maxc and cmean rows);
  choice  the institution is chosen among candidate institutions with no team member; the pool is unchanged;
  fixed   standing reviewers at an institution with a team member count as tied and leave the pool.
For each application it also records how many candidate institutions it has, how many of them host a team
member, and in what share of the evaluations the institution chosen in `main` hosts one and a panel member
sits at one.
Reads what panelfit_nih.py reads; writes out/panel_fit_routes/team_check/{by_application.parquet,summary.txt}
(out/panel_fit_routes_school with UNIT=school).
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "build")]
import panelfit_eval as pe  # noqa: E402
import panelfit_nih as N  # noqa: E402  (its module-level set-up; the run itself is under __main__ there)

DEST = N.DEST / "team_check"
KEEP = ("maxc", "cmean", "max")
VARIANTS = ("main", "choice", "fixed")
K3, MIN_EL = 3, 4


def app(pn: str) -> list:
    rows = N.groups[pn]
    m = rows[N.kind[rows] == "meet"]
    Sm = np.asarray(N.S[m])
    el, cid, tmp = N.el_[m], N.cid_[m], N.tmp_[m]
    team = N.copi_[m] & el
    gmap, grp = {}, np.zeros(len(m), dtype=int)
    for i, c in enumerate(cid):
        grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    cc = N.CAND.get(pn, set())
    cand = {gmap[c] for c in cc if c in gmap}
    tg = set(grp[team & ~tmp].tolist())  # institutions with a team member and a standing reviewer in the pool
    free = cand - tg
    acc = {v: pe.Acc() for v in VARIANTS}
    n_ev = hit = pan = 0
    for j in range(N.K):
        for a, b in ((N.IA, N.IB), (N.IB, N.IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            st = np.isfinite(sel) & np.isfinite(mea) & ~tmp
            if st.sum() < 5:
                continue
            s, x, e, g, tm = sel[st], mea[st], el[st], grp[st], team[st]
            ones = np.ones(st.sum(), bool)
            if not e.any():
                continue
            sc = s.std(ddof=1)
            t = pe.choose(s, e, g, K3, cand=cand, scale=sc)
            r = pe.evaluate(s, x, e, g, ones, K3, t, g[e], np.unique(g[e]), MIN_EL)
            acc["main"].add_targets({k: v for k, v in r.items() if k in KEEP})
            if "maxc" in r:
                n_ev += 1
                hit += t["maxc"] in tg
                o = np.flatnonzero(e)
                o = o[np.argsort(-s[o], kind="stable")][:K3]
                pan += bool(tm[o].any())
            t = pe.choose(s, e, g, K3, cand=free, scale=sc)
            r = pe.evaluate(s, x, e, g, ones, K3, t, g[e], np.unique(g[e]), MIN_EL)
            acc["choice"].add_targets({k: v for k, v in r.items() if k in KEEP})
            e3 = e & ~tm
            if e3.any():
                t = pe.choose(s, e3, g, K3, cand=free, scale=sc)
                r = pe.evaluate(s, x, e3, g, ones, K3, t, g[e3], np.unique(g[e3]), MIN_EL)
                acc["fixed"].add_targets({k: v for k, v in r.items() if k in KEEP})
    extra = {
        "n_cand": len(cand),
        "n_cand_team": len(cand & tg),
        "n_team_seats": int((team & ~tmp).sum()),
        "n_eval_maxc": n_ev,
        "maxc_team": hit / n_ev if n_ev else np.nan,
        "panel_team": pan / n_ev if n_ev else np.nan,
    }
    out = []
    for v, ac in acc.items():
        out += ac.rows({"project_num": pn, "variant": v, "k": "3"} | extra)[0]
    return out


def chunk(pns: list) -> list:
    out = []
    for pn in pns:
        out += app(pn)
    return out


def shares(A: pd.DataFrame, v: str, keep=None) -> tuple:
    """n, aimed share and random share (percent of the summed fit advantage) for one variant."""
    x = A[A["variant"] == v]
    z = x[x["route"] == "maxc"].dropna(subset=["fix", "panel", "roster_mean"]).set_index("project_num")
    if keep is not None:
        z = z.loc[z.index.intersection(keep)]
    c = x[x["route"] == "cmean"].set_index("project_num")
    adv = (z["panel"] - z["roster_mean"]).sum()
    rl = c["fix"].reindex(z.index)
    return len(z), 100 * z["fix"].sum() / adv, 100 * rl.sum() / adv, z.index


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    pns = list(N.groups)
    if os.environ.get("COI_DRY"):
        pns = pns[: int(os.environ["COI_DRY"])]
    parts = [pns[i : i + 100] for i in range(0, len(pns), 100)]
    rows = []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        for r in pool.imap_unordered(chunk, parts):
            rows += r
    A = pd.DataFrame(rows)
    A.to_parquet(DEST / "by_application.parquet", index=False)
    log = []
    n, a, r, ix = shares(A, "main")
    log.append(f"main: applications {n}, aimed {a:.2f}%, random {r:.2f}%")
    M = A[(A["variant"] == "main") & (A["route"] == "maxc")].set_index("project_num").loc[ix]
    has = M.index[M["n_cand_team"] > 0]
    log.append(
        f"of these, with a pool reviewer at a team institution {int((M['n_team_seats'] > 0).sum())}, "
        f"with a candidate institution that hosts a team member {len(has)}, "
        f"where the chosen institution hosts one in some evaluation {int((M['maxc_team'] > 0).sum())} "
        f"(in more than half {int((M['maxc_team'] > 0.5).sum())}; "
        f"mean share of evaluations {M['maxc_team'].mean():.5f}), "
        f"with a panel member at one in at least one evaluation {int((M['panel_team'] > 0).sum())}"
    )
    for v in ("choice", "fixed"):
        n2, a2, r2, ix2 = shares(A, v)
        _, a1, r1, _ = shares(A, "main", ix2)
        log.append(
            f"{v}: applications {n2}, aimed {a2:.2f}%, random {r2:.2f}% | main on the same applications: "
            f"aimed {a1:.2f}%, random {r1:.2f}%"
        )
        if len(has):
            k = ix2.intersection(has)
            _, a3, r3, _ = shares(A, v, k)
            _, a4, r4, _ = shares(A, "main", k)
            log.append(
                f"  among the {len(k)} with a candidate institution that hosts a team member: "
                f"{v} aimed {a3:.2f}%, "
                f"random {r3:.2f}% | main aimed {a4:.2f}%, random {r4:.2f}%"
            )
    (DEST / "summary.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
