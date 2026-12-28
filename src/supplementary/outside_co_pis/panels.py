"""Loss in panel fit from the exclusions that the institutions of outside co-PIs create (NIH).

    uv run python -I src/supplementary/outside_co_pis/panels.py        # after ties.py; 48 processes, 180 GB, 15 minutes

The arrays, institution groups and functions are those of src/panelfit_nih.py and src/panelfit_eval.py, loaded without running them: five
papers a half, 20 splits, both directions, panels of three, vacancies filled in order of fit.

Before: the panel is drawn from reviewers without a fixed tie (the pool of Fig. 2, which keeps the reviewers at co-PI institutions).
After: the same without the reviewers whom an outside co-PI's institution excludes (`main`, schools not known to differ; `sure`, the same
school or an institution with one school; `loose`, the same university). Pools: `standing`, and `all` (standing and temporary). The roster
mean is that of the scored standing reviewers in both pools. An application without a new exclusion has a loss of zero.

Writes to work/out/supplementary/outside_co_pis/ (application-level):
panels.parquet   application x pool x version: evaluations, fit advantage before, loss, loss from as many reviewers removed at random,
                 share of evaluations in which a newly excluded reviewer sat on the panel, reviewers removed
events.parquet   application: new exclusions among the three best-matched eligible reviewers by the full fit score, for both pools
Gate: the losses from the collaborative and the institutional tie (routes A and B) of src/panelfit_nih.py are rebuilt for every application with
a new exclusion and for 1,000 others."""

# ruff: noqa: B007, B023, E741

import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
O = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "supplementary" / "outside_co_pis"
O.mkdir(parents=True, exist_ok=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import panelfit_eval as pe  # noqa: E402
import panelfit_nih as pn  # noqa: E402

K3 = 3
IX = pn.IX
meet = pn.kind == "meet"
key = pd.MultiIndex.from_arrays([IX["project_num"], IX["person"]])
T = pd.read_parquet(pn.WORK_OUT / "school_rule" / "ties.parquet")
T = T[T["where"] == "co-PI institution"].set_index(["project_num", "person"])
assert T.index.is_unique
at_ = meet & np.asarray(key.isin(T.index))
hi_ = at_ & T["hi"].reindex(key).fillna(False).to_numpy(dtype=bool)
lo_ = at_ & T["lo"].reindex(key).fillna(False).to_numpy(dtype=bool)
assert ((pn.copi_ & ~pn.home_ & meet) == hi_).all(), "the school rule and the list of ties differ"
full_ = IX["sim_main"].to_numpy(dtype=float)


def top3(vals: np.ndarray, ok: np.ndarray, new: np.ndarray) -> tuple:
    """Scored eligible reviewers, new exclusions among the first three, whether the first one is new."""
    e = np.flatnonzero(ok & np.isfinite(vals))
    o = e[np.argsort(-vals[e], kind="stable")][:3]
    return len(e), int(new[o].sum()), bool(len(o) and new[o[0]])


def app(p: str) -> tuple:
    rows = pn.groups[p]
    m = rows[pn.kind[rows] == "meet"]
    Sm = np.asarray(pn.S[m])
    el, tmp = pn.el_[m], pn.tmp_[m]
    new = {"main": hi_[m] & el, "sure": lo_[m] & el, "loose": at_[m] & el}
    assert (new["main"] == (pn.copi_[m] & el)).all()
    acc = {(q, v): [] for q in ("standing", "all") for v in new}
    for j in range(pn.K):
        for a, b in ((pn.IA, pn.IB), (pn.IB, pn.IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            fin = np.isfinite(sel) & np.isfinite(mea)
            st = fin & ~tmp
            if st.sum() < 5:
                continue
            rm = float(mea[st].mean())
            for q, keep in (("standing", st), ("all", fin)):
                e = np.flatnonzero(keep & el)
                o = e[np.argsort(-sel[e], kind="stable")]
                v = mea[o]
                for name, t in new.items():
                    x = t[o]
                    left = int((~x).sum())
                    if left < K3 + 1:
                        continue
                    bf = float(v[:K3].mean())
                    if x.any():
                        af, rf = float(v[~x][:K3].mean()), float(pe.weights(len(v), K3)[left - K3] @ v)
                    else:
                        af = rf = bf
                    acc[(q, name)].append((bf - rm, bf - af, bf - rf, float(x[:K3].any()), int(x.sum())))
    panels = []
    for (q, name), z in acc.items():
        if name != "main" and not at_[m].any():
            continue
        if z:
            panels.append((p, q, name, len(z), *np.mean(z, axis=0)))
    f = full_[m]
    ev = [p, int((np.isfinite(f) & ~tmp).sum())]
    for q, keep in (("standing", ~tmp), ("all", np.ones(len(m), bool))):
        ev += [
            *top3(f, el & keep, new["main"]),
            *top3(f, el & keep, new["sure"])[1:],
            *top3(f, el & keep, new["loose"])[1:],
        ]
        ev += [int((new[x] & keep).sum()) for x in new]
    return panels, ev


def gate(p: str) -> list:
    """Routes A and B, as src/panelfit_nih.py."""
    rows = pn.groups[p]
    m = rows[pn.kind[rows] == "meet"]
    Sm, el, tmp, me = np.asarray(pn.S[m]), pn.el_[m], pn.tmp_[m], pn.self_[m]
    co = pn.collab_[m] & ~me
    team = pn.copi_[m] & el
    today, inst = el & ~team, ~me & ~co & (~el | team)
    ac = pe.Acc()
    for j in range(pn.K):
        for a, b in ((pn.IA, pn.IB), (pn.IB, pn.IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            st = np.isfinite(sel) & np.isfinite(mea) & ~tmp
            if st.sum() < 5:
                continue
            ones = np.ones(st.sum(), bool)
            ac.add_recusal("A", pe.recusal(sel[st], mea[st], today[st], co[st], ones, K3))
            ac.add_recusal("B", pe.recusal(sel[st], mea[st], today[st], inst[st], ones, K3))
    return ac.rows(
        {
            "project_num": p,
            "inst_from_co_pi": bool((team & ~tmp).any()),
            "inst_from_applicant": bool((inst & ~team & ~tmp).any()),
        }
    )[0]


def chunk(ps: list) -> tuple:
    r = [app(p) for p in ps]
    return [y for x in r for y in x[0]], [x[1] for x in r]


if __name__ == "__main__":
    ps = list(pn.groups)
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    parts = [ps[i : i + 200] for i in range(0, len(ps), 200)]
    A, E = [], []
    with Pool(n) as pool:
        for x, y in pool.imap(chunk, parts):
            A += x
            E += y
        print("applications", len(E), flush=True)
        P = pd.DataFrame(
            A,
            columns=[
                "project_num",
                "pool",
                "version",
                "n_eval",
                "adv",
                "loss",
                "rand",
                "on_panel",
                "removed",
            ],
        )
        P.to_parquet(O / "panels.parquet", index=False)
        cols = ["project_num", "scored_standing"]
        for q in ("standing", "all"):
            cols += [
                f"{q}_{c}"
                for c in (
                    "eligible",
                    "top3_main",
                    "first_main",
                    "top3_sure",
                    "first_sure",
                    "top3_loose",
                    "first_loose",
                    "new_main",
                    "new_sure",
                    "new_loose",
                )
            ]
        pd.DataFrame(E, columns=cols).to_parquet(O / "events.parquet", index=False)
        # ---- gate
        w = P[(P["version"] == "main") & (P["removed"] > 0)]["project_num"].unique().tolist()
        rest = sorted(set(ps) - set(w))
        w += [rest[i] for i in np.random.default_rng(42).choice(len(rest), 1000, replace=False)]
        G = pd.DataFrame([y for x in pool.imap(gate, w, chunksize=50) for y in x])
    f = pn.WORK_OUT / "panel_fit_routes_school" / "nih_by_application.parquet"
    B = pd.read_parquet(
        f,
        columns=["project_num", "variant", "k", "route", "n_eval", "n_base", "fix", "r_fix"],
        filters=[("variant", "==", "main"), ("k", "==", "3")],
    )
    B = B[B["route"].isin(["A", "B"])]
    J = G.merge(B, on=["project_num", "route"], suffixes=("", "_stored"), how="left")
    print(
        "route rows rebuilt",
        len(J),
        "| not in the stored run",
        int(J["n_eval_stored"].isna().sum()),
        "| evaluations differ",
        int((J["n_eval"] != J["n_eval_stored"]).sum()),
        "| largest difference in the loss",
        float((J["fix"].fillna(0) - J["fix_stored"].fillna(0)).abs().max()),
        flush=True,
    )
