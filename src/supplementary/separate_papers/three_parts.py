"""NIH, panels of three: the aimed institution chosen on papers that neither seat the panel nor measure the loss.

    COI_SRC=<copy of src/> COI_WORK=<work folder> COPI=B UNIT=school SUPP_OUT=<folder> THIRD=<third.npy>
    uv run python -I src/supplementary/separate_papers/three_parts.py

In the main analysis (panelfit_nih.py) one half of each reviewer's papers seats the panel and chooses the
institution, and the other half measures the loss. Here the pool is cut to the reviewers who also have a third
set of five papers (third_scores.py) and every evaluation is made twice on the same panel, the same measuring
half and the same candidate institutions:

    same     the institution is chosen on the papers that seat the panel, as in the main analysis
    other    the institution is chosen on the third set

in the four cases of panelfit_nih.py: `main`, `temp` (temporary reviewers join the pool), `exante_year` (chosen
on the standing rosters of the year before the due date) and `exante_year_temp`. An evaluation counts only when
both choices leave a panel of three. The two routes of the rule, which choose nobody, are carried in the same
pool under scheme `ties`. The functions of panelfit_eval.py are used unchanged.

Before the run, FULL_POOL=1 with CHECK=n repeats the n first and n last applications with the full pool of the
main analysis and compares the scheme `same` with the stored table (STORED), row by row. Writes
SUPP_OUT/parts_by_application.parquet.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ["COI_SRC"])
sys.path[:0] = [str(SRC), str(SRC / "build")]
import panelfit_nih as pn  # noqa: E402

pe = pn.pe
assert pn.UNIT == "school"
DEST = Path(os.environ["SUPP_OUT"])
K, IA, IB = pn.K, pn.IA, pn.IB
KK, MIN_EL = 3, 4
CASES = ("main", "temp", "exante_year", "exante_year_temp")
KEEP = ("max", "maxc", "cmean")
FIX = pe.TF.index("fix")
CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
FULL = os.environ.get("FULL_POOL", "") == "1"
C3 = None if FULL else np.load(os.environ["THIRD"], mmap_mode="r")
assert FULL or C3.shape == (len(pn.IX), K)


def some(t: dict) -> dict:
    return {n: t[n] for n in KEEP if n in t}


def app(pnum: str) -> list:
    rows = pn.groups[pnum]
    m = rows[pn.kind[rows] == "meet"]
    d = rows[pn.kind[rows] == "due"]
    Sm, Sd = np.asarray(pn.S[m]), np.asarray(pn.S[d])
    Cm, Cd = (None, None) if FULL else (np.asarray(C3[m]), np.asarray(C3[d]))
    el, cid, tmp, per = pn.el_[m], pn.cid_[m], pn.tmp_[m], pn.per_[m]
    me = pn.self_[m]
    co = pn.collab_[m] & ~me
    team = pn.copi_[m] & el
    today = el & ~team
    inst = ~me & ~co & (~el | team)
    gmap, grp = {}, np.zeros(len(m), dtype=int)
    for i, c in enumerate(cid):
        grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    pos = {p: i for i, p in enumerate(per)}
    cc = pn.CAND.get(pnum, set())
    cand = {gmap[c] for c in cc if c in gmap}
    d_el, d_cid, d_per = pn.el_[d], pn.cid_[d], pn.per_[d]
    loc, d_loc = {}, np.zeros(len(d), dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        d_loc[i] = loc.setdefault(c or "|" + p, len(loc))
    to_meet = np.zeros(len(loc) + 1, dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        to_meet[d_loc[i]] = gmap.get(c, 0) if c else (int(grp[pos[p]]) if p in pos else 0)
    d_cand = {int(d_loc[i]) for i, c in enumerate(d_cid) if c in cc}
    schemes = ("same",) if FULL else ("same", "other")
    acc = {(v, s): pe.Acc() for v in CASES for s in schemes}
    ties = {v: pe.Acc() for v in ("main", "temp")}
    count = {
        (v, s): np.zeros(4) for v in CASES for s in schemes
    }  # evaluations, on the panel, same choice, dropped

    def both(v: str, ts: dict, ev, named: dict) -> None:
        """One evaluation under every scheme; it counts when the aimed institution can be measured under each. ts: the
        targets as groups of the meeting; named: the targets as groups of the roster they are chosen on."""
        rs = {s: ev(t) for s, t in ts.items()}
        have = [s for s in rs if "maxc" in rs[s]]
        if not FULL and 0 < len(have) < len(rs):
            for s in rs:
                count[v, s][3] += 1
            return
        for s, r in rs.items():
            acc[v, s].add_targets(r)
            if have:
                count[v, s] += (1, r["maxc"][0][FIX] != 0, named[s]["maxc"] == named["same"]["maxc"], 0)

    for j in range(K):
        for a, b in ((IA, IB), (IB, IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            fin = np.isfinite(sel) & np.isfinite(mea)
            if not FULL:
                fin &= np.isfinite(Cm[:, j])
            st = fin & ~tmp
            if st.sum() < 5:
                continue
            s, x, e, g = sel[st], mea[st], el[st], grp[st]
            ones = np.ones(st.sum(), bool)
            aim = ~tmp[fin]
            sf, xf, gf, ef = sel[fin], mea[fin], grp[fin], el[fin]
            read = {"same": (s, sf)} if FULL else {"same": (s, sf), "other": (Cm[st, j], Cm[fin, j])}
            if e.any():
                ts = {n: some(pe.choose(y[0], e, g, KK, cand=cand)) for n, y in read.items()}
                both(
                    "main",
                    ts,
                    lambda t, s=s, x=x, e=e, g=g, o=ones: pe.evaluate(
                        s, x, e, g, o, KK, t, g[e], np.unique(g[e]), MIN_EL
                    ),
                    ts,
                )
            if (ef & aim).any():
                ts = {n: some(pe.choose(y[1], ef, gf, KK, aim=aim, cand=cand)) for n, y in read.items()}
                ga = gf[ef & aim]
                both(
                    "temp",
                    ts,
                    lambda t, s=sf, x=xf, e=ef, g=gf, o=aim, ga=ga: pe.evaluate(
                        s, x, e, g, o, KK, t, ga, np.unique(ga), MIN_EL
                    ),
                    ts,
                )
            ties["main"].add_recusal("A", pe.recusal(s, x, today[st], co[st], ones, KK))
            ties["main"].add_recusal("B", pe.recusal(s, x, today[st], inst[st], ones, KK))
            ties["temp"].add_recusal("A", pe.recusal(sf, xf, today[fin], co[fin], aim, KK))
            ties["temp"].add_recusal("B", pe.recusal(sf, xf, today[fin], inst[fin], aim, KK))
            if not len(d):
                continue
            ds = Sd[:, a, j]
            keep = np.isfinite(ds) if FULL else np.isfinite(ds) & np.isfinite(Cd[:, j])
            c = keep & d_el
            if keep.sum() < 5 or not c.any():
                continue
            read = {"same": ds} if FULL else {"same": ds, "other": Cd[:, j]}
            named = {n: some(pe.choose(y, c, d_loc, KK, cand=d_cand)) for n, y in read.items()}
            ts = {n: pn.remap(t, to_meet) for n, t in named.items()}
            rr, rg = to_meet[d_loc[c]], to_meet[np.unique(d_loc[c])]
            both(
                "exante_year",
                ts,
                lambda t, s=s, x=x, e=e, g=g, o=ones, rr=rr, rg=rg: pe.evaluate(
                    s, x, e, g, o, KK, t, rr, rg, MIN_EL
                ),
                named,
            )
            both(
                "exante_year_temp",
                ts,
                lambda t, s=sf, x=xf, e=ef, g=gf, o=aim, rr=rr, rg=rg: pe.evaluate(
                    s, x, e, g, o, KK, t, rr, rg, MIN_EL
                ),
                named,
            )
    out = []
    for (v, s), ac in acc.items():
        n = dict(
            zip(("n_pairs", "n_on_panel", "n_same_choice", "n_dropped"), count[v, s].tolist(), strict=True)
        )
        out += ac.rows({"project_num": pnum, "variant": v, "scheme": s} | n)[0]
    for v, ac in ties.items():
        out += ac.rows({"project_num": pnum, "variant": v, "scheme": "ties"})[0]
    return out


def chunk(pns: list) -> list:
    return [r for p in pns for r in app(p)]


def run(pns: list) -> pd.DataFrame:
    rows = []
    with Pool(CPUS) as pool:
        for r in pool.imap_unordered(chunk, [pns[i : i + 100] for i in range(0, len(pns), 100)]):
            rows += r
    return pd.DataFrame(rows)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    pns = list(pn.groups)
    if FULL:
        n = int(os.environ["CHECK"])
        pns = [*pns[:n], *pns[-n:]]
        A = run(pns)
        cols = ["fix", "panel", "roster_mean", "n_eval", "hit", "r_fix", "n_removed", "n_base"]
        old = pd.read_parquet(os.environ["STORED"], columns=["project_num", "variant", "k", "route", *cols])
        old = old[
            (old["k"] == "3")
            & old["variant"].isin(CASES)
            & old["route"].isin([*KEEP, "A", "B"])
            & old["project_num"].isin(set(pns))
        ]
        new = A[~((A["scheme"] == "ties") & (A["variant"] == "temp"))]
        j = old.merge(
            new,
            on=["project_num", "variant", "route"],
            how="outer",
            suffixes=("_old", "_new"),
            indicator=True,
        )
        print(
            f"full pool against the stored table, {len(pns)} applications:",
            j["_merge"].value_counts().to_dict(),
            flush=True,
        )
        assert (j["_merge"] == "both").all()
        for c in cols:
            x, y = j[c + "_old"].to_numpy(float), j[c + "_new"].to_numpy(float)
            gap, lone = np.nanmax(np.abs(x - y)), int((np.isnan(x) != np.isnan(y)).sum())
            print(f"  {c}: largest difference {gap:.3e}, missing in one only {lone}", flush=True)
            assert gap < 1e-9 and lone == 0
        sys.exit(0)
    A = run(pns)
    A.to_parquet(DEST / "parts_by_application.parquet", index=False)
    print(A.groupby(["variant", "scheme", "route"]).size().unstack(fill_value=0).to_string(), flush=True)
    W = A[A["route"] == "cmean"].pivot(
        index="project_num", columns=["variant", "scheme"], values=["fix", "panel", "roster_mean", "n_eval"]
    )
    for v in CASES:
        gap = {
            c: np.nanmax(np.abs((W[c, v, "same"] - W[c, v, "other"]).to_numpy(float)))
            for c in ("fix", "panel", "roster_mean", "n_eval")
        }
        D = A[(A["route"] == "maxc") & (A["variant"] == v) & (A["scheme"] == "other")]
        lone = (W["fix", v, "same"].isna() != W["fix", v, "other"].isna()).sum()
        print(
            f"{v}: random institution under the two schemes, largest gap {gap}, applications in one only"
            f" {int(lone)} | evaluations {int(D['n_pairs'].sum())}, dropped {int(D['n_dropped'].sum())} |"
            f" same institution chosen {D['n_same_choice'].sum() / D['n_pairs'].sum():.3f}",
            flush=True,
        )
