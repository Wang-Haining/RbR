"""A reviewer named in advance (NIH, panels of three): every step, in both reviewer pools, under three ways of naming.

    COI_SRC=<src/> COI_WORK=<work folder> COPI=B UNIT=school TIERS=<tiers.parquet> SUPP_OUT=<folder>
    uv run python -I src/supplementary/named_reviewer/named_pools.py

The splits and directions are those of panelfit_nih.py, whose set-up this script imports (nothing is written at
import). In each evaluation the reviewers with no fixed tie are ordered by fit, person by person; the first, second
and third are each taken in turn as the reviewer the applicant names. Two rosters: `due`, the standing rosters of the
year before the due date (the named reviewer may be absent from the meeting, may sit outside the panel of three, or may
have moved), and `meet`, the meeting roster (the named reviewers are the panel of three). The move is the one of the
cost analysis: all reviewers of the named reviewer's unit with no fixed tie leave the pool. The panel is seated from
the standing reviewers, or from the standing and temporary reviewers. Three ways of naming from the rosters before the
due date:

    due       by fit on the half of each reviewer's papers that also seats the panel
    due_b     by fit on the other half, the one the loss is measured on (its loss is not a cost: the half that
              names also values)
    due_all   by fit on all papers

Recorded per named reviewer and evaluation:

    exist, feas        there is a reviewer at this rank; the removal leaves three reviewers
    joined, assess     the unit is joined to the award records; the collaboration distance of its candidates could be
                       assessed (a PI of the application and a candidate are joined to author records)
    attend, in_pool    the reviewer is listed at the meeting; is a scored standing reviewer there
    in_panel, removed  sits on the panel of three before the move; is on it and belongs to the unit that leaves
    others             other panel members of the same unit
    loss               fit lost by the panel on the measuring half; direct: where the named reviewer is removed;
                       coll_only: where only others are; coll_event: others leave, the reviewer does not
    *_t                the same with temporary reviewers in the pool; rmean_t: the mean fit of that pool
    c_<layer>          the unit holds a candidate team member of the layer: any (the candidates of the main analysis),
                       d2 (within two steps of a PI in the coauthorship network before the due date), d1 (a coauthor of
                       a PI); c_<x>_<layer> is the product with <x>

Writes SUPP_OUT/pools_by_application.parquet. Rows hold sums over evaluations (divide by n_valid): rank 1, 2, 3; `all`,
the mean over every reviewer with no fixed tie (a reviewer named at random); and, per layer, `reach`, the mean over
those of the first three whose unit holds a candidate of the layer, in the n_reach evaluations where at least one does.
POOL=today takes the reviewers at an existing co-PI's institution out of the pool and of the reviewers that can be
named."""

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
TODAY = os.environ.get("POOL", "el") == "today"
K, IA, IB = pn.K, pn.IA, pn.IB
KK, MIN_EL = 3, 4
LAYERS = ("any", "d2", "d1")
BASE = (
    "exist",
    "feas",
    "joined",
    "assess",
    "attend",
    "in_pool",
    "in_panel",
    "removed",
    "others",
    "loss",
    "direct",
    "coll_only",
    "coll_event",
    "feas_t",
    "in_panel_t",
    "removed_t",
    "loss_t",
    "in_pool_t",
    "direct_t",
    "tmp_seat",
)
PER_L = (
    "c",
    "c_attend",
    "c_panel",
    "c_removed",
    "c_loss",
    "c_direct",
    "c_coll_only",
    "c_coll_event",
    "c_removed_t",
    "c_loss_t",
    "c_pool",
    "c_pool_t",
    "c_panel_t",
    "c_direct_t",
)
ROSTERS = ("meet", "due", "due_b", "due_all")
FIELDS = (*BASE, *(f"{f}_{L}" for L in LAYERS for f in PER_L))
NF = len(FIELDS)
RANKS = ("1", "2", "3", "all")

keys = ["project_num", "person", "kind"]
T = (
    pd.read_parquet(os.environ["TIERS"])
    .drop_duplicates(keys)
    .set_index(keys)
    .reindex(pd.MultiIndex.from_frame(pn.IX[keys]))
)
assert T["uid"].notna().all() and (T["uid"].to_numpy() == pn.cid_).all(), (
    "the tiers are not those of the units of this run"
)
FLAG = np.column_stack([T[c].to_numpy(dtype=bool) for c in ("cand", "d2", "d1")])
ASSESS = T["app_linked"].to_numpy(dtype=bool) & (T["n_cand_linked"].to_numpy() > 0)
del T
SIM = pn.IX["sim"].to_numpy(dtype=float)


def some(t: dict) -> dict:
    return {n: t[n] for n in ("best", "maxc", "cmean") if n in t}


def matrix(gm, mi, flags, joined, assess, grp, std, wide, tmp) -> np.ndarray:
    """One row per named reviewer (FIELDS). gm: the meeting group that leaves; mi: the reviewer's row at the
    meeting (-1: not listed); std, wide: (groups and measuring-half scores in panel order, panel fit before,
    meeting rows of the panel of three, meeting rows in the pool) without and with temporary reviewers."""
    n = len(gm)
    att = mi >= 0
    same = att & (grp[np.maximum(mi, 0)] == gm)
    res = []
    for ga, ma, bf, panel, inpool in (std, wide):
        memo = {int(c): bf - pe.after(ga, ma, int(c), KK, bf) for c in np.unique(gm)}
        loss = np.array([memo[int(c)] for c in gm])
        inp = att & np.isin(mi, panel)
        rem = inp & same
        oth = (ga[:KK][None, :] == gm[:, None]).sum(1) - rem
        res.append((loss, inp, rem, oth, att & np.isin(mi, inpool)))
    (loss, inp, rem, oth, pool), (loss_t, inp_t, rem_t, _, pool_t) = res
    feas, feas_t = np.isfinite(loss), np.isfinite(loss_t)
    loss, loss_t = np.where(feas, loss, 0.0), np.where(feas_t, loss_t, 0.0)
    base = [
        np.ones(n),
        feas,
        joined,
        assess,
        att,
        pool,
        inp,
        rem,
        oth,
        loss,
        loss * rem,
        loss * ~rem,
        ~rem & (oth > 0),
        feas_t,
        inp_t & feas_t,
        rem_t & feas_t,
        loss_t,
        pool_t & feas_t,
        loss_t * rem_t,
        att & tmp[np.maximum(mi, 0)],
    ]
    cols = list(base)
    for li in range(len(LAYERS)):
        c = flags[:, li]
        cols += [
            c,
            c & att,
            c & inp,
            c & rem,
            c * loss,
            c * loss * rem,
            c * loss * ~rem,
            c & ~rem & (oth > 0),
            c & rem_t & feas_t,
            c * loss_t,
            c & pool,
            c & pool_t & feas_t,
            c & inp_t & feas_t,
            c * loss_t * rem_t,
        ]
    M = np.column_stack([np.asarray(x, dtype=float) for x in cols])
    M[~feas, 1:] = 0.0
    return M


def tally(M: np.ndarray, rk: np.ndarray, reach: np.ndarray, n_reach: np.ndarray) -> None:
    top = M[:KK]
    rk[: len(top)] += top
    f = M[:, 1] > 0
    if f.any():
        rk[3] += M[f].mean(0)
    for li in range(len(LAYERS)):
        c = top[:, len(BASE) + li * len(PER_L)] > 0
        if c.any():
            reach[li] += top[c].mean(0)
            n_reach[li] += 1


def app(pnum: str) -> tuple:
    rows = pn.groups[pnum]
    m = rows[pn.kind[rows] == "meet"]
    d = rows[pn.kind[rows] == "due"]
    Sm, Sd = np.asarray(pn.S[m]), np.asarray(pn.S[d])
    el, cid, tmp, per = pn.el_[m], pn.cid_[m], pn.tmp_[m], pn.per_[m]
    fl_m, as_m, fl_d, as_d = FLAG[m], ASSESS[m], FLAG[d], ASSESS[d]
    if TODAY:
        el = el & ~pn.copi_[m]
    gmap, grp = {}, np.zeros(len(m), dtype=int)
    for i, c in enumerate(cid):
        grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    pos = {p: i for i, p in enumerate(per)}
    d_cid, d_per = pn.cid_[d], pn.per_[d]
    d_el = pn.el_[d] & ~pn.copi_[d] if TODAY else pn.el_[d]
    loc, d_loc = {}, np.zeros(len(d), dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        d_loc[i] = loc.setdefault(c or "|" + p, len(loc))
    to_meet = np.zeros(len(loc) + 1, dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        to_meet[d_loc[i]] = gmap.get(c, 0) if c else (int(grp[pos[p]]) if p in pos else 0)
    d_mi = np.array([pos.get(p, -1) for p in d_per], dtype=int)
    # units with a candidate of each layer: a flag on any row of the unit, as the candidate set of the main run
    cand, d_cand = [], []
    for li in range(len(LAYERS)):
        u = {c for c, f in zip(cid, fl_m[:, li], strict=True) if f and c} | {
            c for c, f in zip(d_cid, fl_d[:, li], strict=True) if f and c
        }
        cand.append({gmap[c] for c in u if c in gmap})
        d_cand.append({int(d_loc[i]) for i, c in enumerate(d_cid) if c in u})
    acc = {f"{v}|{L}": pe.Acc() for v in ("main", "exante_year") for L in LAYERS}
    rk = {r: np.zeros((len(RANKS), NF)) for r in ROSTERS}
    reach = {r: np.zeros((len(LAYERS), NF)) for r in ROSTERS}
    n_reach = {r: np.zeros(len(LAYERS)) for r in ROSTERS}
    cnt = {
        k: 0.0
        for k in (
            "n_valid",
            "n_due_valid",
            "n_due_short",
            "n_due_none",
            "n_due3",
            "n_due_named",
            "bf",
            "bft",
            "rmean",
            "rmean_t",
            "n_due_b",
            "n_due_all",
        )
    }
    both = [(i, pos[p]) for i, p in enumerate(d_per) if p in pos]
    cnt["both_rosters"] = float(len(both))
    cnt["same_scores"] = float(sum(np.array_equal(Sd[i], Sm[k], equal_nan=True) for i, k in both))
    d_sim = SIM[d]
    mrow = np.arange(len(m))
    for j in range(K):
        for a, b in ((IA, IB), (IB, IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            fin = np.isfinite(sel) & np.isfinite(mea)
            st = fin & ~tmp
            e = el & st
            if st.sum() < 5 or e.sum() < MIN_EL:
                continue
            ef = el & fin
            oa = np.flatnonzero(e)[np.argsort(-sel[e], kind="stable")]
            of = np.flatnonzero(ef)[np.argsort(-sel[ef], kind="stable")]
            bf, bft = float(mea[oa[:KK]].mean()), float(mea[of[:KK]].mean())
            std = (grp[oa], mea[oa], bf, oa[:KK], mrow[st])
            wide = (grp[of], mea[of], bft, of[:KK], mrow[fin])
            cnt["n_valid"] += 1
            cnt["bf"] += bf
            cnt["bft"] += bft
            cnt["rmean"] += float(mea[st].mean())
            cnt["rmean_t"] += float(mea[fin].mean())
            tally(
                matrix(grp[oa], oa, fl_m[oa], cid[oa] != "", as_m[oa], grp, std, wide, tmp),
                rk["meet"],
                reach["meet"],
                n_reach["meet"],
            )
            s, x, g, es = sel[st], mea[st], grp[st], el[st]
            ones = np.ones(int(st.sum()), bool)
            for li, L in enumerate(LAYERS):
                t = pe.choose(s, es, g, KK, cand=cand[li], scale=s.std(ddof=1))
                acc[f"main|{L}"].add_targets(
                    pe.evaluate(s, x, es, g, ones, KK, some(t), g[es], np.unique(g[es]), MIN_EL)
                )
            if not len(d):
                continue
            ds = Sd[:, a, j]
            keep = np.isfinite(ds)
            c = keep & d_el
            if keep.sum() < 5:
                cnt["n_due_short"] += 1
                continue
            if not c.any():
                cnt["n_due_none"] += 1
                continue
            cnt["n_due_valid"] += 1
            cnt["n_due3"] += c.sum() >= KK
            cnt["n_due_named"] += min(int(c.sum()), KK)
            oc = np.flatnonzero(c)[np.argsort(-ds[c], kind="stable")]
            tally(
                matrix(
                    to_meet[d_loc[oc]], d_mi[oc], fl_d[oc], d_cid[oc] != "", as_d[oc], grp, std, wide, tmp
                ),
                rk["due"],
                reach["due"],
                n_reach["due"],
            )
            for name, sc in (
                ("due_b", Sd[:, b, j]),
                ("due_all", d_sim),
            ):  # the same reviewers, named by another score
                c2 = c & np.isfinite(sc)
                if not c2.any():
                    continue
                cnt["n_" + name] += 1
                o2 = np.flatnonzero(c2)[np.argsort(-sc[c2], kind="stable")]
                tally(
                    matrix(
                        to_meet[d_loc[o2]], d_mi[o2], fl_d[o2], d_cid[o2] != "", as_d[o2], grp, std, wide, tmp
                    ),
                    rk[name],
                    reach[name],
                    n_reach[name],
                )
            rr, rg = to_meet[d_loc[c]], to_meet[np.unique(d_loc[c])]
            for li, L in enumerate(LAYERS):
                t = pn.remap(
                    pe.choose(ds, c, d_loc, KK, cand=d_cand[li], scale=ds[keep].std(ddof=1)), to_meet
                )
                acc[f"exante_year|{L}"].add_targets(
                    pe.evaluate(s, x, es, g, ones, KK, some(t), rr, rg, MIN_EL)
                )
    out = []
    head = {"project_num": pnum, "n_due_rows": len(d), **cnt}
    for r in ROSTERS:
        for i, name in enumerate(RANKS):
            out.append(
                head
                | {"roster": r, "rank": name, "layer": "", "n_reach": np.nan}
                | dict(zip(FIELDS, rk[r][i], strict=True))
            )
        for li, L in enumerate(LAYERS):
            out.append(
                head
                | {"roster": r, "rank": "reach", "layer": L, "n_reach": n_reach[r][li]}
                | dict(zip(FIELDS, reach[r][li], strict=True))
            )
    lay = []
    for v, ac in acc.items():
        r, _ = ac.rows({"project_num": pnum, "variant": v, "k": "3"})
        lay += r
    return out, lay


def chunk(pns: list) -> tuple:
    out, lay = [], []
    for p in pns:
        r, x = app(p)
        out += r
        lay += x
    return out, lay


def tie_back() -> None:
    """The reviewer with the highest fit on all papers among the scored standing reviewers with no fixed tie:
    the share of applications where that reviewer's unit holds a candidate of each layer."""
    IX = pn.IX
    ok = (pn.kind == "meet") & ~pn.tmp_ & IX["sim"].notna().to_numpy()
    X = pd.DataFrame(
        {
            "project_num": IX["project_num"].to_numpy()[ok],
            "sim": IX["sim"].to_numpy()[ok],
            "el": pn.el_[ok],
            "any": FLAG[ok, 0],
            "d2": FLAG[ok, 1],
            "d1": FLAG[ok, 2],
        }
    )
    X = X[X.groupby("project_num")["sim"].transform("size") >= 5]
    top = X[X["el"]].sort_values("sim", ascending=False, kind="stable").drop_duplicates("project_num")
    rnd = X[X["el"]].groupby("project_num")[["any", "d2", "d1"]].mean()
    print(
        f"highest fit on all papers, scored standing reviewers with no fixed tie: applications {len(top)} |"
        f" unit with a candidate {100 * top['any'].mean():.2f}% | within two steps"
        f" {100 * top['d2'].mean():.2f}% | coauthor {100 * top['d1'].mean():.2f}% | a reviewer drawn at"
        f" random {100 * rnd['any'].mean():.2f}%, {100 * rnd['d2'].mean():.2f}%,"
        f" {100 * rnd['d1'].mean():.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    pns = list(pn.groups)
    dry = os.environ.get("COI_DRY")
    if dry:
        pns = pns[: int(dry) // 2] + pns[-int(dry) // 2 :]
    parts = [pns[i : i + 100] for i in range(0, len(pns), 100)]
    rows = []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool_:
        for r, _ in pool_.imap_unordered(chunk, parts):
            rows += r
    A = pd.DataFrame(rows)
    A.to_parquet(DEST / f"pools_by_application{'_dry' if dry else ''}.parquet", index=False)
    print(
        "rows by roster and rank:",
        A.groupby(["roster", "rank"]).size().unstack(fill_value=0).to_string(),
        flush=True,
    )
    h = A.drop_duplicates("project_num")
    print(
        f"reviewers on both rosters {int(h['both_rosters'].sum())}, with the same scores on both"
        f" {int(h['same_scores'].sum())}",
        flush=True,
    )
