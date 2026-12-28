"""The cost of gaming to the panel, with half of each reviewer's papers choosing and half measuring.

The half that chooses ranks the reviewers, names the target and fills the panels; the other half scores the
people chosen (the double estimator of van Hasselt 2010, section 2.2). Under scores that carry no signal the
target is a reviewer drawn at random as far as the measuring half can tell, so the expected loss of the fixed
panels is zero at every roster size.

Functions shared by the scripts that make the half scores (build/split_scores.py, build/bbsrc_split_scores.py,
funders_split_scores.py) and those that read them (panelfit_*.py, build/cross_fit.py).
"""

from functools import cache
from math import comb

import numpy as np
import pandas as pd

GRID = np.arange(0, 0.7001, 0.005)  # shares of the roster lost, for the solution at the level of means
BINS = ((5, 8), (9, 12), (13, 16), (17, 20), (21, 25), (26, 999))


def top3_rows(x: np.ndarray) -> np.ndarray:
    return -np.partition(-x, 2, axis=1)[:, :3].mean(1)


def halves(s: np.ndarray, vv: np.ndarray, q: int) -> np.ndarray:
    """Half scores of one reviewer for one application: rows A_all, B_all, A_fix, B_fix; columns splits.

    s: similarities of the reviewer's papers; vv: splits x papers uniform numbers, a paper is in half A
    when its number is below 0.5. `fix` keeps the q papers of half A with the smallest numbers and the q
    papers of half B with the largest."""
    k, p = vv.shape
    out = np.full((4, k), np.nan, dtype=np.float32)
    if p < 6:
        return out
    in_a = vv < 0.5
    na = in_a.sum(1)
    nb = p - na
    ok = (na >= 3) & (nb >= 3)
    if ok.any():
        out[0, ok] = top3_rows(np.where(in_a, s, -np.inf)[ok])
        out[1, ok] = top3_rows(np.where(in_a, -np.inf, s)[ok])
    if p >= 2 * q:
        ss = s[np.argsort(vv, axis=1)]
        ok = (na >= q) & (nb >= q)
        if ok.any():
            out[2, ok] = top3_rows(ss[ok, :q])
            out[3, ok] = top3_rows(ss[ok, p - q :])
    return out


@cache
def weights(n: int) -> np.ndarray:
    """w[m - 3, r - 1]: weight of the r-th largest of n values in the expected mean of the three largest
    values of a subset of m drawn without replacement, m = 3..n."""
    w = np.zeros((n - 2, n))
    for m in range(3, n + 1):
        c = 3 * comb(n, m)
        for r in range(1, n + 1):
            w[m - 3, r - 1] = sum(comb(r - 1, j - 1) * comb(n - r, m - j) for j in (1, 2, 3)) / c
    return w


def size_of(curve: np.ndarray, value: float) -> float:
    """The subset size whose expected best-three mean equals value (between 3 and the roster size)."""
    n = len(curve) + 2
    if not np.isfinite(value):
        return np.nan
    if value >= curve[-1]:
        return float(n)
    if value <= curve[0]:
        return 3.0
    return float(np.interp(value, curve, np.arange(3, n + 1)))


def gmd(x: np.ndarray) -> float:
    """Mean absolute difference between two members (Gini's mean difference)."""
    n = len(x)
    xs = np.sort(x)
    return float(2 * ((2 * np.arange(1, n + 1) - n - 1) * xs).sum() / (n * (n - 1)))


def after(g: np.ndarray, m: np.ndarray, gid: int, before: float) -> float:
    """Mean of m over the first three members not in group gid (members are in panel order)."""
    if gid not in g[:3]:
        return before
    keep = np.flatnonzero(g != gid)[:3]
    return float(m[keep].mean()) if len(keep) == 3 else np.nan


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


KEYS = (
    "loss",  # fixed panels: chosen on one half, scored on the other
    "rand_loss",  # the same for a reviewer drawn at random among those the applicant could aim at
    "loss_re",  # the target chosen on one half; panels refilled and scored on the other
    "rand_loss_re",
    "sd",
    "gmd",
    "shrink",  # share of the roster whose random loss lowers the best-three mean as much (refilled panels)
    "rand_shrink",
    "pct",  # percentile of the target on the measuring half among the scored standing reviewers
    "rho",  # rank correlation of the two halves among the scored standing reviewers
    "n",
    "n_el",
    "hit",  # the aim removes at least one eligible reviewer of the pool
)


DER = (
    "loss_sd",
    "rand_loss_sd",
    "loss_gmd",
    "rand_loss_gmd",
    "loss_re_sd",
    "rand_loss_re_sd",
    "loss_re_gmd",
    "rand_loss_re_gmd",
    "shrink",
    "rand_shrink",
    "pct",
    "rho",
    "n",
    "n_el",
    "hit",
    "loss",
    "sd",
)


def derive(v: np.ndarray) -> np.ndarray:
    d = dict(zip(KEYS, v, strict=True))
    return np.array(
        [
            d["loss"] / d["sd"],
            d["rand_loss"] / d["sd"],
            100 * d["loss"] / d["gmd"],
            100 * d["rand_loss"] / d["gmd"],
            d["loss_re"] / d["sd"],
            d["rand_loss_re"] / d["sd"],
            100 * d["loss_re"] / d["gmd"],
            100 * d["rand_loss_re"] / d["gmd"],
            d["shrink"],
            d["rand_shrink"],
            d["pct"],
            d["rho"],
            d["n"],
            d["n_el"],
            d["hit"],
            d["loss"],
            d["sd"],
        ]
    )


def one(sel, mea, el, grp, stand, tgt=None, cands=None, tgt_idx=None, aimable=None):
    """One application, one split, one direction.

    sel, mea: the choosing and the measuring half score of the pool (all finite); el: eligible; grp: integer
    institution group (unique for a reviewer with no linked institution); stand: scored standing reviewer
    (the roster the SD is taken over). tgt: group of the target, or None for the best-fitting eligible
    reviewer among `aimable` (default: standing) on the choosing half; cands: groups of the reviewers the
    applicant could aim at (default: the eligible aimable reviewers)."""
    e = np.flatnonzero(el)
    if len(e) < 3 or stand.sum() < 5:
        return None
    oa = e[np.argsort(-sel[e], kind="stable")]
    ob = e[np.argsort(-mea[e], kind="stable")]
    ga, ma, gb, mb = grp[oa], mea[oa], grp[ob], mea[ob]
    aim = stand if aimable is None else aimable
    if tgt is None:
        pos = np.flatnonzero(aim[oa])
        if not len(pos):
            return None
        tgt_idx = int(oa[pos[0]])
        tgt = int(grp[tgt_idx])
    if cands is None:
        cands = grp[oa][aim[oa]]
    bf, bb = float(ma[:3].mean()), float(mb[:3].mean())
    af, ab = after(ga, ma, tgt, bf), after(gb, mb, tgt, bb)
    if not (np.isfinite(af) and np.isfinite(ab)):
        return None
    top = set(ga[:3].tolist()) | set(gb[:3].tolist())
    rf = np.full(len(cands), bf)
    rb = np.full(len(cands), bb)
    for j, c in enumerate(cands):
        if c in top:
            rf[j], rb[j] = after(ga, ma, c, bf), after(gb, mb, c, bb)
    s = mea[stand]
    curve = weights(len(mb)) @ mb
    n_e = len(mb)
    return (
        np.array(
            [
                bf - af,
                bf - np.nanmean(rf),
                bb - ab,
                bb - np.nanmean(rb),
                s.std(ddof=1),
                gmd(s),
                1 - size_of(curve, ab) / n_e,
                1 - size_of(curve, float(np.nanmean(rb))) / n_e,
                100 * (s <= mea[tgt_idx]).mean() if tgt_idx is not None else np.nan,
                spearman(sel[stand], s),
                stand.sum(),
                n_e,
                float((ga == tgt).any()),
            ]
        ),
        curve,
        ab,
        float(np.nanmean(rb)),
    )


def grid_values(curve: np.ndarray) -> np.ndarray:
    """Expected best-three mean after a random loss of each share in GRID of the roster."""
    n = len(curve) + 2
    return np.interp(np.maximum(3, (1 - GRID) * n), np.arange(3, n + 1), curve)


def solve(curve_sum: np.ndarray, target_sum: float) -> float:
    """The share in GRID at which the summed curve equals the summed target (curve falls with the share)."""
    if target_sum >= curve_sum[0]:
        return 0.0
    if target_sum <= curve_sum[-1]:
        return float(GRID[-1])
    return float(np.interp(-target_sum, -curve_sum, GRID))


def q3(s, f="{:.2f}") -> str:
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if not len(s):
        return "none"
    a, b, c = np.quantile(s, [0.25, 0.5, 0.75])
    return f"{f.format(b)} ({f.format(a)} to {f.format(c)}), mean {f.format(s.mean())}"


def bin_of(n: float) -> str:
    for lo, hi in BINS:
        if lo <= round(n) <= hi:
            return f"{lo} to {hi}"
    return "under 5"


def report(A: pd.DataFrame, C: np.ndarray, label: str) -> str:
    g = len(GRID)
    cs, ts, rs = C[:, :g].sum(0), C[:, g].sum(), C[:, g + 1].sum()
    dt, dr = solve(cs, ts), solve(cs, rs)
    pos = 100 * (A["loss_sd"] > 0).mean()
    pos1 = 100 * (A["loss_sd_first"] > 0).mean()
    return (
        f"{label}: n {len(A)} | roster size median {A['n'].median():.0f} | fixed panels, loss in roster SD"
        f" {q3(A['loss_sd'])}, positive {pos:.1f}% (one split {pos1:.1f}%) | random aim"
        f" {q3(A['rand_loss_sd'], '{:.3f}')} | as % of the mean difference between two reviewers"
        f" {q3(A['loss_gmd'], '{:.1f}')} | random aim {q3(A['rand_loss_gmd'], '{:.1f}')} | refilled panels,"
        f" loss in roster SD {q3(A['loss_re_sd'])} | random aim {q3(A['rand_loss_re_sd'], '{:.3f}')} | share"
        f" of the roster lost, per application {q3(A['shrink'], '{:.3f}')} | random aim"
        f" {q3(A['rand_shrink'], '{:.3f}')} | share of the roster lost, at the level of means {dt:.3f},"
        f" random aim {dr:.3f}, net {(dt - dr) / (1 - dr):.3f} | percentile of the target on the measuring"
        f" half, median {A['pct'].median():.1f}, mean {A['pct'].mean():.1f} | rank correlation of the halves,"
        f" median {A['rho'].median():.2f} | aim removes someone {100 * A['hit'].mean():.1f}% | single-score"
        f" loss on the same applications {q3(A['single_loss_sd'])}"
    )
