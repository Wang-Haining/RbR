"""Panel fit under the two routes of the rule, for panels of the k closest standing reviewers.

Panel fit of an application is the mean fit score of its k closest eligible standing reviewers. Every loss
is measured with split-half scores (split_eval.halves, five papers a half): what is chosen is chosen on one
half and valued on the other, and the two directions and all splits are averaged within an application.

Two constructions are carried side by side. Fixed panels: the panel before and after a removal is formed on
the choosing half and valued on the measuring half; a removal that carries no information about fit then
costs zero on average. Refilled panels: the panel is formed and valued on the measuring half; this is the
construction behind the equivalent share of the roster, the share whose removal at random lowers the
expected panel fit as much, solved at the level of means (split_eval.solve).

Routes. `recusal`: the reviewers a route recuses today are put back (before) and taken out (after).
`evaluate`: one outside institution leaves with all its reviewers. `choose` lists the institutions to try:
the whole range of single removals ordered on the choosing half (minimum, quartiles, maximum), the same
among institutions that hold a candidate to add, the institution of the best-fitting reviewer, and draws
that favor close reviewers; a uniform draw is the benchmark.

Two benchmarks say how much of a loss follows from the size of the roster alone. `maxs` and `smean` repeat
maxc and cmean with the candidate labels exchanged at random among the institutions that could hold one (the
same number of labels, the expectation over all assignments). `rank_scores` replaces the fit scores by the
expected order statistics of a normal sample of the roster's size at each reviewer's rank.
"""

from functools import cache
from math import comb

import numpy as np
import pandas as pd

from split_eval import GRID, solve

KS = (1, 3, 5, 10)
G = len(GRID)
SINGLE = ("best", "p0", "p25", "p50", "p75", "max", "c0", "c25", "c50", "c75", "maxc")
TARGETS = (*SINGLE, "cmean", "rank5", "soft")
BENCH = ("max", "maxc", "cmean", "maxs", "smean")  # the targets of the benchmarks; z_ marks rank-only scores
# per evaluation and target
TF = (
    "fix_sd",  # fixed panels, loss in roster SD
    "fix_pct",  # fixed panels, loss as a percent of panel fit before
    "re_sd",  # refilled panels
    "shrink",  # share of the roster whose random loss lowers the refilled panel fit as much
    "rr_fix_sd",  # random aim, one reviewer drawn at random (its institution leaves)
    "rr_fix_pct",
    "rr_re_sd",
    "rr_shrink",
    "rg_fix_sd",  # random aim, one institution drawn at random
    "rg_fix_pct",
    "rg_re_sd",
    "rg_shrink",
    "hit",  # the institution has an eligible reviewer on the roster
    "is_best",  # the institution is the one of the best-fitting reviewer on the choosing half
    "n",
    "n_el",
    "sd",
    "panel",  # panel fit before, fixed panels
    "roster_mean",
    "roster_min",
    "fix_pc",  # fixed panels, loss in percentile points of the roster
    "panel_pc",  # panel fit before as a percentile of the roster, fixed panels
    "rg_fix_pc",  # random aim, one institution drawn at random
    "fix",  # fixed panels, loss in fit score
    "rr_fix",
    "rg_fix",
)
# per evaluation, recusal routes
RF = (
    "fix_sd",
    "fix_pct",
    "re_sd",
    "shrink",
    "r_fix_sd",  # as many reviewers removed at random
    "r_fix_pct",
    "r_re_sd",
    "r_shrink",
    "hit",  # a recused reviewer sits on the panel before
    "n_removed",
    "n_before",
    "sd",
    "panel",
    "fix_pc",
    "panel_pc",
    "r_fix_pc",
    "fix",  # fixed panels, loss in fit score
    "r_fix",
)


@cache
def weights(n: int, k: int) -> np.ndarray:
    """w[m - k, r - 1]: weight of the r-th of n ordered values in the expected mean of the first k values
    of a subset of m drawn without replacement, m = k..n."""
    w = np.zeros((n - k + 1, n))
    for m in range(k, n + 1):
        c = k * comb(n, m)
        for r in range(1, n + 1):
            w[m - k, r - 1] = sum(comb(r - 1, j - 1) * comb(n - r, m - j) for j in range(1, k + 1)) / c
    return w


def size_of(curve: np.ndarray, value: float, k: int) -> float:
    """The subset size whose expected best-k mean equals value (between k and the roster size)."""
    n = len(curve) + k - 1
    if not np.isfinite(value):
        return np.nan
    if value >= curve[-1]:
        return float(n)
    if value <= curve[0]:
        return float(k)
    return float(np.interp(value, curve, np.arange(k, n + 1)))


def grid_values(curve: np.ndarray, k: int) -> np.ndarray:
    """Expected best-k mean after a random loss of each share in GRID of the roster."""
    n = len(curve) + k - 1
    return np.interp(np.maximum(k, (1 - GRID) * n), np.arange(k, n + 1), curve)


@cache
def normal_scores(n: int) -> np.ndarray:
    """Expected order statistics of n standard normal draws, largest first."""
    x = np.linspace(-10, 10, 40001)
    pdf = np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
    cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * (x[1] - x[0]))])
    cdf = np.clip(cdf / cdf[-1], 0, 1)
    out = np.zeros(n)
    for r in range(1, n + 1):
        f = x * n * comb(n - 1, r - 1) * pdf * cdf ** (n - r) * (1 - cdf) ** (r - 1)
        out[r - 1] = ((f[1:] + f[:-1]) / 2).sum() * (x[1] - x[0])
    return out


def rank_scores(sel: np.ndarray, mea: np.ndarray) -> np.ndarray:
    """Scores that keep only the order of sel: the expected normal order statistic at each reviewer's rank,
    on the scale of mea (its mean and SD)."""
    z = np.empty(len(sel))
    z[np.argsort(-sel, kind="stable")] = normal_scores(len(sel))
    return mea.mean() + mea.std(ddof=1) * z


def rank_only(sel, mea, el, grp, stand, k: int, cand: set, pool: set, min_el: int, aim=None) -> dict:
    """The benchmark targets of one evaluation on rank-only scores (rank_scores), named z_max, z_maxc, ..."""
    z = rank_scores(sel, mea)
    t = choose(z, el, grp, k, aim=aim, cand=cand, pool=pool)
    t = {n: t[n] for n in BENCH if n in t}
    ga = grp[el] if aim is None else grp[el & aim]
    res = evaluate(z, z, el, grp, stand, k, t, ga, np.unique(ga), min_el)
    return {"z_" + n: v for n, v in res.items()}


def percentile(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Percentile of each value of x among the values of ref (ties count half)."""
    r = np.sort(ref)
    return 50 * (np.searchsorted(r, x, "left") + np.searchsorted(r, x, "right")) / len(r)


def after(g: np.ndarray, m: np.ndarray, gid: int, k: int, before: float) -> float:
    """Mean of m over the first k members not in group gid (members are in panel order)."""
    if gid not in g[:k]:
        return before
    keep = np.flatnonzero(g != gid)[:k]
    return float(m[keep].mean()) if len(keep) == k else np.nan


def costliest(g: np.ndarray, v: np.ndarray, k: int, allowed: set) -> int | None:
    """The allowed group whose removal lowers the mean of the first k values most (None: no removal that
    leaves k members lowers it)."""
    base, best, cost = float(v[:k].mean()), None, 0.0
    for c in dict.fromkeys(g[:k].tolist()):
        if c not in allowed:
            continue
        a = after(g, v, c, k, base)
        if np.isfinite(a) and base - a > cost:
            best, cost = c, base - a
    return best


LADDER = ((0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"), (1.0, "100"))


def choose(
    vals,
    ok,
    grp,
    k: int,
    aim=None,
    cand: set | None = None,
    scale: float | None = None,
    pool: set | None = None,
) -> dict:
    """Targets chosen on one set of scores.

    vals: scores; ok: reviewers the panel is drawn from; grp: institution group; aim: reviewers the
    applicant can aim at (default: all in ok); cand: groups that hold a candidate to add; scale: the roster
    SD of vals. Returns name -> group, or name -> (groups, weights) for a draw:
    best: the institution of the best-fitting reviewer; p0, p25, p50, p75, max: the institutions at the
    minimum, the quartiles and the maximum of the removals that leave k reviewers, ordered by what the
    removal costs the panel on these scores and, among equal costs, by the institution's best-fitting
    reviewer; c0 to c75, maxc and cmean: the same and a uniform draw among institutions in cand; rank5: the
    institution of one of the five best-fitting reviewers drawn with weights 5, 4, 3, 2, 1; soft: of a
    reviewer drawn with weight exp(score / scale). pool: the groups that could hold a candidate; with it,
    maxs is the costliest and smean a uniform draw among as many institutions as hold a candidate, drawn at
    random from the pool (the removal that is the costliest of m of the F pooled removals is the i-th
    cheapest with probability C(i - 1, m - 1) / C(F, m))."""
    e = np.flatnonzero(ok)
    o = e[np.argsort(-vals[e], kind="stable")]
    g, v = grp[o], vals[o]
    a = np.ones(len(o), bool) if aim is None else aim[o]
    if not a.any():
        return {}
    ga, va = g[a], v[a]
    out = {"best": int(ga[0])}
    base, first = float(v[:k].mean()), {}
    for c, x in zip(ga.tolist(), va.tolist(), strict=True):
        first.setdefault(c, x)
    feas = [(base - after(g, v, c, k, base), x, c) for c, x in first.items()]
    feas = sorted(f for f in feas if np.isfinite(f[0]))

    def ladder(items: list, names: tuple) -> None:
        for (q, _), name in zip(LADDER, names, strict=True):
            out[name] = int(items[int(np.floor(q * (len(items) - 1) + 0.5))][2])

    if feas:
        ladder(feas, ("p0", "p25", "p50", "p75", "max"))
    fc = [f for f in feas if f[2] in cand] if cand else []
    if fc:
        ladder(fc, ("c0", "c25", "c50", "c75", "maxc"))
        out["cmean"] = (np.array([f[2] for f in fc]), None)
        if pool is not None:
            fp = [f for f in feas if f[2] in pool]
            assert all(f[2] in pool for f in fc)
            ids = np.array([f[2] for f in fp])
            out["maxs"] = (ids, np.array([comb(i, len(fc) - 1) for i in range(len(fp))], dtype=float))
            out["smean"] = (ids, None)
    w5 = np.arange(min(5, len(ga)), 0, -1, dtype=float)
    out["rank5"] = (ga[: len(w5)], w5)
    if scale:
        out["soft"] = (ga, np.exp((va - va.max()) / scale))
    return out


def evaluate(sel, mea, el, grp, stand, k: int, targets: dict, rand_r, rand_g, min_el: int) -> dict:
    """One application, one split, one direction: the loss in panel fit when each target institution leaves.

    sel, mea: the choosing and the measuring half score of the pool (all finite); el: eligible; grp:
    institution group; stand: the roster the SD is taken over; targets: name -> group; rand_r, rand_g: the
    groups a random aim draws from, one entry per reviewer and one per institution; a target given as
    (groups, weights) is a draw and its loss the expected loss. Returns name ->
    (values in the order of TF, [grid curve, after, after random reviewer, after random institution] in
    roster SD); a target whose removal leaves fewer than k reviewers is left out."""
    e = np.flatnonzero(el)
    if len(e) < min_el or stand.sum() < 5:
        return {}
    oa = e[np.argsort(-sel[e], kind="stable")]
    ob = e[np.argsort(-mea[e], kind="stable")]
    ga, ma, gb, mb = grp[oa], mea[oa], grp[ob], mea[ob]
    bf, bb = float(ma[:k].mean()), float(mb[:k].mean())
    s = mea[stand]
    sd, n_e = s.std(ddof=1), len(e)
    pa = percentile(ma, s)
    pf = float(pa[:k].mean())
    curve = weights(n_e, k) @ mb
    cg = grid_values(curve, k) / sd
    memo = {}

    def aft(c: int) -> tuple:
        if c not in memo:
            memo[c] = (after(ga, ma, c, k, bf), after(gb, mb, c, k, bb), after(ga, pa, c, k, pf))
        return memo[c]

    def rand(groups) -> tuple:
        r = np.array([aft(int(c)) for c in groups], dtype=float).reshape(-1, 3)
        return float(np.nanmean(r[:, 0])), float(np.nanmean(r[:, 1])), float(np.nanmean(r[:, 2]))

    (rrf, rrb, _), (rgf, rgb, rgp) = rand(rand_r), rand(rand_g)
    best = targets.get("best")
    out = {}
    for name, t in targets.items():
        if isinstance(t, tuple):
            r = np.array([aft(int(c)) for c in t[0]], dtype=float).reshape(-1, 3)
            fin = np.isfinite(r).all(1)
            if not fin.any():
                continue
            w = (np.ones(len(r)) if t[1] is None else t[1])[fin]
            w = w / w.sum()
            af, ab, ap = float(w @ r[fin, 0]), float(w @ r[fin, 1]), float(w @ r[fin, 2])
            hit = float(w @ np.isin(t[0][fin], ga))
            same = float(w @ (t[0][fin] == best))
        else:
            af, ab, ap = aft(t)
            if not (np.isfinite(af) and np.isfinite(ab)):
                continue
            hit, same = float((ga == t).any()), float(t == best)
        out[name] = (
            np.array(
                [
                    (bf - af) / sd,
                    100 * (bf - af) / bf,
                    (bb - ab) / sd,
                    1 - size_of(curve, ab, k) / n_e,
                    (bf - rrf) / sd,
                    100 * (bf - rrf) / bf,
                    (bb - rrb) / sd,
                    1 - size_of(curve, rrb, k) / n_e,
                    (bf - rgf) / sd,
                    100 * (bf - rgf) / bf,
                    (bb - rgb) / sd,
                    1 - size_of(curve, rgb, k) / n_e,
                    hit,
                    same,
                    stand.sum(),
                    n_e,
                    sd,
                    bf,
                    s.mean(),
                    s.min(),
                    pf - ap,
                    pf,
                    pf - rgp,
                    bf - af,
                    bf - rrf,
                    bf - rgf,
                ]
            ),
            np.concatenate([cg, [ab / sd, rrb / sd, rgb / sd]]),
        )
    return out


def recusal(sel, mea, today, rec, stand, k: int):
    """One application, one split, one direction: the loss in panel fit from the reviewers a route recuses.

    today: reviewers eligible under the whole rule; rec: reviewers recused through the route (disjoint from
    today). Before, the panel is drawn from both; after, from `today`. Returns None when fewer than k + 1
    reviewers are eligible today or the roster is too small, False when the route recuses nobody, else
    (values in the order of RF, [grid curve, after, after as many removed at random] in roster SD)."""
    n_t = int(today.sum())
    if n_t < k + 1 or stand.sum() < 5:
        return None
    if not rec.any():
        return False
    b = np.flatnonzero(today | rec)
    oa = b[np.argsort(-sel[b], kind="stable")]
    ob = b[np.argsort(-mea[b], kind="stable")]
    ma, mb, ta, tb = mea[oa], mea[ob], today[oa], today[ob]
    bf, bb = float(ma[:k].mean()), float(mb[:k].mean())
    af, ab = float(ma[ta][:k].mean()), float(mb[tb][:k].mean())
    sd, n_b = mea[stand].std(ddof=1), len(b)
    w = weights(n_b, k)
    curve = w @ mb
    raf, rab = float(w[n_t - k] @ ma), float(curve[n_t - k])
    pa = percentile(ma, mea[stand])
    pf = float(pa[:k].mean())
    return (
        np.array(
            [
                (bf - af) / sd,
                100 * (bf - af) / bf,
                (bb - ab) / sd,
                1 - size_of(curve, ab, k) / n_b,
                (bf - raf) / sd,
                100 * (bf - raf) / bf,
                (bb - rab) / sd,
                1 - n_t / n_b,
                float((~ta[:k]).any()),
                n_b - n_t,
                n_b,
                sd,
                bf,
                pf - float(pa[ta][:k].mean()),
                pf,
                pf - float(w[n_t - k] @ pa),
                bf - af,
                bf - raf,
            ]
        ),
        np.concatenate([grid_values(curve, k) / sd, [ab / sd, rab / sd]]),
    )


class Acc:
    """Averages the evaluations of one application (splits and directions) for one variant and k."""

    def __init__(self) -> None:
        self.t = {}
        self.r = {r: ([], []) for r in "AB"}
        self.base = {r: 0 for r in "AB"}

    def add_targets(self, res: dict) -> None:
        for t, (v, c) in res.items():
            x = self.t.setdefault(t, ([], []))
            x[0].append(v)
            x[1].append(c)

    def add_recusal(self, route: str, res) -> None:
        if res is None:
            return
        self.base[route] += 1
        if res is not False:
            self.r[route][0].append(res[0])
            self.r[route][1].append(res[1])

    def rows(self, key: dict) -> tuple:
        """Rows of the per-application table and the application's mean curve by route."""
        out, curves = [], {}
        for t, (v, c) in self.t.items():
            V = np.array(v)
            out.append(key | {"route": t, "n_eval": len(V), "first": V[0, 0]})
            out[-1] |= dict(zip(TF, np.nanmean(V, axis=0), strict=True))
            curves[t] = np.mean(c, axis=0)
        for r, (v, c) in self.r.items():
            if not self.base[r]:
                continue
            row = {"route": r, "n_eval": len(v), "n_base": self.base[r]}
            if v:
                row |= dict(zip(RF, np.mean(v, axis=0), strict=True))
                curves[r] = np.mean(c, axis=0)
            out.append(key | row)
        return out, curves


def add_curves(total: dict, key: tuple, curves: dict) -> None:
    for r, c in curves.items():
        k = (*key, r)
        total[k] = total[k] + c if k in total else c.copy()


def _stats(x: pd.Series, name: str) -> dict:
    x = x.dropna().to_numpy(float)
    q = np.quantile(x, [0.25, 0.5, 0.75]) if len(x) else [np.nan] * 3
    return {f"{name}_median": q[1], f"{name}_p25": q[0], f"{name}_p75": q[2], f"{name}_mean": x.mean()}


def _shares(c: np.ndarray) -> list:
    return [solve(c[:G], x) for x in c[G:]]


def summarise(A: pd.DataFrame, CS: dict, funder: str) -> pd.DataFrame:
    """One row per variant, k and route from the per-application table and the summed curves."""
    rows = []
    for (variant, k), X in A.groupby(["variant", "k"], sort=False):
        base = {"funder": funder, "variant": variant, "k": k}
        for t in TARGETS:
            Y = X[X["route"] == t]
            if not len(Y):
                continue
            dt, dr, dg = _shares(CS[(variant, k, t)])
            common = {
                "n": len(Y),
                "roster_median": Y["n"].median(),
                "eligible_median": Y["n_el"].median(),
                "panel_fit_median": Y["panel"].median(),
                "roster_mean_fit_median": Y["roster_mean"].median(),
                "roster_min_fit_median": Y["roster_min"].median(),
                "roster_sd_median": Y["sd"].median(),
            }
            rows.append(
                base
                | {"route": t}
                | common
                | _stats(Y["fix_sd"], "sd")
                | _stats(Y["fix_pct"], "pct")
                | _stats(Y["re_sd"], "refilled_sd")
                | _stats(Y["shrink"], "share_app")
                | {
                    "positive": 100 * (Y["fix_sd"] > 0).mean(),
                    "positive_one_split": 100 * (Y["first"] > 0).mean(),
                    "share_means": dt,
                    "share_net_of_random_institution": (dt - dg) / (1 - dg),
                    "share_net_of_random_reviewer": (dt - dr) / (1 - dr),
                    "removes_someone": 100 * Y["hit"].mean(),
                    "is_best_fitting_institution": 100 * Y["is_best"].mean(),
                }
            )
            if t == "max":
                for lab, p, share in (("random_institution", "rg", dg), ("random_reviewer", "rr", dr)):
                    rows.append(
                        base
                        | {"route": lab}
                        | common
                        | _stats(Y[p + "_fix_sd"], "sd")
                        | _stats(Y[p + "_fix_pct"], "pct")
                        | _stats(Y[p + "_re_sd"], "refilled_sd")
                        | _stats(Y[p + "_shrink"], "share_app")
                        | {"positive": 100 * (Y[p + "_fix_sd"] > 0).mean(), "share_means": share}
                    )
        for r in "AB":
            Y = X[X["route"] == r]
            Z = Y[Y["n_eval"] > 0]
            if not len(Z):
                continue
            dt, dr = _shares(CS[(variant, k, r)])
            frac = (Z["n_eval"] / Z["n_base"]).to_numpy()
            rows.append(
                base
                | {"route": r, "n": len(Z), "n_all": len(Y), "affected": 100 * len(Z) / len(Y)}
                | {"panel_fit_median": Z["panel"].median(), "roster_sd_median": Z["sd"].median()}
                | _stats(Z["fix_sd"], "sd")
                | _stats(Z["fix_pct"], "pct")
                | _stats(Z["re_sd"], "refilled_sd")
                | _stats(Z["shrink"], "share_app")
                | {
                    "positive": 100 * (Z["fix_sd"] > 0).mean(),
                    "on_panel": 100 * (Z["hit"] > 0).mean(),
                    "share_means": dt,
                    "share_random_same_number": dr,
                    "share_net_of_random_same_number": (dt - dr) / (1 - dr),
                    "removed_median": Z["n_removed"].median(),
                    "random_sd_mean": Z["r_fix_sd"].mean(),
                    "random_pct_mean": Z["r_fix_pct"].mean(),
                    "all_sd_mean": (Z["fix_sd"] * frac).sum() / len(Y),
                    "all_pct_mean": (Z["fix_pct"] * frac).sum() / len(Y),
                    "all_random_sd_mean": (Z["r_fix_sd"] * frac).sum() / len(Y),
                }
            )
    return pd.DataFrame(rows)


LABEL = {
    "A": "A collaboration route, as the rule works",
    "B": "B institution route, as the rule works",
    "max": "C one outside institution leaves: the costliest",
    "p75": "C third quartile of the removals",
    "p50": "C median removal",
    "p25": "C first quartile of the removals",
    "p0": "C least costly removal",
    "maxc": "C institutions that hold a candidate: the costliest",
    "c75": "C candidate institutions, third quartile",
    "c50": "C candidate institutions, median removal",
    "c25": "C candidate institutions, first quartile",
    "c0": "C candidate institutions, least costly",
    "cmean": "C candidate institutions, one at random",
    "best": "C reference: institution of the best-fitting reviewer",
    "rank5": "C institution of one of the five closest reviewers, weights 5 to 1",
    "soft": "C institution of a reviewer drawn with weight exp(fit in roster SD)",
    "random_institution": "D one outside institution at random",
    "random_reviewer": "D reference: institution of a reviewer drawn at random",
}


def lines(T: pd.DataFrame) -> list:
    out = []
    for _, r in T.iterrows():
        head = f"{r['funder']} {r['variant']} k={r['k']} | {LABEL[r['route']]} | n {int(r['n'])}"
        if r["route"] in "AB":
            head += f" of {int(r['n_all'])} applications ({r['affected']:.1f}% affected)"
        s = (
            f"{head} | % of panel fit {r['pct_median']:.2f} ({r['pct_p25']:.2f} to {r['pct_p75']:.2f}), mean "
            f"{r['pct_mean']:.2f} | roster SD {r['sd_median']:.3f} ({r['sd_p25']:.3f} to {r['sd_p75']:.3f}), "
            f"mean {r['sd_mean']:.3f} | positive {r['positive']:.1f}% | share of roster, at the level of "
            f"means {r['share_means']:.3f}"
        )
        if r["route"] in "AB":
            s += (
                f", as many at random {r['share_random_same_number']:.3f}, net "
                f"{r['share_net_of_random_same_number']:.3f} | as many at random, mean: "
                f"{r['random_sd_mean']:.3f} SD, {r['random_pct_mean']:.2f}% | over all applications, mean: "
                f"{r['all_sd_mean']:.4f} SD, "
                f"{r['all_pct_mean']:.3f}% (random {r['all_random_sd_mean']:.4f} SD) | recused reviewer on "
                f"the panel {r['on_panel']:.1f}%"
            )
        elif r["route"] in TARGETS:
            s += (
                f", net of a random institution {r['share_net_of_random_institution']:.3f}, net of a random "
                f"reviewer {r['share_net_of_random_reviewer']:.3f} | per application "
                f"{r['share_app_median']:.3f} ({r['share_app_p25']:.3f} to {r['share_app_p75']:.3f}) | is "
                f"the best-fitting reviewer's institution {r['is_best_fitting_institution']:.1f}% | panel "
                f"fit "
                f"{r['panel_fit_median']:.3f}, roster mean {r['roster_mean_fit_median']:.3f}, roster minimum "
                f"{r['roster_min_fit_median']:.3f}, roster SD {r['roster_sd_median']:.3f}"
            )
        out.append(s)
    return out
