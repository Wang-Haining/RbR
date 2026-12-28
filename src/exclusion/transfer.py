"""Chance of funding with and without one assigned reviewer, at the full weight of that reviewer's deviation
and at a benchmark weight from scores before and after discussion (NIH public file).

    REVIEW_PUBLIC=... uv run python -I src/exclusion/transfer.py

The transfer is the weight of one reviewer's deviation relative to quality. It is 1 when discussion leaves the
mean of the three scores unchanged. The benchmark is a conditional lower bound of it, from two slopes
estimated on discussed applications with complete finals: the within-application slope a of a reviewer's final
on their preliminary score, and the slope beta of the mean assigned final on the mean preliminary score.
IMPACT_FINAL in the public NIH file is each assigned reviewer's own score after discussion; the vote of the
whole panel is not in the file.

Suppose that discussion gives quality the weight kappa and moves each co-reviewer's final score by h per point
of error in a reviewer's preliminary score. With three reviewers, and with rel the reliability of the mean of
three preliminary scores,

    beta = kappa rel + (a + 3 h) (1 - rel),    transfer = (a + 3 h) / kappa.

The slopes do not identify h. If h >= 0 and the deviation is treated like any other error, the transfer is
smallest at h = 0, where it is a / kappa with kappa = (beta - a (1 - rel)) / rel. That value is the benchmark;
it is not an estimate of the transfer. The transfer scales the fit shift and the known personal shift, and
score reliability stays as calibrated, so the chances at the benchmark are a sensitivity scenario.

Writes transfer.json, fig4_curves.csv (the gain by quality, critic 1 s.d. worse), fig4_means.csv (mean gains),
directed_numbers_transfer.csv, nih_scale.json (one s.d. of a single preliminary score in points on NIH's 1-9
scale, and how far two reviewers of one application differ, and the expected score an impartial reviewer gives
the borderline application at each funding rate, next to the mean score the best 10, 20 and 30% of
applications reach), and, for a known critic CRITIC points worse on that scale: chance_table.csv (the chance
of funding with and without the critic at fixed quality percentiles and where the gain peaks) and
fig4_chance.csv (the same by quality); fig4_severity.csv gives the chances of a borderline application by how
many points worse the critic scores it. A borderline application is one that an impartial panel funds half the
time; since the noise does not depend on quality, its chances do not depend on the funding rate. All go to
results/exclusion, with transfer_summary.txt. With EXCLUSION_VARIANT set, the run and its output folder are
those of variant.py.
"""

import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from directed import GAL, LOGVAR, NOR, POSITIONS, RHO, after, before  # noqa: E402
from model import Params, cutoff, p_funded  # noqa: E402
from reviews import KEY, nih_reviews, scored  # noqa: E402
from variant import OUT, VARIANT  # noqa: E402

from paths import REVIEW_PUBLIC  # noqa: E402

THREE = VARIANT == "three_reviewers"  # discussed applications with exactly three assigned reviewers only

inv, ncdf = NormalDist().inv_cdf, NormalDist().cdf
RATES = (0.10, 0.20, 0.30)  # about NIH R01 (11%), UKRI (22%) and SNSF project funding (30%)

# --- the two slopes and the benchmark, from the NIH public file
d = nih_reviews(REVIEW_PUBLIC).rename(columns={"IMPACT_INIT": "p", "APPLICATION_ID": "app"})
d["f"] = pd.to_numeric(d["IMPACT_FINAL"], errors="coerce")
n_all = d["app"].nunique()
size = d.groupby("app")["p"].transform("size")
d = d[(d.groupby("app")["f"].transform("count") == size) & ((size == 3) if THREE else (size >= 2))].copy()
g = d.groupby("app")
d["pd"], d["fd"] = d["p"] - g["p"].transform("mean"), d["f"] - g["f"].transform("mean")
apps = g.agg(m=("p", "mean"), F=("f", "mean"), spd=("pd", lambda s: (s**2).sum()), spf=("pd", "size"))
apps["sxy"] = (d["pd"] * d["fd"]).groupby(d["app"]).sum()
REL = 3 * RHO / (1 + 2 * RHO)


def estimate(a):
    within = a["sxy"].sum() / a["spd"].sum()
    beta = np.cov(a["m"], a["F"])[0, 1] / a["m"].var()
    r2 = np.corrcoef(a["m"], a["F"])[0, 1] ** 2
    kappa = (beta - within * (1 - REL)) / REL
    return within, beta, r2, within / kappa


est = estimate(apps)
rng = np.random.default_rng(42 if THREE else 0)
boot = np.array([estimate(apps.iloc[rng.integers(len(apps), size=len(apps))]) for _ in range(2000)])
ci = np.percentile(boot, [2.5, 97.5], axis=0)
names = (
    "within_application_slope",
    "slope_mean_final_on_mean_preliminary",
    "r2_mean_final_on_mean_preliminary",
    "transfer_if_co_reviewers_do_not_move",
)
T = {
    "applications_in_file": int(n_all),
    "discussed_applications_with_complete_finals": len(apps),
    "reliability_of_mean_of_three_preliminary_scores": REL,
    **{k: [float(est[i]), float(ci[0, i]), float(ci[1, i])] for i, k in enumerate(names)},
    "note": "IMPACT_FINAL is each assigned reviewer's own final score; "
    "the whole panel's vote is not in the file, "
    "so dilution by other voting members is not estimated. "
    "transfer_if_co_reviewers_do_not_move is a conditional lower bound of the weight of one reviewer's "
    "deviation, with the sampling interval of that bound; it is not an estimate of the weight.",
}
(OUT / "transfer.json").write_text(json.dumps(T, indent=1) + "\n")
LOW = round(est[3], 2)
TRANSFERS = (1.0, LOW)

# --- gains
GQ, GW = np.polynomial.hermite_e.hermegauss(61)
GW = GW / GW.sum()
CASES = (
    ("blind, US funder shift", GAL[0], 0.0),
    ("blind, Norwegian funder shift", NOR[0], 0.0),
    ("known 1 s.d. lower, no shift", 0.0, 1.0),
)


def setup(rate, bias, t, w=None):
    """Parameters and cutoff; `w` reweights fit profiles (None, or by inverse modeled funding chance)."""
    p = Params(t * bias / np.sqrt(RHO), -LOGVAR / 2, RHO, rate)
    if w is None:
        return p, cutoff(before, p), np.full(len(before), 1 / len(before))
    w = np.ones(len(before))
    for _ in range(4):
        lo, hi = -10.0, 10.0
        for _ in range(50):
            c = (lo + hi) / 2
            r = sum(
                wq * np.average(p_funded(q, before, c, p), weights=w) for q, wq in zip(GQ, GW, strict=True)
            )
            lo, hi = (c, hi) if r > rate else (lo, c)
        w = 1 / sum(wq * p_funded(q, before, c, p) for q, wq in zip(GQ, GW, strict=True))
    return p, c, w / w.sum()


def gains(q, p, c, delta, t, w):
    known = -t * delta / np.sqrt(RHO) / 3
    return float(100 * ((p_funded(q, after, c, p) - p_funded(q, before, c, p, known)) * w).sum())


pct = np.round(np.concatenate([np.arange(1, 99.5, 0.5), [99.5, 99.9]]), 1)
curves, means, drows, lines = [], [], [], []
lines.append(
    f"NIH public file: {T['discussed_applications_with_complete_finals']:,} discussed applications "
    f"with complete finals "
    f"of {n_all:,}; within-application slope {est[0]:.2f} ({ci[0, 0]:.2f} to {ci[1, 0]:.2f}); "
    f"mean final on mean preliminary "
    f"slope {est[1]:.2f} ({ci[0, 1]:.2f} to {ci[1, 1]:.2f}), R2 {est[2]:.2f}; "
    f"conditional lower bound of the transfer {est[3]:.2f}, used as a sensitivity benchmark; "
    f"transfer if discussion leaves the mean unchanged 1"
)
for t in TRANSFERS:
    for rate in RATES:
        for name, bias, delta in CASES:
            p, c, w = setup(rate, bias, t)
            curves += [(t, rate, name, x, gains(inv(x / 100), p, c, delta, t, w)) for x in pct]
            line = gains(inv(1 - rate), p, c, delta, t, w)
            for pool, ww in (
                ("fit profiles of funded applications", None),
                ("reweighted by inverse modelled chance of funding", 1),
            ):
                p2, c2, w2 = setup(rate, bias, t, ww)
                m = sum(wq * gains(q, p2, c2, delta, t, w2) for q, wq in zip(GQ, GW, strict=True))
                means.append((t, rate, name, pool, m))
                if ww is None:
                    lines.append(
                        f"transfer {t:g} | {rate:.0%} funded | {name}: at the line {line:+.1f} pp, "
                        f"all applicants {m:+.2f} pp"
                    )

        # directed numbers, same layout as directed_numbers.csv
        def one(bias, delta, q=None, rate=rate, t=t):
            p, c, w = setup(rate, bias, t)
            return gains(inv(1 - rate) if q is None else q, p, c, delta, t, w)

        drows += [("a", "curve", rate, "line", x, 0.0, one(x, 0.0), t) for x in np.linspace(-0.3, 0.3, 25)]
        for nm, e in (("Gallo", GAL), ("Norway", NOR)):
            drows += [
                ("a", f"{nm} {k}", rate, "line", v, 0.0, one(v, 0.0), t)
                for k, v in zip(("estimate", "low", "high"), e, strict=True)
            ]
        for nm, s in (("no shift", 0.0), ("Norway shift", NOR[0]), ("Gallo shift", GAL[0])):
            drows += [("b", nm, rate, "line", s, x, one(s, x), t) for x in np.linspace(-1.0, 2.0, 31)]
        for pos in POSITIONS:
            drows += [
                ("b", "no shift", rate, f"percentile {pos}", 0.0, x, one(0.0, x, inv(pos / 100)), t)
                for x in (0.0, 0.5, 1.0, 1.5)
            ]
        for x in (0.5, 1.0, 1.5):
            v = [one(s, x) for s in (0.0, NOR[0], GAL[0])]
            lines.append(
                f"transfer {t:g} | {rate:.0%} funded | directed at the line, delta {x:.1f}: {v[0]:+.1f} pp "
                f"({min(v):+.1f} to {max(v):+.1f})"
            )

# one s.d. of a single preliminary score in points on NIH's 1-9 scale, and how far two reviewers of one
# application differ, on the reviews that give the reliability (calibrate.py: one row per application and
# reviewer, applications with two or more). A pair is two different reviewers of the same application.
r = scored(nih_reviews(REVIEW_PUBLIC))
assert not r.duplicated(KEY).any()
gaps = np.concatenate(
    [
        np.abs(np.subtract.outer(v, v))[np.triu_indices(len(v), 1)]
        for v in r.groupby("APPLICATION_ID")["IMPACT_INIT"].apply(np.asarray)
    ]
)
SCALE = {
    "reviews": len(r),
    "applications": int(r["APPLICATION_ID"].nunique()),
    "sd_single_score_points": float(r["IMPACT_INIT"].std()),
    "reviewer_pairs": len(gaps),
    "pairs_2_points_or_more_apart": int((gaps >= 2).sum()),
    "mean_abs_difference_points": float(gaps.mean()),
    "share_pairs_2_points_or_more_apart": float((gaps >= 2).mean()),
    "note": "preliminary overall impact scores, 1 (best) to 9; a reviewer one s.d. worse "
    "scores the application sd_single_score_points higher on this scale",
}
(OUT / "nih_scale.json").write_text(json.dumps(SCALE, indent=1) + "\n")
SD_POINTS = SCALE["sd_single_score_points"]
CRITIC = 2.0  # the known critic: two points worse on NIH's 1-9 scale than an impartial reviewer
SERIES = (("no shift", 0.0), ("US funder shift", GAL[0]), ("Norwegian funder shift", NOR[0]))


def chances(q, p, c, w, known):
    """Chance of funding (%) with the reviewer at a known shift, with the same reviewer impartial, and after
    exclusion."""
    return [
        float(100 * (p_funded(q, fit, c, p, k) * w).sum())
        for fit, k in ((before, known), (before, 0.0), (after, 0.0))
    ]


def borderline(p, c, w):
    """Quality of the application that the impartial panel funds half the time."""
    lo, hi = -3.0, 6.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if (p_funded(m, before, c, p) * w).sum() > 0.5 else (m, hi)
    return m


# chance of funding by quality, with the known critic (CRITIC points worse) and after exclusion
# the borderline application's chance by how many points worse the reviewer scores it
ecurve, sev, qs = [], [], {}
for t in TRANSFERS:
    for rate in RATES:
        for name, bias in SERIES:
            p, c, w = setup(rate, bias, t)
            if name == "no shift":
                k = -t * CRITIC / SD_POINTS / np.sqrt(RHO) / 3
                ecurve += [(t, rate, name, x, *chances(inv(x / 100), p, c, w, k)) for x in pct]
            q = qs[t, rate, name] = borderline(p, c, w)
            for pts in np.round(np.arange(-1.0, 3.01, 0.1), 1):
                v = chances(q, p, c, w, -t * pts / SD_POINTS / np.sqrt(RHO) / 3)
                sev.append((t, rate, name, round(100 * ncdf(q), 2), pts, pts / SD_POINTS, *v))

# the borderline application on NIH's scale: an impartial reviewer's expected score, the mean single score
# less its quality times the s.d. of quality in points; beside it, the mean preliminary score that the best
# 10, 20 and 30% of applications in the file reach or beat (lower is better)
MEAN_POINTS, QSD_POINTS = float(r["IMPACT_INIT"].mean()), float(np.sqrt(RHO) * SD_POINTS)
app_mean = r.groupby("APPLICATION_ID")["IMPACT_INIT"].mean()
for rate in RATES:
    assert abs(qs[TRANSFERS[0], rate, "no shift"] - qs[TRANSFERS[1], rate, "no shift"]) < 1e-9
SCALE.update(
    mean_single_score_points=MEAN_POINTS,
    quality_sd_points=QSD_POINTS,
    even_odds_expected_score_points={
        str(rate): MEAN_POINTS - qs[1.0, rate, "no shift"] * QSD_POINTS for rate in RATES
    },
    best_share_application_mean_points={str(rate): float(app_mean.quantile(rate)) for rate in RATES},
)
(OUT / "nih_scale.json").write_text(json.dumps(SCALE, indent=1) + "\n")

# chance of funding with the known critic (CRITIC points worse), with the same reviewer and no known
# shift, and after exclusion, at the 80th percentile, at the line, at the 95th and where the gain peaks
# (searched on a 0.05 percentile grid from the 50th); without minus with is the gain
FINE = np.round(np.arange(50, 99.96, 0.05), 2)
chance = []
for t in TRANSFERS:
    for rate in RATES:
        for name, bias in SERIES:
            p, c, w = setup(rate, bias, t)
            d = CRITIC / SD_POINTS
            known = -t * d / np.sqrt(RHO) / 3
            top = FINE[int(np.argmax([gains(inv(x / 100), p, c, d, t, w) for x in FINE]))] / 100
            for where, pos in (
                ("percentile 80", 0.80),
                ("line", 1 - rate),
                ("percentile 95", 0.95),
                ("peak", top),
            ):
                q = inv(pos)
                v = [
                    float(100 * (p_funded(q, fit, c, p, k) * w).sum())
                    for fit, k in ((before, known), (before, 0.0), (after, 0.0))
                ]
                assert abs(v[2] - v[0] - gains(q, p, c, d, t, w)) < 1e-9
                chance.append((t, rate, name, where, round(100 * pos, 4), *v))
CHANCE = ["chance_with_pct", "chance_neutral_pct", "chance_without_pct"]
pd.DataFrame(
    chance, columns=["transfer", "funding_rate", "series", "applicant", "quality_percentile", *CHANCE]
).to_csv(OUT / "chance_table.csv", index=False)
pd.DataFrame(ecurve, columns=["transfer", "funding_rate", "series", "quality_percentile", *CHANCE]).to_csv(
    OUT / "fig4_chance.csv", index=False
)
pd.DataFrame(
    sev,
    columns=["transfer", "funding_rate", "series", "quality_percentile", "points_worse", "delta_sd", *CHANCE],
).to_csv(OUT / "fig4_severity.csv", index=False)
pd.DataFrame(curves, columns=["transfer", "funding_rate", "series", "quality_percentile", "gain_pp"]).to_csv(
    OUT / "fig4_curves.csv", index=False
)
pd.DataFrame(means, columns=["transfer", "funding_rate", "series", "pool", "mean_gain_pp"]).to_csv(
    OUT / "fig4_means.csv", index=False
)
pd.DataFrame(
    drows, columns=["panel", "series", "funding_rate", "applicant", "shift", "delta", "gain_pp", "transfer"]
).to_csv(OUT / "directed_numbers_transfer.csv", index=False)
(OUT / "transfer_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
