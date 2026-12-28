"""Detection by the NIH use test when its one-sided rate without planting is set to 2.5%.

    uv run python -I src/planted_power_calibrate.py        # after the runs of src/local/planted_power.sh

The test counts an excess as detected when the lower limit of the 95% percentile interval, the 2.5% point of
the resampled estimates, is above zero. Without any team member reassigned this happens in more than 2.5% of
the samples of src/planted_power.py. Here the level of the lower limit is lowered until it happens in 2.5% of
them. The statistic is the one the test already uses (where zero falls among the resampled estimates), so the
order in which samples are ranked is unchanged and only the nominal level moves: the calibration of a
percentile interval by a second level of resampling.

  level       set on 20,000 samples with no reassignment (runs null_s1 to null_s4, streams 1-4 of seed 42):
              the highest level, in steps of 0.05%, at which the lower limit is above zero in at most 2.5%
              of them.
  check       20,000 further samples with no reassignment (null_s5 to null_s8, streams 5-8), which played no
              part in setting the level, and the 2,000 samples of the main runs (stream 0).
  detection   on the 2,000 samples of the main runs (A_move, A_sections), at every share, for random
              placement and for whole study sections: the test as it is and at the set level, on the same
              samples. Random placement also has 2.25% and 2.5% of applications (run A_move_fine), so that
              the share at which detection reaches 90% is interpolated over a quarter of a point.
  one check   the same exercise with a different statistic, the estimate divided by its bootstrap standard
              error with a cut-off taken from streams 1-4, to see whether the answer depends on the statistic.

Every sample is in the exact-null form of the simulation: the observed coefficient is subtracted from the
estimate and from every limit (column background_population). Monte Carlo standard errors of the rates at the
set level include the uncertainty of the level (2,000 joint resamples of streams 1-4 and of the samples the
rate is computed on; seed 42).

Reads the replicates and lower limits in work/out/planted_power/ and its subfolder calibration/. Writes, in
results/nih/strategic/planted_power/calibration/, null_rates.csv (rates without reassignment in each set of
samples), levels.csv (the rate at every level), detection.csv, thresholds.csv (the share of applications at
which detection reaches 80% and 90%) and statistic_check.csv."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RESULTS, WORK  # noqa: E402

REP = WORK / "out" / "planted_power"
OUT = RESULTS / "nih" / "strategic" / "planted_power" / "calibration"
OUT.mkdir(parents=True, exist_ok=True)
LEVELS = np.arange(1, 81) / 20  # percent, as in planted_power.py
K95 = 49  # LEVELS[49] = 2.5, the lower limit of the 95% interval
TARGET = 0.025
NBOOT = 2000


def load(tag: str, sub: str = "calibration") -> pd.DataFrame:
    """Replicates of one run in exact-null form, with the first level whose lower limit is above zero."""
    R = pd.read_parquet(REP / sub / f"{tag}_replicates.parquet")
    L = np.load(REP / sub / f"{tag}_lower_limits.npy")
    assert L.shape == (len(R), len(LEVELS)) and (L[:, K95] == R["lo"].values).all(), tag
    assert (np.diff(L, axis=1) >= 0).all()
    bg = R["background_population"].values
    # the lower limit rises with the level, so it is above zero at level index k exactly when k >= first
    R["first"] = ((L - bg[:, None]) <= 0).sum(1)
    R["est0"], R["lo0"], R["hi0"] = R["est"] - bg, R["lo"] - bg, R["hi"] - bg
    R["t"] = R["est0"] / R["se_boot"]
    return R


def se(p: float, n: int) -> float:
    return 100 * np.sqrt(p * (1 - p) / n)


def set_level(first: np.ndarray) -> int:
    """Index of the highest level at which the lower limit is above zero in at most TARGET of the samples."""
    rate = np.cumsum(np.bincount(first, minlength=len(LEVELS) + 1))[: len(LEVELS)] / len(first)
    ok = np.flatnonzero(rate <= TARGET)
    return int(ok[-1])


def threshold(p: np.ndarray, v: np.ndarray, level: float) -> float:
    """Share at which detection reaches `level`, by linear interpolation between the simulated shares."""
    if p.max() < level:
        return np.nan
    j = int(np.argmax(p >= level))
    return (
        float(v[j])
        if j == 0
        else float(v[j - 1] + (level - p[j - 1]) / (p[j] - p[j - 1]) * (v[j] - v[j - 1]))
    )


# --- the samples of the main runs (stream 0)
S0 = {"random placement": load("A_move", ""), "whole study sections": load("A_sections", "")}
# random placement again with 2.25% and 2.5% of applications added (--shares): the placements are nested and
# the samples and inner weights do not depend on the list of shares, so the seven shares above must come back
# as they were; the two further shares serve the share at which detection reaches 90%
FINE = load("A_move_fine")
m = FINE["share"].isin(S0["random placement"]["share"].unique()).values
A7 = S0["random placement"]
assert all((FINE.loc[m, c].values == A7[c].values).all() for c in A7.columns), "A_move_fine"
print(
    f"stream 0, random placement with two further shares: {int(m.sum()):,} rows equal to the seven-share run"
)
S0["random placement"] = FINE
CAL = pd.concat([load(f"null_s{k}") for k in (1, 2, 3, 4)], ignore_index=True)
VAL = pd.concat([load(f"null_s{k}") for k in (5, 6, 7, 8)], ignore_index=True)
Z0 = S0["random placement"]
Z0 = Z0[Z0["share"] == 0].reset_index(drop=True)
assert (CAL["share"] == 0).all() and (VAL["share"] == 0).all()
ests = [Z0["est"].values[:2000]] + [load(f"null_s{k}")["est"].values[:2000] for k in range(1, 9)]
assert all((ests[i] != ests[j]).mean() > 0.99 for i in range(9) for j in range(i)), "streams must differ"
print(
    f"samples with no reassignment: {len(CAL):,} to set the level, {len(VAL):,} to check it, "
    f"{len(Z0):,} in stream 0"
)

# --- the level
k_set = set_level(CAL["first"].values)
lev = LEVELS[k_set]
print(
    f"\nlevel of the lower limit: {LEVELS[K95]:.2f}% in the test as it is; {lev:.2f}% gives at most 2.5% on "
    f"streams 1-4 (two limits at this level make a {100 - 2 * lev:.1f}% interval)"
)
rows = []
for k, lv in enumerate(LEVELS):
    r = {"level_%": lv}
    for name, D in (("streams_1_4", CAL), ("streams_5_8", VAL), ("stream_0", Z0)):
        p = float((D["first"] <= k).mean())
        r[f"lower_limit_above_zero_%_{name}"], r[f"mc_se_{name}"] = 100 * p, se(p, len(D))
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "levels.csv", index=False)

rng = np.random.default_rng(42)
cal_first = CAL["first"].values
kb = np.array([set_level(cal_first[rng.integers(len(cal_first), size=len(cal_first))]) for _ in range(NBOOT)])
print(
    f"level over {NBOOT:,} resamples of streams 1-4: {LEVELS[kb].mean():.3f}% "
    f"(SD {LEVELS[kb].std(ddof=1):.3f}, 2.5th to 97.5th percentile {np.percentile(LEVELS[kb], 2.5):.2f}% to "
    f"{np.percentile(LEVELS[kb], 97.5):.2f}%)"
)

# --- rates without reassignment
rows = []
for name, D in (
    ("streams 1-4 (level set here)", CAL),
    ("streams 5-8 (independent check)", VAL),
    ("streams 1-8 together", pd.concat([CAL, VAL], ignore_index=True)),
    ("stream 0 (the 2,000 samples of the main runs)", Z0),
):
    n = len(D)
    up, dn, sl = (D["first"] <= K95).mean(), (D["hi0"] < 0).mean(), (D["first"] <= k_set).mean()
    if name.startswith(("streams 5-8", "stream 0")):  # level uncertainty: independent of D
        f = D["first"].values
        sl_se = 100 * np.std([(f[rng.integers(n, size=n)] <= k).mean() for k in kb], ddof=1)
    else:
        sl_se = np.nan  # the level was chosen on these samples
    rows.append(
        {
            "samples_with_no_reassignment": name,
            "n": n,
            "lower_limit_above_zero_%_as_it_is": 100 * up,
            "mc_se_as_it_is": se(up, n),
            "upper_limit_below_zero_%": 100 * dn,
            "mc_se_upper": se(dn, n),
            "interval_covers_zero_%": 100 * ((D["lo0"] <= 0) & (D["hi0"] >= 0)).mean(),
            "lower_limit_above_zero_%_at_set_level": 100 * sl,
            "mc_se_at_set_level_binomial": se(sl, n),
            "mc_se_at_set_level_with_level_uncertainty": sl_se,
            "estimate_mean": D["est0"].mean(),
            "estimate_sd": D["est0"].std(ddof=1),
            "correlation_of_estimate_and_bootstrap_se": np.corrcoef(D["est0"], D["se_boot"])[0, 1],
        }
    )
N = pd.DataFrame(rows)
N.to_csv(OUT / "null_rates.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("\nwithout reassignment\n" + N.round(3).to_string(index=False))

# --- detection on the samples of the main runs: as it is and at the set level, same samples
t_cut = float(np.quantile(CAL["t"], 1 - TARGET))
rows, thr, chk = [], [], []
for lab, R in S0.items():
    reps = np.sort(R["rep"].unique())
    F = R.pivot(index="rep", columns="share", values="first").loc[reps]
    T = R.pivot(index="rep", columns="share", values="t").loc[reps]
    shares = F.columns.values
    f = F.values
    a0, a1 = f <= K95, f <= k_set
    ib = rng.integers(len(reps), size=(NBOOT, len(reps)))
    b0 = np.array([a0[i].mean(0) for i in ib])
    b1 = np.array([(f[i] <= k).mean(0) for i, k in zip(ib, kb, strict=True)])
    for j, q in enumerate(shares):
        d = R[R["share"] == q]
        rows.append(
            {
                "placement": lab,
                "share_of_applications_%": 100 * q,
                "samples": len(reps),
                "sections_with_a_reassigned_co_PI_mean": d["clusters_planted"].mean(),
                "detected_%_as_it_is": 100 * a0[:, j].mean(),
                "mc_se_as_it_is": 100 * b0[:, j].std(ddof=1),
                "detected_%_at_set_level": 100 * a1[:, j].mean(),
                "mc_se_at_set_level": 100 * b1[:, j].std(ddof=1),
                "difference_points": 100 * (a1[:, j].mean() - a0[:, j].mean()),
                "mc_se_difference": 100 * (b1[:, j] - b0[:, j]).std(ddof=1),
                "samples_detected_only_as_it_is": int((a0[:, j] & ~a1[:, j]).sum()),
            }
        )
        chk.append(
            {
                "placement": lab,
                "share_of_applications_%": 100 * q,
                "detected_%_t_above_1.96": 100 * (T.values[:, j] > 1.959964).mean(),
                "detected_%_t_above_cut_off_from_streams_1_4": 100 * (T.values[:, j] > t_cut).mean(),
                "detected_%_lower_limit_at_set_level": 100 * a1[:, j].mean(),
            }
        )
    for level in (0.8, 0.9):
        v = 100 * shares
        p0, p1 = threshold(a0.mean(0), v, level), threshold(a1.mean(0), v, level)
        t0 = [threshold(b, v, level) for b in b0]
        t1 = [threshold(b, v, level) for b in b1]
        thr.append(
            {
                "placement": lab,
                "detected_in": f"{level:.0%} of samples",
                "share_%_as_it_is": p0,
                "mc_lo_as_it_is": np.nanpercentile(t0, 2.5) if np.isfinite(p0) else np.nan,
                "mc_hi_as_it_is": np.nanpercentile(t0, 97.5) if np.isfinite(p0) else np.nan,
                "share_%_at_set_level": p1,
                "mc_lo_at_set_level": np.nanpercentile(t1, 2.5) if np.isfinite(p1) else np.nan,
                "mc_hi_at_set_level": np.nanpercentile(t1, 97.5) if np.isfinite(p1) else np.nan,
                "resamples_not_reaching_it_at_set_level": int(np.isnan(t1).sum()),
            }
        )
Dt = pd.DataFrame(rows)
Dt.to_csv(OUT / "detection.csv", index=False)
Th = pd.DataFrame(thr)
Th.to_csv(OUT / "thresholds.csv", index=False)
print("\ndetection on the 2,000 samples of the main runs\n" + Dt.round(2).to_string(index=False))
print("\nshare of applications at which detection reaches 80% and 90%\n" + Th.round(2).to_string(index=False))

# --- one check: another statistic
C = pd.DataFrame(chk)
tv = float((VAL["t"] > t_cut).mean())
t196 = float((pd.concat([CAL, VAL])["t"] > 1.959964).mean())
C.to_csv(OUT / "statistic_check.csv", index=False)
# why the two part under whole study sections: the bootstrap standard error there against random placement
for lab, R in S0.items():
    d = R[R["share"] == 0.02]
    print(
        f"{lab}, 2% of applications: estimate {d['est0'].mean():.1f} (SD {d['est0'].std(ddof=1):.1f}), "
        f"mean bootstrap SE {d['se_boot'].mean():.1f}, mean distance from the estimate to the 2.5% limit "
        f"{(d['est0'] - d['lo0']).mean():.1f} and to the 97.5% limit {(d['hi0'] - d['est0']).mean():.1f}"
    )
print(
    f"\nestimate divided by its bootstrap standard error: above 1.96 in {100 * t196:.2f}% of streams 1-8 "
    f"without reassignment; cut-off with 2.5% of streams 1-4 above it {t_cut:.3f}; above that cut-off in "
    f"{100 * tv:.2f}% of streams 5-8 (Monte Carlo SE {se(tv, len(VAL)):.2f})"
)
print(C.round(2).to_string(index=False))
C["d"] = (C["detected_%_t_above_cut_off_from_streams_1_4"] - C["detected_%_lower_limit_at_set_level"]).abs()
for lab, d in C.groupby("placement", sort=False)["d"].max().items():
    print(f"largest difference between the two calibrated statistics, {lab}: {d:.2f} points")
