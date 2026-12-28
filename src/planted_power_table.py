"""Collect the runs of planted_power.py, and state exactly how the estimate moves with what is planted.

    uv run python -I src/planted_power_table.py

Reads results/nih/strategic/planted_power/<tag>_summary.csv and <tag>_thresholds.csv, the replicates in
work/out/planted_power and data/nih/strategic/units.parquet. Writes, in the same results folder, table.csv
(per share of applications: the team members reassigned per 1,000 applications, the mean estimate and the
share of samples in which the excess is detected, for reassignment spread at random under the two backgrounds
and for reassignment that fills whole study sections), runs.csv (one row per run: spread and coverage without
planting, the skewness of the estimate and its correlation with the bootstrap standard error, detection, and
the planted share detected in 80% and 90% of samples) and slope.csv.

slope.csv is algebra on the observed sample, not a simulation. The model is linear in the outcome, so a team
member placed at institution u changes the estimate per 1,000 applications by 1000 * n13 * a_u, with a_u the
institution's centered regressors times the row of the pseudo-inverse for listed top-band institutions. The
a_u of listed top-band institutions sum to one, so team members spread evenly over those institutions move the
estimate one for one. Drawing one institution per application gives more weight to applications with few
listed top-band institutions, and vacating an off-roster top-band institution widens the contrast the
coefficient measures; slope.csv gives the mean change per planted team member under each rule.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS, WORK  # noqa: E402

RES = RESULTS / "nih" / "strategic" / "planted_power"
REPS = WORK / "out" / "planted_power"
NULL = "exact null"


def summary(tag):
    s = pd.read_csv(RES / f"{tag}_summary.csv")
    return s[s["background"].str.contains(NULL)].set_index("share_%")


A, B, C = summary("A_move"), summary("B_move"), summary("A_sections")
table = pd.DataFrame(
    {
        "share_of_applications_%": A.index,
        "replicates": A["replicates"].astype(int).values,
        "reassigned_per_1000_applications": A["planted_per_1000"].values,
        "estimate_mean_random_observed": A["estimate_mean"].values,
        "detected_%_random_observed": A["lower_bound_above_zero_%"].values,
        "mc_se_random_observed": A["above_mc_se"].values,
        "estimate_mean_random_redrawn": B["estimate_mean"].values,
        "detected_%_random_redrawn": B["lower_bound_above_zero_%"].values,
        "mc_se_random_redrawn": B["above_mc_se"].values,
        "reassigned_per_1000_applications_sections": C["planted_per_1000"].values,
        "estimate_mean_sections_observed": C["estimate_mean"].values,
        "detected_%_sections_observed": C["lower_bound_above_zero_%"].values,
        "mc_se_sections_observed": C["above_mc_se"].values,
        "study_sections_with_a_reassigned_member_random": A["clusters_planted_mean"].values,
        "study_sections_with_a_reassigned_member_sections": C["clusters_planted_mean"].values,
    }
)
table.to_csv(RES / "table.csv", index=False)

rows = []
for tag, background, planting in (
    ("A_move", "outcomes as observed", "applications at random, team member reassigned"),
    ("B_move", "outcomes redrawn without listed status", "applications at random, team member reassigned"),
    ("A_add", "outcomes as observed", "applications at random, team member added"),
    ("A_bernoulli", "outcomes as observed", "each application with probability q, team member reassigned"),
    ("A_sections", "outcomes as observed", "whole study sections, team member reassigned"),
):
    s = summary(tag)
    z = s.loc[0.0]
    t = pd.read_csv(RES / f"{tag}_thresholds.csv")
    t = t[t["background"].str.contains(NULL) & t["unit"].str.startswith("%")].set_index("level")
    row = {
        "run": tag,
        "background": background,
        "planting": planting,
        "replicates": int(z["replicates"]),
        "sd_of_estimate": z["empirical_sd"],
        "mean_bootstrap_se": z["se_boot_mean"],
        "estimate_mean": z["estimate_mean"],
        "estimate_mean_mc_se": z["bias_mc_se"],
        "coverage_%": z["coverage_%"],
        "coverage_mc_se": z["coverage_mc_se"],
        "lower_limit_above_zero_%": z["lower_bound_above_zero_%"],
        "lower_limit_above_zero_mc_se": z["above_mc_se"],
        "upper_limit_below_zero_%": z["interval_excludes_zero_%"] - z["lower_bound_above_zero_%"],
        "interval_excludes_zero_%": z["interval_excludes_zero_%"],
        "interval_excludes_zero_mc_se": z["excludes_mc_se"],
    }
    r0 = pd.read_parquet(REPS / f"{tag}_replicates.parquet")
    r0 = r0[r0["share"] == 0]
    e0 = r0["est"] - r0["background_population"]
    row["skewness_of_estimate"] = float(((e0 - e0.mean()) ** 3).mean() / e0.std(ddof=0) ** 3)
    row["correlation_of_estimate_and_bootstrap_se"] = float(np.corrcoef(e0, r0["se_boot"])[0, 1])
    for q in (1.0, 1.5, 2.0, 3.0):
        row[f"detected_%_at_{q:g}%"] = s.loc[q, "lower_bound_above_zero_%"]
        row[f"detected_mc_se_at_{q:g}%"] = s.loc[q, "above_mc_se"]
        row[f"planted_share_%_at_{q:g}%"] = s.loc[q, "planted_share_%_mean"]
        row[f"sections_planted_at_{q:g}%"] = s.loc[q, "clusters_planted_mean"]
    for level in (0.8, 0.9):
        row[f"share_%_detected_in_{level:.0%}"] = t.loc[level, "value"]
        row[f"share_%_detected_in_{level:.0%}_mc_lo"] = t.loc[level, "mc_lo"]
        row[f"share_%_detected_in_{level:.0%}_mc_hi"] = t.loc[level, "mc_hi"]
    rows.append(row)
runs = pd.DataFrame(rows)
p = pd.read_csv(RES / "P_move_summary.csv")
runs.attrs["sd_applications_resampled"] = float(
    p[p["background"].str.contains(NULL) & (p["share_%"] == 0)]["empirical_sd"].iloc[0]
)
runs.to_csv(RES / "runs.csv", index=False)

# --- the change of the estimate per planted team member, on the observed sample
M = pd.read_parquet(DATA / "nih" / "strategic" / "units.parquet")
M = M[M.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())]
M = M.reset_index(drop=True)
names, cols = [], []
for b in ["1-3", "4-10", "11+", "unscored"]:
    for u in ["on", "unseen"]:
        names.append(f"{u}:{b}")
        cols.append(((M["unit"] == u) & (M["band"] == b)).astype(float).values)
for b in ["4-10", "11+", "unscored"]:
    names.append(f"band:{b}")
    cols.append((M["band"] == b).astype(float).values)
for j in range(1, 5):
    names.append(f"size5:{j}")
    cols.append((M["size5"] == j).astype(float).values)
    names.append(f"pf5:{j}")
    cols.append((M["pf5"] == j).astype(float).values)
X = np.column_stack(cols)
app = M["project_num"].astype("category").cat.codes.values
cnt = np.bincount(app)
Xd = X - (np.apply_along_axis(lambda c: np.bincount(app, weights=c), 0, X) / cnt[:, None])[app]
keep = Xd.std(0) > 0
Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=True) if k]
P, napp = Xd.shape[1], len(cnt)
y = M["hit"].astype(float).values
top = ((M["unit"] == "on") & (M["band"] == "1-3")).values
off13 = ((M["unit"] == "off") & (M["band"] == "1-3")).values
g = np.linalg.pinv(Xd.T @ Xd, rcond=np.finfo(float).eps * P, hermitian=True)[names.index("on:1-3")]
a = Xd @ g
ntop = int(top.sum())
D = pd.DataFrame({"app": app, "w": a * ntop, "top": top, "off13": off13, "hit": y})
free = D[D["top"] & (D["hit"] == 0)]
elig = free.groupby("app")["w"].mean()
hits = D[D["hit"] == 1].groupby("app")
vac = hits["w"].mean().reindex(elig.index).fillna(0.0)
vac_top = hits["top"].mean().reindex(elig.index).fillna(0.0)
vac_off = hits["off13"].mean().reindex(elig.index).fillna(0.0)
m = D[D["top"]].groupby("app")["w"].agg(["size", "mean"])
by_m = D[D["top"]].join(m["size"].rename("m"), on="app").groupby("m")["w"].agg(["size", "mean"])
beta0 = float(a @ y)
slope = pd.Series(
    {
        "applications": napp,
        "listed_top_band_institutions": ntop,
        "applications_with_a_free_listed_top_band_institution": len(elig),
        "of_them_with_an_institution_hosting_a_team_member": int(
            hits.ngroups - (~hits.size().index.isin(elig.index)).sum()
        ),
        "sum_of_weights_over_listed_top_band_institutions": float(a[top].sum()),
        "estimate_per_1000_applications": 1000 * ntop / napp * beta0,
        "change_per_team_member_spread_evenly_over_listed_top_band_institutions": float(
            D.loc[D["top"], "w"].mean()
        ),
        "change_per_team_member_added_one_free_institution_per_application": float(elig.mean()),
        "change_per_team_member_reassigned_one_free_institution_per_application": float((elig - vac).mean()),
        "share_of_reassignments_that_vacate_a_listed_top_band_institution": float(vac_top.mean()),
        "share_of_reassignments_that_vacate_an_off_roster_top_band_institution": float(vac_off.mean()),
        "mean_weight_of_an_off_roster_top_band_institution_hosting_a_team_member": float(
            D.loc[D["off13"] & (D["hit"] == 1), "w"].mean()
        ),
        **{
            f"mean_weight_listed_top_band_institution_on_applications_with_{k}": float(v)
            for k, v in by_m["mean"].items()
        },
        **{f"listed_top_band_institutions_on_applications_with_{k}": int(v) for k, v in by_m["size"].items()},
    },
    name="value",
)
slope.to_csv(RES / "slope.csv", header=True)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
print(table.round(2).to_string(index=False))
print()
print(runs.round(2).T.to_string())
sd_p = runs.attrs["sd_applications_resampled"]
print(f"\nSD of the estimate when applications, not sections, are resampled: {sd_p:.2f}")
print()
print(slope.to_string())
