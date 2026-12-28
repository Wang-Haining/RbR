"""Fig. 1a: what each of the three exclusions costs the panel, and what it does to the chance of funding (NIH).

    uv run python -I src/supplementary/fit_by_rank/three_exclusions.py        # after by_application.sh; seconds

The panel holds the reviewers ranked first to third by fit among the standing reviewers without a fixed tie, and the
second is the unfavorable one. The targeted institutional exclusion removes the second, the ordinary institutional
exclusion the fifth, who is not on the panel, and the ordinary collaborator exclusion the third. Only that reviewer
leaves, and the fourth takes the open seat. The exclusions are illustrative: the reviewer at that rank is treated as if
they had the tie.

Fit advantage lost: the sum over applications of the fit lost by the panel, (g2 - g4) / 3 or (g3 - g4) / 3, over the
sum of the panel's fit above the roster mean, (g1 + g2 + g3) / 3 - m. Fit is measured on papers that do not rank.

Chance of funding: the calculation of Fig. 3 (src/exclusion/model.py, calibration in results/exclusion/) at a 10%
funding rate, for an application at the funding line that the unfavorable reviewer scores two points too harshly on
NIH's scale. Fit is on all papers, in roster SDs above the roster median. As for Fig. 3, the reviewers who leave and
enter have their own fit and the two who stay their mean, so the chance before the exclusion differs in the second
decimal between the first row and the third.

Writes to results/supplementary/fit_by_rank/:
    three_exclusions.csv   one row per exclusion; fit_lost and fit_advantage are the two sums
    fit_by_rank.csv        fit above the roster mean at ranks 1 to 8, and as a percentage of the panel's (the grays)"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "exclusion")]
from model import Params, p_funded  # noqa: E402

from paths import OUT, RESULTS  # noqa: E402

DEST = RESULTS / "supplementary" / "fit_by_rank"
DEST.mkdir(parents=True, exist_ok=True)
A = pd.read_parquet(OUT / "supplementary" / "fit_by_rank" / "by_application.parquet").set_index("project_num")
A = A.dropna(subset=["g1", "g2", "g3", "g4", "a1", "a2", "a3", "a4"])

# the panel
advantage = A[["g1", "g2", "g3"]].mean(axis=1) - A["m"]


def lost(rank: int) -> float:
    return ((A[f"g{rank}"] - A["g4"]) / 3).sum()


F = []
for k in range(1, 9):
    x = A.dropna(subset=[f"g{k}"])
    above = x[f"g{k}"] - x["m"]
    F.append((k, len(x), above.mean(), 100 * above.sum() / advantage[x.index].sum()))
F = pd.DataFrame(F, columns=["rank", "applications", "fit_above_roster_mean", "pct_of_panel_fit_advantage"])
F.to_csv(DEST / "fit_by_rank.csv", index=False)

# the applicant
cal = json.loads((RESULTS / "exclusion" / "calib.json").read_text())
scale = json.loads((RESULTS / "exclusion" / "nih_scale.json").read_text())
rho = cal["nih"]["single_reviewer_reliability"][0]
P = Params(0.0, -cal["gallo"]["log_disagreement_variance_per_expertise_sd"][0] / 2, rho, 0.10)
HARSH = -2.0 / scale["sd_single_score_points"] / np.sqrt(rho) / 3  # two points, in the mean of three scores
R = pd.read_parquet(OUT / "panel_fit_B" / "panel_fit_by_application.parquet").set_index("project_num")
R = R.loc[A.index, ["roster_median", "roster_sd"]]
fit = {k: ((A[f"a{k}"] - R["roster_median"]) / R["roster_sd"]).to_numpy() for k in (1, 2, 3, 4)}
assert all(np.isfinite(v).all() for v in fit.values())


def seats(rank: int) -> tuple:
    """Fit of the panel before and after the reviewer at `rank` leaves."""
    stay = np.mean([fit[k] for k in (1, 2, 3) if k != rank], axis=0)
    return tuple(np.column_stack([fit[k], stay, stay]) for k in (rank, 4))


def chance(panel: np.ndarray, harsh: bool) -> float:
    """At the funding line quality equals the cutoff, and both drop out."""
    return 100 * float(p_funded(0.0, panel, 0.0, P, HARSH if harsh else 0.0).mean())


(before_2, after_2), (before_3, after_3) = seats(2), seats(3)
T = pd.DataFrame(
    [
        ("targeted institutional exclusion", 2, lost(2), chance(before_2, True), chance(after_2, False)),
        ("ordinary institutional exclusion", 5, 0.0, chance(before_2, True), chance(before_2, True)),
        ("ordinary collaborator exclusion", 3, lost(3), chance(before_3, True), chance(after_3, True)),
    ],
    columns=["exclusion", "rank_excluded", "fit_lost", "chance_before_pct", "chance_after_pct"],
)
T["change_points"] = T["chance_after_pct"] - T["chance_before_pct"]
T.insert(2, "applications", len(A))
T.insert(4, "fit_advantage", advantage.sum())
T.insert(5, "fit_advantage_lost_pct", 100 * T["fit_lost"] / T["fit_advantage"])
T.to_csv(DEST / "three_exclusions.csv", index=False)
print(T.to_string(index=False), F.to_string(index=False), sep="\n")
