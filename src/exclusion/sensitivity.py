"""Sensitivity of the funding-probability calculation to the noise slope and to the discussion sample.

    REVIEW_PUBLIC=... uv run python -I src/exclusion/sensitivity.py [table]

Runs transfer.py once for each variant of variant.py (side by side; minutes each) and writes
results/exclusion/sensitivity.csv: one row per quantity and funding rate, one column per run, the main
calculation read from results/exclusion. With `table`, the variants are not rerun and the table is rebuilt
from their outputs.

Rows: the slope of log score variance on fit; the discussed applications and the two slopes behind the
benchmark weight, with the limits of the slopes' 95% intervals; the conditional lower bound of the weight, the
weight of quality at that bound and the rounded weight used as the benchmark; for the application that an
impartial panel funds half the time, its quality percentile and its chance of funding (%) when the highest-fit
reviewer scores it two points worse, when that reviewer is impartial and when the reviewer is excluded, at the
full effect and at the benchmark weight; its chance with and without the reviewer under the two funders'
shifts; the chance of an application at the 80th percentile with the reviewer two points worse and without;
and the score an impartial reviewer is expected to give the application funded half the time.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variant import MAIN, VARIANTS, folder, slope  # noqa: E402

HERE = Path(__file__).resolve().parent
RATES = (0.1, 0.2, 0.3)
POINTS = 2.0  # points worse on NIH's 1-9 scale
SLOPES = ("within_application_slope", "slope_mean_final_on_mean_preliminary")


def run_variants():
    jobs = {}
    for v in VARIANTS:
        log = folder(v) / "run.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd, env = [sys.executable, "-I", str(HERE / "transfer.py")], {**os.environ, "EXCLUSION_VARIANT": v}
        jobs[v] = subprocess.Popen(cmd, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
    for v, job in jobs.items():
        assert job.wait() == 0, f"{v}: see {folder(v) / 'run.log'}"


def rows(variant: str) -> dict:
    d = folder(variant)
    k = json.loads((MAIN / "calib.json").read_text())["gallo"]["log_disagreement_variance_per_expertise_sd"]
    T, S = (json.loads((d / f).read_text()) for f in ("transfer.json", "nih_scale.json"))
    sev, ch = pd.read_csv(d / "fig4_severity.csv"), pd.read_csv(d / "chance_table.csv")
    rel = T["reliability_of_mean_of_three_preliminary_scores"]
    low = float(sev["transfer"].min())
    out = {
        ("log_variance_slope_on_fit", ""): slope(k, variant),
        ("discussed_applications", ""): T["discussed_applications_with_complete_finals"],
        ("reliability_of_mean_of_three", ""): rel,
    }
    for name in SLOPES:
        for part, x in zip(("", "_lower", "_upper"), T[name], strict=True):
            out[name + part, ""] = x
    a, beta = T["within_application_slope"][0], T["slope_mean_final_on_mean_preliminary"][0]
    out["weight_lower_bound", ""] = T["transfer_if_co_reviewers_do_not_move"][0]
    out["weight_of_quality_at_lower_bound", ""] = (beta - a * (1 - rel)) / rel
    out["weight_used", ""] = low

    def at(table, weight, rate, series, **where):
        m = (table["transfer"] == weight) & (table["funding_rate"] == rate) & (table["series"] == series)
        for col, value in where.items():
            m &= table[col] == value
        assert m.sum() == 1
        return table[m].iloc[0]

    for rate in RATES:
        x = at(sev, 1.0, rate, "no shift", points_worse=POINTS)
        out["quality_percentile_even_odds", rate] = x["quality_percentile"]
        for label, weight in (("full_effect", 1.0), ("benchmark", low)):
            x = at(sev, weight, rate, "no shift", points_worse=POINTS)
            for col in ("with", "neutral", "without"):
                out[f"even_odds_two_points_worse_{label}_chance_{col}_pct", rate] = x[f"chance_{col}_pct"]
        for series in ("US funder shift", "Norwegian funder shift"):
            x = at(sev, 1.0, rate, series, points_worse=0.0)
            for col in ("neutral", "without"):
                out[f"even_odds_{series.replace(' ', '_')}_chance_{col}_pct", rate] = x[f"chance_{col}_pct"]
        x = at(ch, 1.0, rate, "no shift", applicant="percentile 80")
        for col in ("with", "without"):
            out[f"percentile_80_two_points_worse_chance_{col}_pct", rate] = x[f"chance_{col}_pct"]
        out["even_odds_impartial_score_points", rate] = S["even_odds_expected_score_points"][str(rate)]
    out["sd_single_score_points", ""] = S["sd_single_score_points"]
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["table"]:
        run_variants()
    table = pd.DataFrame({v or "main": rows(v) for v in ("", *VARIANTS)})
    table.index = pd.MultiIndex.from_tuples(table.index, names=["quantity", "funding_rate"])
    table.to_csv(MAIN / "sensitivity.csv")
    print(table.to_string())
