"""Detection of added co-PIs by the two tests, in one table: results/nih/use_exante/detection.csv and detection_calibrated.csv.

uv run python -I src/use_exante/detection_table.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import RESULTS  # noqa: E402

A = RESULTS.parent / "strategic" / "planted_power"
B = RESULTS / "detection"
rows = []
for lab, d in (("by attendance", A), ("by earlier rosters", B)):
    t = pd.read_csv(d / "table.csv")
    for r in t.to_dict("records"):
        rows.append(
            {
                "test": lab,
                "applications reassigned, %": r["share_of_applications_%"],
                "reassigned per 1,000": r["reassigned_per_1000_applications"],
                "detected at random, %": r["detected_%_random_observed"],
                "outcomes redrawn, detected, %": r["detected_%_random_redrawn"],
                "whole study sections, detected, %": r["detected_%_sections_observed"],
                "sections reached, at random": r["study_sections_with_a_reassigned_member_random"],
                "sections reached, whole sections": r["study_sections_with_a_reassigned_member_sections"],
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "detection.csv", index=False)
print(R.round(2).to_string(index=False))
rows = []
for lab, d in (("by attendance", A), ("by earlier rosters", B)):
    m = pd.read_csv(d / "runs.csv").set_index("run").loc["A_move"]
    for k in (
        "sd_of_estimate",
        "mean_bootstrap_se",
        "coverage_%",
        "lower_limit_above_zero_%",
        "upper_limit_below_zero_%",
        "correlation_of_estimate_and_bootstrap_se",
        "share_%_detected_in_80%",
        "share_%_detected_in_90%",
    ):
        rows.append({"test": lab, "quantity": k.replace("_", " "), "value": m[k]})
    n = pd.read_csv(d / "calibration" / "null_rates.csv")
    for x in n.to_dict("records"):
        w = x[n.columns[0]]
        rows.append(
            {
                "test": lab,
                "quantity": f"no reassignment, {w}: lower limit above zero, 95% interval, %",
                "value": x["lower_limit_above_zero_%_as_it_is"],
            }
        )
        rows.append(
            {
                "test": lab,
                "quantity": f"no reassignment, {w}: lower limit above zero, calibrated, %",
                "value": x["lower_limit_above_zero_%_at_set_level"],
            }
        )
    t = pd.read_csv(d / "calibration" / "detection.csv")
    for x in t[t["share_of_applications_%"].isin([1, 2])].to_dict("records"):
        rows.append(
            {
                "test": lab,
                "quantity": f"calibrated detection, {x['placement']}, {x['share_of_applications_%']:g}% of applications",
                "value": x["detected_%_at_set_level"],
            }
        )
    v = pd.read_csv(d / "calibration" / "levels.csv")
    v = v[v["lower_limit_above_zero_%_streams_1_4"] <= 2.5]
    rows.append(
        {
            "test": lab,
            "quantity": "calibrated percentile of the lower limit (at most 2.5% of samples without reassignment above zero)",
            "value": v["level_%"].max(),
        }
    )
C = pd.DataFrame(rows).pivot(index="quantity", columns="test", values="value")
C.to_csv(RESULTS / "detection_calibrated.csv")
print(C.to_string())
