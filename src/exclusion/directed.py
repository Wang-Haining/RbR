"""Gain from excluding the best-fitting reviewer for an applicant at the funding line.

    REVIEW_PUBLIC=... uv run python -I src/exclusion/directed.py

Blind (panel a): the applicant knows only that the target is the best-fitting reviewer; the gain depends on
whether such reviewers score work in their own area lower or higher. Directed (panel b): the applicant also
knows that this reviewer scores them delta single-reviewer SDs lower. Gains assume the target would have
been assigned and scale with that probability. Reads results/exclusion/calib.json and data/nih, and writes
results/exclusion/directed_numbers.csv and directed_summary.txt. With EXCLUSION_VARIANT set, the slope of log
score variance on fit and the output folder are those of variant.py.
"""

import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from model import Params, cutoff, fits, gain  # noqa: E402
from variant import MAIN, OUT, slope  # noqa: E402

from paths import REVIEW_PUBLIC  # noqa: E402

C = json.loads((MAIN / "calib.json").read_text())
GAL = C["gallo"]["bias_score_sd_per_expertise_sd"]
NOR = C["norway_nrc"]["expert_minus_panel_score_sd"]
LOGVAR = slope(C["gallo"]["log_disagreement_variance_per_expertise_sd"])
RHO = C["nih"]["single_reviewer_reliability"][0]
RATES = [(0.10, "10% funded"), (0.20, "20%"), (0.30, "30%")]
POSITIONS = [50, 75, 90, 95]
inv = NormalDist().inv_cdf
before, after, _ = fits()


def g(rate, bias, delta, q=None):
    """Gain in percentage points; q defaults to the applicant at the funding line."""
    p = Params(bias / np.sqrt(RHO), -LOGVAR / 2, RHO, rate)
    q = inv(1 - rate) if q is None else q
    return float(100 * gain(q, before, after, p, cutoff(before, p), delta).mean())


def main():
    # how common a disagreement of a given size is between two reviewers of one application (Gallo S1)
    d = pd.read_csv(Path(REVIEW_PUBLIC) / "gallo2016" / "gallo2016_S1.csv", lineterminator="\r")
    d.columns = [c.strip() for c in d.columns]
    gap = d.groupby("PropID")["SM"].agg(lambda s: abs(s.iloc[0] - s.iloc[1])) / d["SM"].std()
    scale_by = {x: float((gap >= x).mean()) for x in (0.5, 1.0, 1.5, 2.0)}

    rows, lines = [], []
    xs = np.linspace(-0.3, 0.3, 25)
    for rate, label in RATES:
        ys = [g(rate, x, 0.0) for x in xs]
        rows += [("a", "curve", rate, "line", x, 0.0, y) for x, y in zip(xs, ys, strict=True)]
        for name, est in (("Gallo", GAL), ("Norway", NOR)):
            vals = [g(rate, v, 0.0) for v in est]
            rows += [
                ("a", f"{name} {k}", rate, "line", v, 0.0, y)
                for k, v, y in zip(("estimate", "low", "high"), est, vals, strict=True)
            ]
            lines.append(
                f"blind | {label} | {name} shift {est[0]:+.2f}: {vals[0]:+.1f} pp "
                f"({min(vals[1:]):+.1f} to {max(vals[1:]):+.1f})"
            )
    ds = np.linspace(-1.0, 2.0, 31)
    for rate, label in RATES:
        mid = [g(rate, 0.0, x) for x in ds]
        lo = [g(rate, NOR[0], x) for x in ds]
        hi = [g(rate, GAL[0], x) for x in ds]
        rows += [("b", "no shift", rate, "line", 0.0, x, y) for x, y in zip(ds, mid, strict=True)]
        rows += [("b", "Norway shift", rate, "line", NOR[0], x, y) for x, y in zip(ds, lo, strict=True)]
        rows += [("b", "Gallo shift", rate, "line", GAL[0], x, y) for x, y in zip(ds, hi, strict=True)]
        for x in (0.0, 0.5, 1.0, 1.5):
            v = [g(rate, s, x) for s in (0.0, NOR[0], GAL[0])]
            lines.append(
                f"directed | {label} | at the line, delta {x:.1f}: {v[0]:+.1f} pp "
                f"({min(v):+.1f} to {max(v):+.1f})"
            )
        for pos in POSITIONS:
            for x in (0.0, 0.5, 1.0, 1.5):
                y = g(rate, 0.0, x, inv(pos / 100))
                rows.append(("b", "no shift", rate, f"percentile {pos}", 0.0, x, y))
                lines.append(f"directed | {label} | percentile {pos}, delta {x:.1f}: {y:+.1f} pp")
    cols = ["panel", "series", "funding_rate", "applicant", "shift", "delta", "gain_pp"]
    pd.DataFrame(rows, columns=cols).to_csv(OUT / "directed_numbers.csv", index=False)
    scale = "Gallo S1, two reviewers of one application differ by at least: " + ", ".join(
        f"{k} SD in {100 * v:.0f}% of applications" for k, v in scale_by.items()
    )
    head = (
        f"reliability {RHO:.3f} | log variance slope {LOGVAR:.3f} | applications {len(before):,} | assign 1"
    )
    (OUT / "directed_summary.txt").write_text("\n".join([head, scale, *lines]) + "\n")
    print(head, scale, *[x for x in lines if "percentile" not in x], sep="\n")


if __name__ == "__main__":
    main()
