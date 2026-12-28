"""The main analysis of Fig. 4b, the NIH row of Fig. 4c, the unadjusted rates beside them, and the one-sided upper bound of the net difference.

    uv run python -I src/use_exante/fig4_numbers.py                       # after all_funded.py
    COI_WORK=data/work uv run python -I src/use_exante/fig4_numbers.py    # from the coded tables

It reads the units of the tests and nothing else: due.parquet (Fig. 4b) and main.parquet, the applications with a co-PI at another
institution, and records/due_all_funded.parquet, every funded application (Fig. 4c). Writes to results/nih/use_exante/:

fig4.csv          rates at listed and off-roster institutions, the adjusted difference and, for Fig. 4c, that difference over the rate at
                  listed institutions, which is estimated again in every resample; column panel names the panel that shows a row
upper_bound.csv   one-sided upper bound of the net difference between the two groups (not a share of applicants)

The further adjusted estimates of Fig. 4b are in history.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines
from shared import KEEP_IN, RESULTS, STORED, M

ALL = ("1-3", "4-10", "11+")
rows, upper = [], []
for test, panel, path, arms, bands in (
    ("by earlier rosters", "b", STORED / "due.parquet", ("on",), ALL),
    ("by attendance", "", STORED / "main.parquet", ("on", "unseen"), ALL),
    (
        "by earlier rosters, all funded applications",
        "c",
        KEEP_IN / "due_all_funded.parquet",
        ("on",),
        ("1-3",),
    ),
):
    U = M.compared(pd.read_parquet(path))
    sections = sorted(U["code"].unique())
    W = M.weights(len(sections))
    F = M.fit(U, arms=arms, sections=sections, W=W)
    # the rate at listed institutions of ranks 1-3 in every resample
    top = U[(U["unit"] == "on") & (U["band"] == "1-3")].groupby("code")["hit"].agg(["sum", "size"])
    top = top.reindex(sections, fill_value=0).to_numpy(float)
    listed_rate = (W @ top[:, 0]) / (W @ top[:, 1])
    for r in lines(test, U, F, bands=bands):
        head = {
            "test": test,
            "applications": r["applications"],
            "study sections": r["study_sections"],
            "ranks": r["band"],
        }
        for group, k in (("listed", "listed"), ("off-roster", "off_roster")):
            rows.append(
                {
                    "panel": "",
                    **head,
                    "group": group,
                    "with a co-PI": r[f"{k}_hits"],
                    "institutions": r[f"{k}_n"],
                    "value": r[f"{k}_per_1000"],
                    "lo": r[f"{k}_lo"],
                    "hi": r[f"{k}_hi"],
                    "unit": "per 1,000 institutions",
                    "interval": "Wilson 95%",
                }
            )
        e = [r[k] for k in ("excess_per_1000_institutions", "institutions_lo", "institutions_hi")]
        resampled = "2,000 resamples of study sections"
        shown = [(e, "per 1,000 institutions", resampled)]
        if panel == "c":  # the difference and the listed rate come from the same resample
            assert r["band"] == "1-3" and (listed_rate > 0).all()
            rel = 100 * F["bb"][:, F["names"].index("on:1-3")] / listed_rate
            pct = [100 / r["listed_per_1000"] * e[0], *np.percentile(rel, [2.5, 97.5])]
            shown.append((pct, "% of the listed rate", f"{resampled}, listed rate from each"))
        for values, unit, interval in shown:
            rows.append(
                {
                    "panel": panel,
                    **head,
                    "group": "listed minus off-roster, adjusted",
                    **dict(zip(("value", "lo", "hi"), values, strict=True)),
                    "unit": unit,
                    "interval": interval,
                }
            )
    if panel != "c":
        i, n = F["names"].index("on:1-3"), F["top_on"][0] / F["apps"]
        d, rate = 1000 * n * F["bb"][:, i], 1000 * F["top_on"][1] / F["apps"]
        upper.append(
            {
                "test": test,
                "applications": F["apps"],
                "excess per 1,000 applications": 1000 * n * F["beta"][i],
                "lo": np.percentile(d, 2.5),
                "hi": np.percentile(d, 97.5),
                "95th percentile": np.percentile(d, 95),
                "listed institutions of ranks 1-3 with a co-PI, per 1,000 applications": rate,
                "95th percentile over that rate, %": 100 * np.percentile(d, 95) / rate,
            }
        )
R, B = pd.DataFrame(rows), pd.DataFrame(upper)
R.to_csv(RESULTS / "fig4.csv", index=False)
B.to_csv(RESULTS / "upper_bound.csv", index=False)
print(R.round(2).to_string(index=False))
print(B.round(2).T.to_string(header=False))
