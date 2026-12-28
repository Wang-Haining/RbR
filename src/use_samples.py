"""Samples that follow from the unit table of the NIH use test on funded applications with or without a co-PI
at another institution (meetings to the last of the study): the compared applications by meeting year, and the
sample of the timing check (compared and reviewed before 2025, whose year after the meeting the paper data
cover).

    uv run python -I src/use_samples.py

Reads work/out/open/strategic_B_all_past/units.parquet and work/out/collab_timing/counts.parquet (meeting
dates). Writes work/out/open/strategic_B_all_past/derived/compared_by_year.csv and
work/out/collab_timing/paper_sample.csv, which collab_timing_fit.py reads."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT as W  # noqa: E402
from paths import OUT_PAST  # noqa: E402

U = pd.read_parquet(OUT_PAST / "strategic_B_all_past/units.parquet", columns=["project_num", "unit"])
both = sorted(set(U[U.unit == "on"].project_num) & set(U[U.unit == "off"].project_num))
c = (
    pd.read_parquet(W / "collab_timing/counts.parquet", columns=["project_num", "mdate"])
    .drop_duplicates("project_num")
    .set_index("project_num")["mdate"]
)
assert c.reindex(both).notna().all(), "a compared application has no meeting date"
y = c[both].dt.year.value_counts().sort_index().rename_axis("meeting_year").rename("compared_applications")
(OUT_PAST / "strategic_B_all_past/derived").mkdir(exist_ok=True)
y.to_csv(OUT_PAST / "strategic_B_all_past/derived/compared_by_year.csv")
pre = [p for p in both if c[p] < pd.Timestamp("2025-01-01")]
pd.DataFrame({"project_num": pre}).to_csv(W / "collab_timing/paper_sample.csv", index=False)
print(len(both), "compared;", len(pre), "reviewed before 2025")
