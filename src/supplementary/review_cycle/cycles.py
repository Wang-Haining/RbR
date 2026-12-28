"""The review cycle of each NIH application, read from its application number.

    uv run python -I src/supplementary/review_cycle/cycles.py

RePORTER gives no review dates, and the main analysis infers the cycle from the month of the award notice and
the start of the budget period (load_awards() of build/coi_common.py). RePORTER's application number
(APPLICATION_ID) gives a second reading that uses neither date. The numbers rise with time, and those of new
applications cluster three times a year, once for each standard due date (5 February, 5 June and 5 October).

Clusters: the awards reviewed by a study section are counted in bins of 2,500 numbers. A bin is dense when it
holds at least MIN_NEW new applications and they make up at least MIN_SHARE of its awards. Dense bins at most
GAP bins apart form one cluster. The limits were set by hand on these data. They give 39 clusters, which are
taken in order as the due dates from February 2013 to October 2025. The cycle of an application is that of the
last cluster that starts at or below its number, because renewals and resubmissions are due one month after
the new applications of the same cycle. A number below the first cluster stands for an earlier cycle.

NIH does not say when it assigns the numbers. The result is a second estimate of the cycle, not a record of
it. As a check on the dates of the clusters, clusters.csv names the funding announcement that most of their
new applications answered.

Reads the awards and meetings of work/in and work/out/pairs_full.parquet (build/metrics_full.py). Writes
work/out/supplementary/review_cycle/cycles.parquet, with the two cycles of every application of the study (3 x
year + 0, 1 or 2 for due dates in February, June and October), and in results/supplementary/review_cycle/
clusters.csv and agreement.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
import coi_common as cc  # noqa: E402

from paths import IN, OUT, RESULTS  # noqa: E402

BIN, MIN_NEW, MIN_SHARE, GAP = 2500, 35, 0.85, 10
FIRST = 3 * 2013  # the cycle of the first cluster, February 2013
MONTH = ("February", "June", "October")
WORK, TABLES = OUT / "supplementary/review_cycle", RESULTS / "supplementary/review_cycle"

a = pd.read_parquet(IN / "awards.parquet", columns=["appl_id", "project_num", "award_type", "foa"])
a = a.drop_duplicates("project_num")
amended = a["project_num"].str.contains(r"-\d+A\d", regex=True)
a["new"] = (a["award_type"].astype(str).str[0] != "2") & ~amended
a["bin"] = a["appl_id"] // BIN
count = a.groupby("bin")["new"].agg(["sum", "size"])
clusters: list = []
for b in count.index[(count["sum"] >= MIN_NEW) & (count["sum"] >= MIN_SHARE * count["size"])]:
    if clusters and b - clusters[-1][1] <= GAP:
        clusters[-1][1] = b
    else:
        clusters.append([b, b])
rows = []
for t, (lo, hi) in enumerate(clusters, FIRST):
    foa = a.loc[a["new"] & a["bin"].between(lo, hi), "foa"].fillna("none given")
    rows.append(
        {
            "due_date": f"{MONTH[t % 3]} {t // 3}",
            "first_number": lo * BIN,
            "last_number": (hi + 1) * BIN - 1,
            "new_applications": len(foa),
            "most_frequent_announcement": foa.mode()[0],
            "share_%": round(100 * (foa == foa.mode()[0]).mean(), 1),
        }
    )
C = pd.DataFrame(rows)
a["by_number"] = FIRST - 1 + C["first_number"].searchsorted(a["appl_id"], side="right")

d = cc.load_awards(cc.load_ror(), cc.load_meetings())
d["by_dates"] = 3 * d["cyc_year"] + d["cyc"].map({2: 0, 6: 1, 10: 2})
# the applications of the study, as in build/strategic_full.py
P = pd.read_parquet(OUT / "pairs_full.parquet", columns=["project_num", "pi_is_reviewer", "temp"])
d = d[d["project_num"].isin(P["project_num"])]
d = d[~d["project_num"].isin(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])]
d = d[~(d["mdate"] >= pd.to_datetime(d["budget_start"]))]
D = d[["project_num", "by_dates"]].merge(a[["project_num", "by_number"]], on="project_num", validate="1:1")

gap = D["by_dates"] - D["by_number"]
label = [
    "two or more cycles earlier",
    "one cycle earlier",
    "the same cycle",
    "one cycle later",
    "two or more cycles later",
]
n = np.bincount(gap.clip(-2, 2) + 2, minlength=5)
G = pd.DataFrame({"cycle_by_award_dates": label, "applications": n, "share_%": (100 * n / len(D)).round(1)})
G.loc[len(G)] = ["all applications", len(D), 100.0]

for folder in (WORK, TABLES):
    folder.mkdir(parents=True, exist_ok=True)
D.to_parquet(WORK / "cycles.parquet", index=False)
C.to_csv(TABLES / "clusters.csv", index=False)
G.to_csv(TABLES / "agreement.csv", index=False)
print(C.to_string(index=False))
print(G.to_string(index=False))
