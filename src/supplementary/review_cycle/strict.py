"""A stricter reading of the review cycle: the application number also has to lie within a cluster of its own kind.

    uv run python -I src/supplementary/review_cycle/strict.py        # after cycles.py and use_exante/units.py

cycles.py reads the cycle of an application from the clusters of new applications: that of the last cluster that starts at or below its number.
Here renewals and resubmissions, due a month later, have clusters of their own, and three readings are kept:

rule      from the award dates, as load_awards() of build/coi_common.py
num       the cluster of the application's own kind that holds its number; none when the number lies outside every such cluster
interval  the interval between the starts of two clusters of new applications that holds the number

An application meets the stricter criterion when the two cycles of cycles.py agree and these three agree too. A cluster is a run of dense bins of
2,500 numbers (at least 35 awards of one kind and 85% of the bin) at most six bins apart, with at least 100 awards; the first complete pair is
that of February 2013.

Writes work/out/supplementary/review_cycle/strict.parquet and results/supplementary/review_cycle/strict.csv, with the difference between listed
institutions whose highest-fit reviewer did not sit at the meeting and those whose reviewer did (as in use_exante/estimates.py) on these
applications. The other estimates on them are rows of use_exante/items.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "use_exante")]
import model as M  # noqa: E402

from paths import IN, OUT, RESULTS  # noqa: E402

BIN, FIRST, MONTH = 2500, 3 * 2013, {2: 0, 6: 1, 10: 2}
START = {
    False: 8_610_000,
    True: 8_627_500,
}  # the first complete pair of clusters: new applications; renewals and resubmissions
SMALL = 8_747_500  # a cluster of fewer than 100 awards that is kept: the due date it stands for has no other
WORK = OUT / "supplementary/review_cycle"

a = pd.read_parquet(
    IN / "awards.parquet", columns=["appl_id", "project_num", "award_type", "notice", "budget_start"]
)
a = a.drop_duplicates("project_num")
notice, start = pd.to_datetime(a["notice"]), pd.to_datetime(a["budget_start"])
m, y, s = notice.dt.month, notice.dt.year, start.dt.month
a["cyc"], a["year"] = 0, 0
for when, cyc, year in (
    (m.isin([10, 11, 12]), 2, y),
    (m.isin([1, 2, 3]) & s.between(4, 9), 6, y - 1),
    (m.isin([1, 2, 3]) & ~s.between(4, 9), 2, y - 1),
    (m.isin([4, 5]), 6, y - 1),
    ((m == 6) & (s >= 7), 10, y - 1),
    ((m == 6) & (s < 7), 6, y - 1),
    (m.isin([7, 8, 9]), 10, y - 1),
):
    a.loc[when, "cyc"], a.loc[when, "year"] = cyc, year[when]
a["rule"] = (
    (a["year"].astype(float) * 3 + a["cyc"].map(MONTH)).where(a["cyc"] > 0).astype("Float64").astype("Int64")
)
a["late"] = (a["award_type"].astype(str).str[0] == "2") | a["project_num"].str.contains(
    r"-\d+A\d", regex=True
)
a["bin"] = a["appl_id"] // BIN
g = a.groupby(["bin", "late"]).size().unstack(fill_value=0)
g = g.reindex(range(g.index.min(), g.index.max() + 1), fill_value=0)


def clusters(late: bool) -> list:
    runs = []
    for b in g.index[(g[late] >= 35) & (g[late] / g.sum(axis=1).clip(lower=1) >= 0.85)]:
        if runs and b - runs[-1][1] <= 6:
            runs[-1][1] = b
        else:
            runs.append([b, b])
    big = [(lo, hi) for lo, hi in runs if g.loc[lo:hi, late].sum() >= 100 or lo * BIN == SMALL]
    return [(lo, hi) for lo, hi in big if lo >= START[late] // BIN]


num, begin = np.full(len(a), np.nan), []
for late in (False, True):
    for t, (lo, hi) in enumerate(clusters(late), FIRST):
        num[((a["late"] == late) & a["bin"].between(lo, hi)).to_numpy()] = t
        if not late:
            begin.append((lo * BIN, t))
a["num"] = pd.array(num, dtype="Int64")
edge, cycle = (np.array(x) for x in zip(*sorted(begin), strict=True))
j = np.searchsorted(edge, a["appl_id"].to_numpy(), side="right") - 1
a["interval"] = pd.array(np.where(j >= 0, cycle[np.clip(j, 0, None)], -1), dtype="Int64")
a.loc[a["interval"] == -1, "interval"] = pd.NA
a[["project_num", "rule", "num", "interval"]].to_parquet(WORK / "strict.parquet", index=False)

# ---- the listed institutions by attendance, on the applications that meet the stricter criterion
c = pd.read_parquet(WORK / "cycles.parquet").merge(
    a[["project_num", "rule", "num", "interval"]], on="project_num", how="left"
)
ok = (c["by_dates"] == c["by_number"]) & (c["rule"] == c["num"]) & (c["num"] == c["interval"])
ids = set(c.loc[ok.fillna(False).astype(bool), "project_num"])
due = pd.read_parquet(OUT / "use_exante" / "due.parquet")
SAT, NOT = "sat at the meeting", "did not sit"
due = due.assign(
    unit=np.where(due["unit"] == "off", "off", np.where(due["best_where"] == "standing", SAT, NOT))
)
D = M.compared(due[due["project_num"].isin(ids)])
F = M.fit(D, arms=(SAT, NOT), listed=(SAT, NOT))
i, k = (F["names"].index(f"{x}:1-3") for x in (NOT, SAT))
u = M.summary(F["beta"][i] - F["beta"][k], F["bb"][:, i] - F["bb"][:, k])
T = pd.DataFrame(
    [
        {"quantity": "applications that meet the stricter criterion", "applications": len(ids)},
        {
            "quantity": "listed institutions, reviewer did not sit minus sat, per 1,000 institutions",
            "applications": F["apps"],
            **u,
        },
    ]
)
T.to_csv(RESULTS / "supplementary/review_cycle/strict.csv", index=False)
print(T.round(2).to_string(index=False))
