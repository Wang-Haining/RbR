"""The change in recruitment by the rank of the reviewer behind the seat.

The fit of this reviewer and of the listed reviewers is computed at every due date of the window, before the seat as well as after it, from the
papers of the five years before the due date (cluster/c5_rosters.py events). The reviewer is ranked among the section's standing reviewers listed at
that due date (at least five with a fit). Changes and weights are formed again within each band. Writes seat_rank.csv."""

# ruff: noqa: B905, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seat_lib import *

S = pd.concat(
    [pd.read_parquet(f) for f in sorted((TABLES / "c5_events").glob("members_*.parquet"))], ignore_index=True
)
P = pd.read_parquet(TABLES / "seat_people.parquet")[["ev", "person"]]
W0 = windows()
W0["project_num"] = A["project_num"].to_numpy()[W0["row"]]
v = (
    W0[["ev", "row", "project_num"]]
    .merge(P, on="ev")
    .merge(S[S["event"]][["project_num", "person", "sim"]], on=["project_num", "person"], how="left")
)
found = v["sim"].notna().mean()
best = v.sort_values("sim", ascending=False, na_position="last").drop_duplicates(["ev", "row"])
pool = {
    k: np.sort(x)
    for k, x in S[S["listed"] & S["sim"].notna()]
    .groupby("project_num")["sim"]
    .agg(lambda s: s.to_numpy())
    .items()
}
lst = set(zip(S.loc[S["listed"], "project_num"], S.loc[S["listed"], "person"]))
rank = np.full(len(best), np.nan)
for n, (pn, x) in enumerate(zip(best["project_num"], best["sim"])):
    q = pool.get(pn)
    if q is None or len(q) < 5 or np.isnan(x):
        continue
    rank[n] = 1 + len(q) - np.searchsorted(q, x, side="right")
best["band"] = np.where(
    np.isnan(rank), "no fit", np.where(rank <= 3, "1-3", np.where(rank <= 10, "4-10", "11+"))
)
W0 = W0.merge(best[["ev", "row", "band"]], on=["ev", "row"], how="left")
W0["band"] = W0["band"].fillna("no fit")
print("rows", len(W0), "| member scored", round(float(found), 3))
print(W0.groupby(["side", "band"]).size().unstack().to_string())
hits, others = matrix(co_pis()), matrix(co_pis(True))
res = []
ids = sorted(E["g"].unique())
WT = weights(len(ids))
for name, Y in (
    ("co-PI at the institution", hits),
    ("co-PI at the institution, not a member of the section", others),
):
    x = counts(W0, Y).merge(META[["kind"]], left_on="ev", right_index=True)
    for kind in ("entry", "exit"):
        z = x[x["kind"] == kind]
        keep = {}
        for lab, b in (
            ("member among the three best fits", ["1-3"]),
            ("ranks 4-10", ["4-10"]),
            ("ranks 11+", ["11+"]),
            ("all other ranks", ["4-10", "11+"]),
        ):
            R = per_event(z[z["band"].isin(b)])
            res.append(row(R, change=kind, outcome=name, sample=lab))
            keep[lab] = boot(R, ids=ids, W=WT)
        d = [keep["member among the three best fits"][q] - keep["all other ranks"][q] for q in (0, 1)]
        res.append(
            {
                "change": kind,
                "outcome": name,
                "sample": "three best fits minus all other ranks",
                "difference": 1000 * d[0],
                "lo": 1000 * interval(d[1])[0],
                "hi": 1000 * interval(d[1])[1],
            }
        )
        keep_all = keep if kind == "entry" else (keep_all, keep)
    for lab in ("member among the three best fits", "all other ranks"):
        d = [(keep_all[0][lab][q] - keep_all[1][lab][q]) / 2 for q in (0, 1)]
        res.append(
            {
                "change": "entry and exit, (gain - loss) / 2",
                "outcome": name,
                "sample": lab,
                "difference": 1000 * d[0],
                "lo": 1000 * interval(d[1])[0],
                "hi": 1000 * interval(d[1])[1],
            }
        )
    top, rest = "member among the three best fits", "all other ranks"
    d = [
        ((keep_all[0][top][q] - keep_all[1][top][q]) - (keep_all[0][rest][q] - keep_all[1][rest][q])) / 2
        for q in (0, 1)
    ]
    res.append(
        {
            "change": "entry and exit, (gain - loss) / 2",
            "outcome": name,
            "sample": "three best fits minus all other ranks",
            "difference": 1000 * d[0],
            "lo": 1000 * interval(d[1])[0],
            "hi": 1000 * interval(d[1])[1],
        }
    )
R = pd.DataFrame(res)
R.to_csv(RESULTS / "seat_rank.csv", index=False)
print(
    R[
        [
            "change",
            "outcome",
            "sample",
            "events",
            "applications_before",
            "with_outcome_before",
            "applications_after",
            "with_outcome_after",
            "rate_before",
            "rate_after",
            "comparison_before",
            "comparison_after",
            "difference",
            "lo",
            "hi",
            "two_way_lo",
            "two_way_hi",
        ]
    ]
    .assign(outcome=R["outcome"].str[24:44])
    .round(2)
    .to_string()
)
