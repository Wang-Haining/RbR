"""Recruitment from an institution before and after it gains (or loses) its standing seat on a study section.

For every change, the institution's rate after minus before, less the same difference at its matched institutions on the same section. Rounds
are weighted by eligible applications, changes by n0 n1 / (n0 + n1). Rates per 1,000 pairs of application and institution. Intervals: 2,000
resamples of review groups (lo, hi) and of study sections (section_lo, section_hi), and t intervals with two-way clustering by review group and
institution (two_way_lo, two_way_hi).

    outcomes  a co-PI at the institution; the same without co-PIs who ever held a standing seat on that section; for scale, ordinary collaboration: a
              paper of the contact PI with the institution in the year before the due date
Writes seat_estimates.csv, seat_rounds.csv and tables/seat_rows_<n>.parquet, one per outcome."""

# ruff: noqa: F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seat_lib import *

W0 = windows()
hits, others = matrix(co_pis()), matrix(co_pis(True))
j = pd.read_parquet(TABLES / "pi_first.parquet", columns=["pi_id", "cid", "d"])
j = j[j["cid"].isin(IX) & j["pi_id"].isin(set(A["pi_id"]))].drop_duplicates()
j["d"] = day(j["d"])
m = A[["project_num", "pi_id", "d"]].rename(columns={"d": "T"}).merge(j, on="pi_id")
t, d = m["T"].to_numpy().astype("datetime64[D]"), m["d"].to_numpy().astype("datetime64[D]")
papers = matrix(m[(d < t) & (d >= t - Y1)][["project_num", "cid"]].drop_duplicates())
X = {
    "co-PI at the institution": counts(W0, hits),
    "co-PI at the institution, not a member of the section": counts(W0, others),
    "paper of the contact PI with the institution in the year before": counts(W0, papers),
}
out_co = A["ext"].map(len).to_numpy() > 0
res = []
for name, x in X.items():
    x = x.merge(META, left_on="ev", right_index=True)
    x.to_parquet(TABLES / f"seat_rows_{list(X).index(name)}.parquet", index=False)
    for kind in ("entry", "exit"):
        z = x[x["kind"] == kind]
        S = {"all events": z}
        if not name.startswith("paper"):
            S |= {
                "no other role in the window": z[z["clean_role"]],
                "three rounds before and six after": z[(z["r_pre"] >= 3) & (z["r_post"] >= 6)],
                "without members who moved": z[~z["moved"]],
                "applications with an outside co-PI": z[out_co[z["row"].to_numpy()]],
            }
        for s, v in S.items():
            res.append(row(per_event(v), change=kind, outcome=name, sample=s))
    ids = sorted(E["g"].unique())
    W = weights(len(ids))
    p = {k: boot(per_event(x[x["kind"] == k]), ids=ids, W=W) for k in ("entry", "exit")}
    v = [(p["entry"][q] - p["exit"][q]) / 2 for q in (0, 1)]
    res.append(
        {
            "change": "entry and exit, (gain - loss) / 2",
            "outcome": name,
            "sample": "all events",
            "events": len(E),
            "difference": 1000 * v[0],
            "lo": 1000 * interval(v[1])[0],
            "hi": 1000 * interval(v[1])[1],
        }
    )
R = pd.DataFrame(res)
R.to_csv(RESULTS / "seat_estimates.csv", index=False)
print(
    R[
        [
            "change",
            "outcome",
            "sample",
            "events",
            "with_outcome_before",
            "with_outcome_after",
            "rate_before",
            "rate_after",
            "comparison_before",
            "comparison_after",
            "difference",
            "lo",
            "hi",
            "section_lo",
            "section_hi",
            "two_way_lo",
            "two_way_hi",
        ]
    ]
    .assign(outcome=R["outcome"].str[:52])
    .round(2)
    .to_string()
)

out = []
ids = sorted(E["g"].unique())
W = weights(len(ids))
dd = pd.Series(A["d"].to_numpy())
for name, x in X.items():
    x = x.merge(META[["kind", "g"]], left_on="ev", right_index=True)
    k = (
        x.groupby(["kind", "g", "ev", "round", "side", x["row"].map(dd)])[["t", "y", "c", "cy"]]
        .sum()
        .reset_index()
    )
    k["x"] = np.where(k["c"] > 0, k["t"] * k["cy"] / k["c"].clip(lower=1), 0.0)
    k["cg"] = pd.Categorical(k["g"], categories=ids).codes
    for kind in ("entry", "exit"):
        Z = k[k["kind"] == kind]
        for r_, z in Z.groupby("round"):
            if z["t"].sum() < 5000:
                continue
            a, b, n = (np.bincount(z["cg"], weights=z[c], minlength=len(ids)) for c in ("y", "x", "t"))
            g = (W @ (a - b)) / (W @ n)
            out.append(
                {
                    "change": kind,
                    "outcome": name,
                    "round": int(r_),
                    "side": z["side"].mode().iloc[0],
                    "events": z["ev"].nunique(),
                    "applications": int(z["t"].sum()),
                    "with_outcome": int(z["y"].sum()),
                    "rate": 1000 * a.sum() / n.sum(),
                    "comparison_rate": 1000 * b.sum() / n.sum(),
                    "difference": 1000 * (a - b).sum() / n.sum(),
                    "lo": 1000 * interval(g)[0],
                    "hi": 1000 * interval(g)[1],
                }
            )
        pre = Z[Z["side"] == "before"]
        cut = pre["round"].median()
        h = []
        for z in (pre[pre["round"] > cut], pre[pre["round"] <= cut]):
            a, n = (
                np.bincount(z["cg"], weights=z["y"] - z["x"], minlength=len(ids)),
                np.bincount(z["cg"], weights=z["t"], minlength=len(ids)),
            )
            h.append((a.sum() / n.sum(), (W @ a) / (W @ n)))
        dv = [h[0][q] - h[1][q] for q in (0, 1)]
        out.append(
            {
                "change": kind,
                "outcome": name,
                "side": "before the change, later minus earlier rounds",
                "difference": 1000 * dv[0],
                "lo": 1000 * interval(dv[1])[0],
                "hi": 1000 * interval(dv[1])[1],
            }
        )
Q = pd.DataFrame(out)
Q.to_csv(RESULTS / "seat_rounds.csv", index=False)
print(Q[Q["round"].isna()].round(2).to_string())
