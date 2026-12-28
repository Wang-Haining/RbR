"""Balance of listed and off-roster institutions of ranks 1 to 3 in both tests, on ten measures dated before the due date, and both tests
with those measures added to the model.

    uv run python -I src/use_exante/balance.py

Writes balance.csv and balance_adjusted.csv to results/nih/use_exante/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines, show  # noqa: E402
from shared import KEEP_IN, RESULTS, UN, M  # noqa: E402

KEY = ["project_num", "cid"]
r = pd.read_parquet(KEEP_IN / "unit_records.parquet").drop_duplicates([*KEY, "um"])
p = pd.read_parquet(UN["UNITS"] / "pairs_prior.parquet")
print("earlier ties:", p.columns.tolist(), len(p))
tie = p[[*KEY, "prior_tie_due"]].drop_duplicates(KEY)
VARS = [
    ("size", "PIs with an award at the unit, three fiscal years (log)"),
    ("awards", "Award records at the unit, three fiscal years (log)"),
    ("section_pis", "PIs at the unit funded through the same study section, five years (log)"),
    ("section_any", "Any such PI"),
    ("fit", "Fit of the highest-fit reviewer"),
    ("rank", "Rank of the highest-fit reviewer"),
    ("papers", "Papers of the highest-fit reviewer, five years (log)"),
    ("earlier_tie", "Contact PI has an earlier paper with an NIH-funded PI there"),
    ("joint", "The two institutions shared an NIH award in the last five years"),
    ("same_state", "Same state as the applicant institution"),
]
rows, est = [], []
for test, f in (("By attendance", "main"), ("By earlier rosters", "due")):
    U = M.compared(pd.read_parquet(UN["UNITS"] / f"{f}.parquet"))
    n = len(U)
    U = U.merge(r, on=[*KEY, "um"], how="left", validate="many_to_one").merge(
        tie, on=KEY, how="left", validate="many_to_one"
    )
    assert len(U) == n and U["awards_3y"].notna().all()
    miss = U["prior_tie_due"].isna()
    print(
        test,
        "units",
        n,
        "| without an earlier-tie record",
        int(miss.sum()),
        "| in the top band",
        int((miss & (U["band"] == "1-3")).sum()),
    )
    U = U.assign(
        size=np.log1p(U["inst_size"]),
        awards=np.log1p(U["awards_3y"]),
        section_pis=np.log1p(U["section_pis_unit"]),
        section_any=U["section_pis_unit"] > 0,
        fit=U["sim"],
        rank=U["rank_eq"],
        papers=np.log1p(U["n_prof"]),
        earlier_tie=U["prior_tie_due"].astype("boolean"),
        joint=U["joint_awards"] > 0,
    )
    top = U[U["band"] == "1-3"]
    on, off = top[top["unit"] == "on"], top[top["unit"] == "off"]
    secs = sorted(U["code"].unique())
    W = M.weights(len(secs))
    arms = ("on", "unseen") if f == "main" else ("on",)
    for v, label in VARS:
        x, y = on[v].astype(float), off[v].astype(float)
        sd = np.sqrt((x.var() + y.var()) / 2)
        q = {
            "test": test,
            "measure": label,
            "listed_mean": x.mean(),
            "off_roster_mean": y.mean(),
            "standardized_difference": (x.mean() - y.mean()) / sd,
        }
        d = U[U[v].notna()].assign(hit=lambda z: z[v].astype(float))  # noqa: B023
        for name, covs in (("within_applications", ()), ("left_after_model_terms", ("size5", "pf5"))):
            F = M.fit(d, arms=arms, covs=covs, sections=secs, W=W)
            i = F["names"].index("on:1-3")
            lo, hi = np.percentile(F["bb"][:, i], [2.5, 97.5])
            q |= {name: F["beta"][i] / sd, f"{name}_lo": lo / sd, f"{name}_hi": hi / sd}
        rows.append(q)
    X = U.copy()
    ok = X["earlier_tie"].notna().all()
    for v, _ in VARS:
        z = X[v].astype("Float64").astype(float)
        X[f"z_{v}"] = z.fillna(z.mean())
    extra = tuple(f"z_{v}" for v, _ in VARS)
    print("all earlier ties known", ok)
    est += lines(f"{test}: no measure added", U, M.fit(U, arms=arms)) + lines(
        f"{test}: these ten measures added", X, M.fit(X, arms=arms, extra=extra)
    )
R, E = pd.DataFrame(rows), pd.DataFrame(est)
R.to_csv(RESULTS / "balance.csv", index=False)
E.to_csv(RESULTS / "balance_adjusted.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 75)
t = R.pivot(
    index="measure",
    columns="test",
    values=["listed_mean", "off_roster_mean", "within_applications", "left_after_model_terms"],
).reindex([b for _, b in VARS])
print(t.round(3).to_string())
print(
    R[["test", "measure", "left_after_model_terms", "left_after_model_terms_lo", "left_after_model_terms_hi"]]
    .round(3)
    .to_string(index=False)
)
show(E, ("1-3", "4-10", "11+"))
