"""The two tests of recruitment side by side: bands of fit, both scales, the same applications, review cycles, ties and covariates.

    uv run python -I src/use_exante/bands.py

Writes bands.csv, differences.csv (the same applications and resamples), band_contrast.csv (ranks 1 to 3 minus ranks 11 and below),
covariates.csv and resamples.csv (10,000 resamples) to results/nih/use_exante/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from covariates import table  # noqa: E402
from layout import difference, lines, show  # noqa: E402
from shared import RESULTS, UN, WORK, M  # noqa: E402

main = M.compared(pd.read_parquet(UN["UNITS"] / "main.parquet"))
T = UN["load"]()
due = table(T)
S = pd.read_csv(UN["UNITS"] / "estimates.csv").set_index("key")  # as estimates.py wrote it
rows, diff = [], []

# ---- the two tests
F, G = M.fit(main), M.fit(due, arms=("on",))
rows += lines("By attendance", main, F) + lines("By earlier rosters", due, G)
for r, k in ((rows[0], "main"), (rows[3], "roster before the due date")):
    s = S.loc[k]
    got = [
        r[c]
        for c in (
            "excess_per_1000_institutions",
            "institutions_lo",
            "institutions_hi",
            "excess_per_1000_applications",
            "applications_lo",
            "applications_hi",
        )
    ]
    want = [
        s[c]
        for c in (
            "per_1000_institutions",
            "institutions_lo",
            "institutions_hi",
            "per_1000_applications",
            "applications_lo",
            "applications_hi",
        )
    ]
    assert np.allclose(got, want, rtol=0, atol=1e-9), (k, got, want)

# ---- the same applications, the same resamples
both = set(main["project_num"]) & set(due["project_num"])
a, b = main[main["project_num"].isin(both)], due[due["project_num"].isin(both)]
secs = sorted(set(a["code"]) | set(b["code"]))
W = M.weights(len(secs))
Fa, Fb = M.fit(a, sections=secs, W=W), M.fit(b, arms=("on",), sections=secs, W=W)
la, lb = (
    lines("By attendance, applications in both", a, Fa),
    lines("By earlier rosters, applications in both", b, Fb),
)
rows += la + lb
for x, y in zip(la, lb, strict=True):
    diff.append(
        difference(
            "By earlier rosters minus by attendance, applications in both",
            Fa,
            x["listed_per_application"],
            Fb,
            y["listed_per_application"],
            x["band"],
        )
    )
s = S.loc["both tests: difference"]
assert np.allclose(
    [diff[0][c] for c in ("excess_per_1000_applications", "applications_lo", "applications_hi")],
    [s[c] for c in ("per_1000_applications", "applications_lo", "applications_hi")],
    atol=1e-9,
)

# ---- review cycles
C = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "cycles.parquet")
N = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "strict.parquet")
C = C.merge(N, on="project_num", how="left")
same = C["by_dates"] == C["by_number"]
strict = same & (C["rule"] == C["num"]) & (C["num"] == C["interval"])
for name, keep in (
    ("Same review cycle by dates and by application number", same),
    ("Stricter agreement of the review cycle", strict),
):
    ids = set(C.loc[keep, "project_num"])
    for t, D, arms in (("By attendance", main, ("on", "unseen")), ("By earlier rosters", due, ("on",))):
        d = D[D["project_num"].isin(ids)]
        rows += lines(f"{t}: {name.lower()}", d, M.fit(d, arms=arms))

# ---- ties: the contact PI's only; an earlier tie as a covariate
T2 = dict(T)
V = T["members_due"].copy()
V["co_else"], V["name_else"], V["g_else"] = V["co_contact"], V["name_contact"], V["g_contact"]
T2["members_due"] = V
UN["KNOWN"] = ("on_latest", "tenure", "seats_1y", "meetings_1y")
c = M.compared(UN["due_units"](T2))
rows += lines("By earlier rosters: ties of the contact PI only", c, M.fit(c, arms=("on",)))
rows += lines(
    "By earlier rosters: earlier tie of the contact PI added",
    due,
    M.fit(due, arms=("on",), extra=("earlier_tie",)),
)
s = S.loc["roster before the due date, prior tie"]
assert abs(rows[-3]["excess_per_1000_institutions"] - s["per_1000_institutions"]) < 1e-9

# ---- all balance covariates at once
z = due.assign(fit=due["fit"].fillna(due["fit"].mean()), rank=np.log(due["rank"].fillna(1.0)))
X = (
    "size",
    "awards",
    "section_pis",
    "section_any",
    "fit",
    "rank",
    "papers",
    "earlier_tie",
    "joint",
    "same_state",
    "award_there",
    "award_elsewhere",
)
H = M.fit(z, arms=("on",), extra=X)
rows += lines("By earlier rosters: all balance measures added", due, H)
coef = pd.DataFrame([{"covariate": v} | M.per_unit(H, v) for v in X])
coef.to_csv(RESULTS / "covariates.csv", index=False)

# ---- is the excess particular to the highest-fit reviewers? ranks 1 to 3 minus ranks 11 and below, same resamples
con = []
for name, f_ in (
    ("By attendance", F),
    ("By earlier rosters", G),
    ("By earlier rosters: all balance measures added", H),
):
    i, j = f_["names"].index("on:1-3"), f_["names"].index("on:11+")
    con.append(
        {"analysis": name, "contrast": "ranks 1-3 minus ranks 11+"}
        | M.summary(f_["beta"][i] - f_["beta"][j], f_["bb"][:, i] - f_["bb"][:, j])
    )
pd.DataFrame(con).to_csv(RESULTS / "band_contrast.csv", index=False)
print(pd.DataFrame(con).round(2).to_string(index=False))

# ---- how stable the limits are: 10,000 resamples, and five blocks of 2,000
secs = sorted(due["code"].unique())
W = M.weights(len(secs), 10000)
G10 = M.fit(due, arms=("on",), sections=secs, W=W)
res = []
m = len(due[(due["unit"] == "on") & (due["band"] == "1-3")]) / G10["apps"]
for name, k in [("2,000 resamples (stored)", None), ("10,000 resamples", slice(None))] + [
    (f"block {i + 1} of 2,000", slice(2000 * i, 2000 * (i + 1))) for i in range(5)
]:
    f_ = G if k is None else G10
    i = f_["names"].index("on:1-3")
    d = f_["bb"][:, i] if k is None else f_["bb"][k, i]
    u = M.summary(f_["beta"][i], d)
    res.append(
        {
            "resamples": name,
            "per_1000_institutions": u["estimate"],
            "lo": u["lo"],
            "hi": u["hi"],
            "per_1000_applications": u["estimate"] * m,
            "applications_lo": u["lo"] * m,
            "applications_hi": u["hi"] * m,
            "share_at_or_below_zero": float((d <= 0).mean()),
            "standard_error": 1000 * float(d.std(ddof=1)),
        }
    )
Z = pd.DataFrame(res)
Z.to_csv(RESULTS / "resamples.csv", index=False)
R, Q = pd.DataFrame(rows), pd.DataFrame(diff)
R.to_csv(RESULTS / "bands.csv", index=False)
Q.to_csv(RESULTS / "differences.csv", index=False)
show(R, ("1-3", "4-10", "11+"))
print(Q.round(3).to_string(index=False))
print(Z.round(3).to_string(index=False))
print(coef.round(2).to_string(index=False))
