"""Both tests with high-confidence co-PI institution labels only, and on the applications compared under both sets of labels.

    uv run python -I src/use_exante/labels.py        # after members_by_label.py for both sets

The labels of the main analysis must give the stored units of both tests, and the high-confidence labels the estimate that
build/strategic_full.py gives with COPI=A. Writes results/nih/use_exante/labels.csv."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import RESULTS, UN, WORK, M, equal  # noqa: E402

F = WORK / "out" / "use_exante"
STORE = UN["MEMBERS"]
H = pd.read_parquet(STORE / "history.parquet")


def tables(label: str) -> dict:
    d = F / f"members_{label}"
    V = pd.read_parquet(d / "members_due.parquet")
    h = V[["project_num", "person"]].merge(H, on=["project_num", "person"], how="left", indicator=True)
    miss = int((h["_merge"] == "left_only").sum())
    h.drop(columns="_merge").to_parquet(d / "history.parquet", index=False)
    UN["MEMBERS"] = d
    try:
        T = UN["load"]()
    finally:
        UN["MEMBERS"] = STORE
    print(
        f"set {label}: applications {len(T['apps'])}, with an outside co-PI {int(T['apps']['outside'].sum())} | members before the due date {len(V)}, without a seat history {miss}"
    )
    return T


TB, TA = tables("B"), tables("A")
stored = {k: pd.read_parquet(UN["UNITS"] / f"{k}.parquet") for k in ("main", "due")}
UB, UA = UN["due_units"](TB), UN["due_units"](TA)
MB, MA = UN["main_units"](TB), UN["main_units"](TA)
for k, x in (("due", UB), ("main", MB)):
    c = [
        q for q in x.columns if q in stored[k].columns and q != "seq"
    ]  # seq numbers the applications visited, here only those with an outside co-PI
    bad = equal(x[c], stored[k][c])
    if "sim" in bad:  # scores of the same papers, rounded differently by the matrix product
        assert (
            np.nanmax(np.abs(x["sim"].to_numpy() - stored[k]["sim"].to_numpy())) < 1e-6
            and (x["sim"].isna() == stored[k]["sim"].isna()).all()
        )
        print("fit scores of", k, "that differ in the last digits:", bad.pop("sim"))
    print("columns of", k, "that differ from the stored units:", bad or "none")
    assert not bad, k
print("set B gives the stored units of both tests")


def row(test: str, label: str, D: pd.DataFrame, arms: tuple) -> dict:
    X = M.fit(D, arms=arms)
    i = X["names"].index("on:1-3")
    m = X["top_on"][0] / X["apps"]
    u = M.per_unit(X, "on:1-3")
    t, o = X["top_on"], X["top_off"]
    return {
        "test": test,
        "labels": label,
        "applications": X["apps"],
        "study_sections": X["nsec"],
        "pairs": len(D),
        "listed": f"{t[1]}/{t[0]}",
        "off_roster": f"{o[1]}/{o[0]}",
        "listed_per_application": m,
        "per_1000_institutions": u["estimate"],
        "lo": u["lo"],
        "hi": u["hi"],
        "per_1000_applications": u["estimate"] * m,
        "lo_app": u["lo"] * m,
        "hi_app": u["hi"] * m,
        "upper95_one_sided_app": 1000 * float(np.percentile(X["bb"][:, i], 95)) * m,
    }


rows = []
for test, b, a, arms in (
    ("by attendance", MB, MA, ("on", "unseen")),
    ("by earlier rosters", UB, UA, ("on",)),
):
    b, a = M.compared(b), M.compared(a)
    s = set(b["project_num"]) & set(a["project_num"])
    rows += [
        row(test, "main", b, arms),
        row(test, "high confidence only", a, arms),
        row(test, "main, applications compared under both", b[b["project_num"].isin(s)], arms),
        row(
            test, "high confidence only, applications compared under both", a[a["project_num"].isin(s)], arms
        ),
    ]
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "labels.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(2).to_string(index=False))
g = R[R["test"] == "by attendance"].set_index("labels")
x = g.loc["high confidence only"]
s = pd.read_csv(WORK / "out" / "open" / "strategic_A_past_school" / "use_test.csv").set_index("term")
s = s.loc["on:1-3", ["beta_per_1000", "lo", "hi"]].to_numpy(dtype=float)
z = x[["per_1000_institutions", "lo", "hi"]].to_numpy(dtype=float)
print("high confidence only, by attendance:", z.round(4), "build/strategic_full.py:", s.round(4))
assert np.allclose(z, s, rtol=0, atol=1e-6)
assert g.loc[[k for k in g.index if "both" in k], "applications"].nunique() == 1
