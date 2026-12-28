"""The two tests on every funded application, with or without a co-PI at another institution.

    uv run python -I src/use_exante/all_funded.py

The units come from due_units() without its restriction to applications with an outside co-PI; on those applications every column but the
two fifths, which are cut within the table, must equal due.parquet. Writes results/nih/use_exante/all_funded.csv."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines, show  # noqa: E402
from shared import KEEP_IN, RESULTS, UN, WORK, M, equal  # noqa: E402

T = UN["load"]()
A = T["apps"]
outside = set(A.loc[A["outside"], "project_num"])
T["apps"] = A.assign(outside=True)
U = UN["due_units"](T)
old = pd.read_parquet(UN["UNITS"] / "due.parquet")
sub = U[U["project_num"].isin(outside)].reset_index(drop=True)
bad = equal(sub.drop(columns=["size5", "pf5"]), old.drop(columns=["size5", "pf5"]))
assert not bad, bad
assert not U.loc[~U["project_num"].isin(outside), "hit"].any()
U.to_parquet(KEEP_IN / "due_all_funded.parquet", index=False)
D = M.compared(U)
rows = []
S = pd.read_parquet(WORK / "out" / "open" / "strategic_B_all_past_school" / "units.parquet")
S = M.compared(S)
F = M.fit(S)
old_d = lines("By attendance, all funded applications", S, F)
s = pd.read_csv(RESULTS.parent / "strategic_all" / "seen_unseen.csv")
s = s[(s["model"] == "against off-roster") & (s["term"] == "on:1-3")].iloc[0]
assert (
    abs(round(old_d[0]["excess_per_1000_institutions"], 3) - s["per_1000"]) < 1e-9
    and abs(round(old_d[0]["institutions_lo"], 3) - s["lo"]) < 1e-9
)
rows += old_d
G = M.fit(D, arms=("on",))
rows += lines("By earlier rosters, all funded applications", D, G)
C = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "cycles.parquet")
ids = set(C.loc[C["by_dates"] == C["by_number"], "project_num"])
d = D[D["project_num"].isin(ids)]
rows += lines("By earlier rosters, all funded applications, same review cycle", d, M.fit(d, arms=("on",)))
d = D[D["project_num"].isin(outside)]
rows += lines(
    "By earlier rosters, applications with an outside co-PI, fifths cut on all funded",
    d,
    M.fit(d, arms=("on",)),
)
R = pd.DataFrame(rows)
R["with_outside_co_pi"] = [int(S["project_num"].drop_duplicates().isin(outside).sum())] * 3 + [
    int(D["project_num"].drop_duplicates().isin(outside).sum())
] * (len(R) - 3)
R.to_csv(RESULTS / "all_funded.csv", index=False)
show(R, ("1-3", "4-10", "11+"))
