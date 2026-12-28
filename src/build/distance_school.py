"""School-rule (hi) version of collab/distance_opportunity.csv: target and random shares of applications
whose highest-fit reviewer's unit hosts a candidate team member (any), one within two hops of the team (d2),
one who had coauthored with the team (d1). Starts from school_rule/rows.parquet (rows of
collab/candidates.parquet with hi flags); the applications whose highest-fit reviewer under the school rule
is a freed reviewer take that reviewer's flags (school_rule_patch/new_reviewer_flags.parquet); the random pool
adds every freed reviewer, and in those applications swaps the old highest-fit reviewer in and the new one
out.

    uv run python -I src/build/distance_school.py work/out work/out/collab_school/distance_opportunity.csv
"""

import sys
from pathlib import Path

import pandas as pd

W, out = Path(sys.argv[1]), Path(sys.argv[2])
C = pd.read_parquet(
    W / "school_rule/rows.parquet", columns=["project_num", "person", "target", "any_hi", "d1_hi", "d2_hi"]
)
F = pd.read_parquet(W / "school_rule_patch/new_reviewer_flags.parquet")
K = pd.read_parquet(
    W / "school_rule/new_reviewers.parquet",
    columns=["project_num", "person", "applicant_inst", "sim_specter2", "target_sim", "above"],
)
assert len(F) == len(K) and (F[["project_num", "person"]].values == K[["project_num", "person"]].values).all()
assert (F["above"].values == K["above"].values).all()
cols = ["any_hi", "d1_hi", "d2_hi"]
top = F[F["above"]].sort_values("sim_specter2", ascending=False).drop_duplicates("project_num")
assert set(top["project_num"]) == set(K.loc[K["sim_specter2"] > K["target_sim"], "project_num"])
T = C[C["target"]].set_index("project_num")[cols].astype(float)
assert T.index.is_unique and len(T) == 48796
T.loc[top["project_num"].values, cols] = top.set_index("project_num")[cols].astype(float).values
old = C[C["target"] & C["project_num"].isin(top["project_num"])][["project_num", "person"] + cols]
new_keys = set(zip(top["project_num"], top["person"], strict=True))
# the freed reviewers at a co-PI's institution, which is no fixed tie, are already rows of C;
# their flags there must match the patch
inC = F.merge(C[["project_num", "person"] + cols], on=["project_num", "person"], suffixes=("", "_C"))
assert len(inC) == (~K["applicant_inst"]).sum() and all((inC[c] == inC[c + "_C"]).all() for c in cols)
in_c = set(zip(inC["project_num"], inC["person"], strict=True))
keep = [
    (p, q) not in new_keys and (p, q) not in in_c for p, q in zip(F["project_num"], F["person"], strict=True)
]
fr = F[keep][["project_num", "person"] + cols]
pool = pd.concat([C[~C["target"]][["project_num", "person"] + cols], fr, old], ignore_index=True)
assert not pool.duplicated(["project_num", "person"]).any()
R = pool.groupby("project_num")[cols].mean()
names = {"any_hi": "cand", "d1_hi": "d1", "d2_hi": "d2"}
res = pd.DataFrame({"target_%": 100 * T[cols].mean(), "random_%": 100 * R[cols].astype(float).mean()}).rename(
    index=names
)
res.loc["n_applications"] = [len(T), len(R)]
print(res.to_string())
# the institution-rule rows reproduce the institution-rule table
IR = pd.read_parquet(
    W / "school_rule/rows.parquet", columns=["project_num", "target", "any_inst", "d1_inst", "d2_inst"]
)
ti = 100 * IR[IR["target"]][["any_inst", "d1_inst", "d2_inst"]].mean()
ri = 100 * IR[~IR["target"]].groupby("project_num")[["any_inst", "d1_inst", "d2_inst"]].mean().mean()
print("institution rule from the same rows: target", ti.round(4).tolist(), "random", ri.round(4).tolist())
out.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(out)
print("wrote", out)
