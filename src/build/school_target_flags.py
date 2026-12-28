"""Candidate flags (any, within two hops, already coauthored; school rule hi) for the reviewers that the
school rule frees (out/school_rule/new_reviewers.parquet), so that the two-hop and coauthor shares can be
taken on the highest-fit reviewer of the school rule. Runs the set-up of school_rule.py (sections before 3,
the function definitions of section 4 and the head of section 6) and writes
out/school_rule_patch/new_reviewer_flags.parquet.

    COPI=B uv run python -I src/build/school_target_flags.py src/school_rule.py

On Slurm: 4 cores, 150 GB, under 2 minutes.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]).resolve()
text = SRC.read_text()
M3 = "# ---------------------------------------------------------------- 3. the ties of today's rule"
M4 = "# ---------------------------------------------------------------- 4. reviewers the school rule frees"
M6 = "# ---------------------------------------------------------------- 6. opportunity under the rules"
head = text.split(M3)[0]
assert head.count('OD = OUT / "school_rule"') == 1
head = head.replace('OD = OUT / "school_rule"', 'OD = OUT / "school_rule_patch"')
s4 = text.split(M4)[1].split("F = K[K[")[0]
s6 = text.split(M6)[1].split("RULES = [")[0]
g = {"__file__": str(SRC), "__name__": "__main__"}
exec(compile(head + "\n" + s4 + "\n" + s6, str(SRC), "exec"), g)

OUT = g["OUT"]
NR = pd.read_parquet(OUT / "school_rule" / "new_reviewers.parquet")
A, linked, own_side, dist, rev_aids, EMPTY = (
    g[k] for k in ["A", "linked", "own_side", "dist", "rev_aids", "EMPTY"]
)
rows = []
for t in NR.itertuples():
    pn, person, cid = t.project_num, t.person, t.cid
    ap = A.loc[pn]
    due = np.datetime64(ap["due"], "D")
    own = [int(p) for p in ap["own"]]
    own_ids, own_nb = own_side(own, due)
    day = g["mday"][pn]
    rs, rmk = g["rev_unit"](g["ap_ag"][pn], person, cid, day)
    cand = g["cands_at"](pn, cid)
    n = len(cand)
    if not n:
        rows.append((pn, person, cid, 0, False, False, False))
        continue
    cand = np.asarray([int(c) for c in cand])
    lo, hi = g["school_flags"](rs, rmk, cand, cid, day)
    d1, d2 = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if any(p in linked for p in own):
        block = rev_aids.get(person, EMPTY)
        for j, c in enumerate(cand):
            if int(c) in linked:
                d1[j], d2[j], _ = dist(own_ids, own_nb, int(c), due, block)
    rows.append((pn, person, cid, n, bool(hi.any()), bool((hi & d1).any()), bool((hi & d2).any())))
F = pd.DataFrame(rows, columns=["project_num", "person", "cid", "n_cand", "any_hi", "d1_hi", "d2_hi"])
F = NR[["project_num", "person", "cid", "sim_specter2", "above", "cand_hi"]].merge(
    F, on=["project_num", "person", "cid"]
)
assert len(F) == len(NR)
print("any_hi agrees with cand_hi of school_rule.py:", int((F["any_hi"] == F["cand_hi"]).sum()), "of", len(F))
print(
    "freed reviewers",
    len(F),
    "| any",
    int(F["any_hi"].sum()),
    "| d2",
    int(F["d2_hi"].sum()),
    "| d1",
    int(F["d1_hi"].sum()),
)
top = F[F["above"]].sort_values("sim_specter2", ascending=False).drop_duplicates("project_num")
print(
    "applications whose highest-fit reviewer changes",
    len(top),
    "| any",
    int(top["any_hi"].sum()),
    "| d2",
    int(top["d2_hi"].sum()),
    "| d1",
    int(top["d1_hi"].sum()),
)
(OUT / "school_rule_patch").mkdir(exist_ok=True)
F.to_parquet(OUT / "school_rule_patch" / "new_reviewer_flags.parquet", index=False)
print("done")
