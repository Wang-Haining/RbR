"""Which reviewers at the outside co-PIs' institutions have half scores (NIH).

    uv run python -I src/supplementary/outside_co_pis/half_scores.py        # after counts.py; seconds

Reads seats_outside.parquet and the index and half scores of split_scores.py. Writes half_scores.parquet: one row per seat at the meeting, with the
papers of the profile and whether each of the two halves used by the panels can be scored in some split (person keys)."""

# ruff: noqa: E741

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
O = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "supplementary" / "outside_co_pis"
O.mkdir(parents=True, exist_ok=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from paths import OUT as OUTP  # noqa: E402

S = pd.read_parquet(O / "seats_outside.parquet")
IX = pd.read_parquet(OUTP / "split_B" / "index.parquet")
H = np.load(OUTP / "split_B" / "scores.npy", mmap_mode="r")
IX["row"] = np.arange(len(IX))
apps = set(S["project_num"])
m = IX[(IX["kind"] == "meet") & IX["project_num"].isin(apps)]
j = S.merge(
    m[["project_num", "person", "n_papers", "row"]],
    on=["project_num", "person"],
    how="left",
    validate="one_to_one",
)
print("seats", len(j), "| in the index of split_scores.py", int(j["row"].notna().sum()))
j["halves"] = False
k = np.flatnonzero(j["row"].notna())
r = j["row"].to_numpy()[k].astype(int)
o = np.argsort(r)
j.loc[j.index[k[o]], "halves"] = np.isfinite(np.asarray(H[r[o]])[:, 2:, :]).all(1).any(1)
j.drop(columns=["row"]).to_parquet(O / "half_scores.parquet", index=False)
P = pd.read_parquet(O / "panels.parquet")
P = P[(P["version"] == "main") & (P["removed"] > 0)]
for lab, pool, x in (
    ("standing", "standing", j[j["new_main"] & ~j["temp"]]),
    ("standing or temporary", "all", j[j["new_main"]]),
):
    a = set(x["project_num"])
    s = set(x.loc[x["sim_specter2"].notna(), "project_num"])
    h = set(x.loc[x["halves"], "project_num"])
    got = set(P.loc[P["pool"] == pool, "project_num"])
    print(
        lab,
        "| new exclusion",
        len(a),
        "| nobody of them has a fit score",
        len(a - s),
        "| a score but no half scores",
        len(s - h),
        "| half scores",
        len(h),
        "| with a panel",
        len(got),
        "| half scores but no panel",
        len(h - got),
        "| panel without",
        len(got - h),
        "| papers of the seats with a score but no halves, largest",
        int(x.loc[x["sim_specter2"].notna() & ~x["halves"], "n_papers"].max()),
    )
    for p in sorted(h - got):
        y = m[m["project_num"] == p]
        q = np.isfinite(np.asarray(H[np.sort(y["row"].to_numpy())])[:, 2:, :]).all(1)
        print(
            "   one application without a panel: reviewers in the index",
            len(y),
            "| with half scores, by split",
            int(q.sum(0).min()),
            "to",
            int(q.sum(0).max()),
        )
