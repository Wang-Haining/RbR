"""The review group of every study section of the study, closed sections included.

    uv run python -I src/use_exante/section_groups.py        # after history_sources.py; needs the SPECTER2 vectors of build/embed_full.py; seconds

NIH lists the review groups (IRG) of its present study sections (in/section_irg.csv, build/section_irg.py). A section that has closed takes

members  the group to which most of its standing members went: those of its last two years who hold a standing seat on another section between
         60 days before and 550 days after its last meeting, three of them or more in that group
topic    otherwise the group most frequent among the three listed sections closest in topic, by the mean SPECTER2 vector of the applications

No outcome of the study is read. Writes results/nih/use_exante/section_groups.csv: section, group, assigned_by (list, members or topic)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import KEEP_IN, RESULTS, WORK  # noqa: E402

H, DAY = KEEP_IN / "history", pd.Timedelta(days=1)
apps = pd.read_parquet(H / "applications.parquet", columns=["project_num", "code"])
seats = pd.read_parquet(H / "seats.parquet", columns=["code", "date", "person", "temp"])
irg = pd.read_csv(WORK / "in" / "section_irg.csv").set_index("code")["irg"].to_dict()

# ---- topic: mean vector of the section's applications, taken from the mean of all
t = pq.read_table(WORK / "emb" / "specter2" / "apps.parquet", columns=["id", "embedding"])
row = pd.Series(range(t.num_rows), index=t.column("id").to_pylist()).reindex(apps["project_num"])
apps = apps[row.notna().to_numpy()].reset_index(drop=True)
V = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)).astype(np.float32)[
    row.dropna().astype(int)
]
V -= V.mean(0)
V /= np.linalg.norm(V, axis=1, keepdims=True)
codes = sorted(apps["code"].unique())
C = np.zeros((len(codes), V.shape[1]), np.float32)
np.add.at(C, apps["code"].map({c: i for i, c in enumerate(codes)}).to_numpy(), V)
C /= np.linalg.norm(C, axis=1, keepdims=True)
S = C @ C.T
np.fill_diagonal(S, -1)
listed = np.array([c in irg for c in codes])


def by_topic(i: int) -> str:
    w = {}
    for j in np.argsort(-np.where(listed, S[i], -9), kind="stable")[:3]:
        w[irg[codes[j]]] = w.get(irg[codes[j]], 0) + max(S[i, j], 0)
    return max(w, key=w.get)


# ---- members: a successor may have closed as well, so the assignment is repeated until it stands
standing, last = seats[~seats["temp"]], seats.groupby("code")["date"].max()
closed = [c for c in codes if c not in irg]
moves = {}
for c in closed:
    end = last[c]
    who = set(standing.loc[(standing["code"] == c) & (standing["date"] > end - 730 * DAY), "person"])
    x = standing[standing["person"].isin(who) & (standing["code"] != c)]
    x = x[(x["date"] > end - 60 * DAY) & (x["date"] <= end + 550 * DAY)]
    n = x.groupby("code")["person"].nunique()
    moves[c] = n.sort_index().sort_values(ascending=False, kind="stable")
found = {}
for _ in range(4):
    for c in closed:
        w = {}
        for d, n in moves[c].items():
            g = irg.get(d) or found.get(d)
            if g:
                w[g] = w.get(g, 0) + n
        if w and max(w.values()) >= 3:
            found[c] = max(w, key=w.get)

topic = {c: by_topic(i) for i, c in enumerate(codes)}
R = pd.DataFrame(
    {
        "section": codes,
        "group": [irg.get(c) or found.get(c) or topic[c] for c in codes],
        "assigned_by": ["list" if c in irg else "members" if c in found else "topic" for c in codes],
    }
)
R.to_csv(RESULTS / "section_groups.csv", index=False)
n = apps["code"].map(R.set_index("section")["assigned_by"]).value_counts(normalize=True)
same = np.mean([found[c] == topic[c] for c in found])
print(
    f"sections {R['assigned_by'].value_counts().to_dict()} | groups {R['group'].nunique()} | share of applications {n.round(4).to_dict()}"
)
print(f"the two ways agree in {same:.3f} of the sections placed by their members")
