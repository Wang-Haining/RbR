"""Does the use test pick up a tie that is known to draw co-PIs? Repeat collaboration on the units of the main
use test.

    uv run python -I src/repeat_collab.py

An institution has an earlier co-PI when the contact PI of the application named an outside co-PI there on an
earlier, different funded project (an earlier due date and another project serial number). The model of
strategic_full.py is refitted with that indicator added (application fixed effects, study-section resampling).
Writes results/nih/strategic/repeat_collab.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS  # noqa: E402

R = RESULTS / "nih"
ROWS = DATA / "nih"
U = pd.read_parquet(ROWS / "strategic/units.parquet")
U = U[
    U.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())
].reset_index(drop=True)
G = pd.read_parquet(ROWS / "copi/copi_gap.parquet")
L = pd.read_parquet(ROWS / "copi/copi_labels_final.parquet")[["copi_id", "due", "cid_B"]]
G["due_s"] = G["due"].dt.strftime("%Y-%m-%d")
G = G.merge(L, left_on=["copi_id", "due_s"], right_on=["copi_id", "due"], how="left", suffixes=("", "_l"))
G = G[G["cid_B"].fillna("").ne("") & (G["cid_B"] != G["contact_cid"])]
cur = G.drop_duplicates("project_num").set_index("project_num")[["contact_pi", "due", "serial"]]
by_pi = {k: g[["due", "serial", "cid_B"]].to_numpy() for k, g in G.groupby("contact_pi")}
prior = {}
for pn in U["project_num"].unique():
    if pn not in cur.index:
        continue
    c = cur.loc[pn]
    prior[pn] = {cid for d, s, cid in by_pi.get(c["contact_pi"], []) if d < c["due"] and s != c["serial"]}
U["prior"] = [cid in prior.get(pn, ()) for pn, cid in zip(U["project_num"], U["cid"], strict=False)]

names, cols = ["prior"], [U["prior"].astype(float).values]
for b in ["1-3", "4-10", "11+", "unscored"]:
    for u in ["on", "unseen"]:
        names.append(f"{u}:{b}")
        cols.append(((U["unit"] == u) & (U["band"] == b)).astype(float).values)
for b in ["4-10", "11+", "unscored"]:
    names.append(f"band:{b}")
    cols.append((U["band"] == b).astype(float).values)
for j in range(1, 5):
    names.append(f"size5:{j}")
    cols.append((U["size5"] == j).astype(float).values)
    names.append(f"pf5:{j}")
    cols.append((U["pf5"] == j).astype(float).values)
X = np.column_stack(cols)
app = U["project_num"].astype("category").cat.codes.values
cnt = np.bincount(app)


def dm(v):
    return v - (np.bincount(app, weights=v) / cnt)[app]


Xd = np.column_stack([dm(c) for c in X.T])
keep = Xd.std(0) > 0
Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=False) if k]
yd = dm(U["hit"].astype(float).values)
sec = U["code"].astype("category").cat.codes.values
nsec = int(sec.max()) + 1
XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
Xy = np.zeros((nsec, Xd.shape[1]))
np.add.at(Xy, sec, Xd * yd[:, None])
b = np.linalg.pinv(XX.sum(0)) @ Xy.sum(0)
W = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=2000).astype(float)
bb = np.array([np.linalg.pinv(np.tensordot(w, XX, 1)) @ (w @ Xy) for w in W])
rows = []
for t in ("prior", "on:1-3"):
    i = names.index(t)
    rows.append(
        {
            "term": t,
            "per_1000": 1000 * b[i],
            "lo": 1000 * np.percentile(bb[:, i], 2.5),
            "hi": 1000 * np.percentile(bb[:, i], 97.5),
        }
    )
T = pd.DataFrame(rows)
p = U[U["prior"]]
T["n_units"] = [len(p), int(((U["unit"] == "on") & (U["band"] == "1-3")).sum())]
T["n_applications"] = [
    p["project_num"].nunique(),
    U.loc[(U["unit"] == "on") & (U["band"] == "1-3"), "project_num"].nunique(),
]
T.to_csv(R / "strategic/repeat_collab.csv", index=False)
print(
    f"units {len(U)} | applications {len(cnt)} | applications whose contact PI has an earlier project with "
    f"an outside co-PI {sum(bool(v) for v in prior.values())}"
)
print(
    f"institutions with an earlier co-PI: {len(p)} units on {p['project_num'].nunique()} applications | "
    f"hosting a co-PI {int(p['hit'].sum())} ({1000 * p['hit'].mean():.0f} per 1,000) | others "
    f"{1000 * U.loc[~U['prior'], 'hit'].mean():.1f} per 1,000"
)
print(p.groupby("unit")["hit"].agg(["size", "sum"]).to_string())
print(T.round(1).to_string(index=False))
