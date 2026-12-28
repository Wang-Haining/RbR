"""Use test with a wider top band: ranks 1 to 5 and ranks 1 to 10 in place of ranks 1 to 3.

    uv run python -I src/use_bands.py

Same units, model and resampling as strategic_full.py; only the fit bands change. Writes
results/nih/strategic/use_bands.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS  # noqa: E402

R = RESULTS / "nih" / "strategic"
U = pd.read_parquet(DATA / "nih" / "strategic" / "units.parquet")
U = U[
    U.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())
].reset_index(drop=True)
app = U["project_num"].astype("category").cat.codes.values
cnt = np.bincount(app)
sec = U["code"].astype("category").cat.codes.values
nsec = int(sec.max()) + 1
W = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=2000).astype(float)


def dm(v):
    return v - (np.bincount(app, weights=v) / cnt)[app]


rows = []
for top in (3, 5, 10):
    band = np.where(
        U["rank_eq"].isna(),
        "unscored",
        np.where(U["rank_eq"] <= top, "top", np.where(U["rank_eq"] <= 10, "mid", "low")),
    )
    names, cols = [], []
    for b in ["top", "mid", "low", "unscored"]:
        for u in ["on", "unseen"]:
            names.append(f"{u}:{b}")
            cols.append(((U["unit"] == u).values & (band == b)).astype(float))
    for b in ["mid", "low", "unscored"]:
        names.append(f"band:{b}")
        cols.append((band == b).astype(float))
    for j in range(1, 5):
        names.append(f"size5:{j}")
        cols.append((U["size5"] == j).astype(float).values)
        names.append(f"pf5:{j}")
        cols.append((U["pf5"] == j).astype(float).values)
    Xd = np.column_stack([dm(c) for c in cols])
    keep = Xd.std(0) > 0
    Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=False) if k]
    yd = dm(U["hit"].astype(float).values)
    XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
    np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(Xy, sec, Xd * yd[:, None])
    i = names.index("on:top")
    b = (np.linalg.pinv(XX.sum(0)) @ Xy.sum(0))[i]
    bb = np.array([(np.linalg.pinv(np.tensordot(w, XX, 1)) @ (w @ Xy))[i] for w in W])
    on = (U["unit"] == "on").values & (band == "top")
    off = (U["unit"] == "off").values & (band == "top")
    per = np.bincount(app, weights=on.astype(float)).mean()
    rows.append(
        {
            "top_band": f"1-{top}",
            "listed_n": int(on.sum()),
            "listed_hits": int(U.loc[on, "hit"].sum()),
            "off_n": int(off.sum()),
            "off_hits": int(U.loc[off, "hit"].sum()),
            "per_1000_institutions": 1000 * b,
            "lo": 1000 * np.percentile(bb, 2.5),
            "hi": 1000 * np.percentile(bb, 97.5),
            "listed_per_application": per,
            "excess_per_1000_applications": 1000 * b * per,
            "ex_lo": 1000 * np.percentile(bb, 2.5) * per,
            "ex_hi": 1000 * np.percentile(bb, 97.5) * per,
            "ex_upper95_one_sided": 1000 * np.percentile(bb, 95) * per,
        }
    )
T = pd.DataFrame(rows)
T.to_csv(R / "use_bands.csv", index=False)
print(T.round(2).T.to_string())
