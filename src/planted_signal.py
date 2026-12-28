"""Can the use test detect gaming at a known rate? Planted co-PIs on the units of the main use test.

    uv run python -I src/planted_signal.py

For a share q of the applications in the model, a co-PI is placed at a listed top-band institution that had
none; when the application already had a co-PI at one of its candidate institutions, that institution is
vacated. The model of strategic_full.py is refitted (application fixed effects, study-section resampling).
Reported per q, over 200 random plantings: the mean estimated excess of co-PIs per 1,000 applications, the
planted excess, and the share of plantings whose 95% interval lies above zero. Writes
results/nih/strategic/planted_signal.csv."""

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
names, cols = [], []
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
Xd = X - (np.apply_along_axis(lambda c: np.bincount(app, weights=c), 0, X) / cnt[:, None])[app]
keep = Xd.std(0) > 0
Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=False) if k]
sec = U["code"].astype("category").cat.codes.values
nsec = int(sec.max()) + 1
XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
i13 = names.index("on:1-3")
top = ((U["unit"] == "on") & (U["band"] == "1-3")).values
n13 = np.bincount(app, weights=top.astype(float)).mean()
napp = len(cnt)
rng = np.random.default_rng(42)
Wb = rng.multinomial(nsec, np.full(nsec, 1 / nsec), size=500).astype(float)
inv = [np.linalg.pinv(np.tensordot(wb, XX, 1)) for wb in Wb]
inv0 = np.linalg.pinv(XX.sum(0))
y0 = U["hit"].astype(float).values
free = np.flatnonzero(top & (y0 == 0))
free_by_app = pd.Series(free).groupby(app[free]).agg(list)
hit_rows = np.flatnonzero(y0 == 1)
hits_by_app = pd.Series(hit_rows).groupby(app[hit_rows]).agg(list).to_dict()


def fit(y: np.ndarray) -> tuple:
    yd = y - (np.bincount(app, weights=y) / cnt)[app]
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(Xy, sec, Xd * yd[:, None])
    b = (inv0 @ Xy.sum(0))[i13]
    bb = np.array([(iv @ (wb @ Xy))[i13] for iv, wb in zip(inv, Wb, strict=False)])
    return 1000 * b * n13, 1000 * np.percentile(bb, 2.5) * n13, 1000 * np.percentile(bb, 97.5) * n13


base = fit(y0)
rows = [
    {
        "planted_share_%": 0.0,
        "planted_per_1000": 0.0,
        "estimate": base[0],
        "lo": base[1],
        "hi": base[2],
        "detected_%": float(base[1] > 0) * 100,
        "draws": 1,
    }
]
for q in (0.005, 0.0075, 0.01, 0.02, 0.03, 0.05):
    k, est, det = int(round(q * napp)), [], []
    for _ in range(200):
        y = y0.copy()
        for a in rng.choice(free_by_app.index.values, size=k, replace=False):
            old = hits_by_app.get(a)
            if old is not None:  # the application's co-PI moves: one existing co-PI institution is vacated
                y[rng.choice(old)] = 0.0
            y[rng.choice(free_by_app[a])] = 1.0
        e, lo, hi = fit(y)
        est.append(e)
        det.append(lo > 0)
    rows.append(
        {
            "planted_share_%": 100 * q,
            "planted_per_1000": 1000 * k / napp,
            "estimate": np.mean(est),
            "lo": np.percentile(est, 2.5),
            "hi": np.percentile(est, 97.5),
            "detected_%": 100 * np.mean(det),
            "draws": 200,
        }
    )
T = pd.DataFrame(rows)
T.to_csv(R / "planted_signal.csv", index=False)
print(
    f"units {len(U)} | applications {napp} | sections {nsec} | applications with a listed top-band "
    f"institution without a co-PI {len(free_by_app)}"
)
print(T.round(2).to_string(index=False))
