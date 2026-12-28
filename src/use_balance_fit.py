"""Are listed and off-roster institutions exchangeable? Prior collaboration on the units of the main use test.

    uv run python -I src/use_balance_fit.py

Reads data/nih/strategic/units_prior.parquet (use_balance.py). With the model of strategic_full.py
(application fixed effects, fit band, institution size and reviewer paper count, study-section resampling) it
reports (a) the listed-minus-off-roster difference in prior collaboration within each band and (b) the excess
of co-PIs with prior collaboration added as a covariate. Writes results/nih/strategic/use_balance.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS  # noqa: E402

R = RESULTS / "nih"
U = pd.read_parquet(DATA / "nih" / "strategic" / "units_prior.parquet")
U = U[
    U.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())
].reset_index(drop=True)


def fit(y, extra=()):
    names, cols = [], []
    for e in extra:
        names.append(e)
        cols.append(U[e].astype(float).values)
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
    app = U["project_num"].astype("category").cat.codes.values
    cnt = np.bincount(app)

    def dm(v):
        return v - (np.bincount(app, weights=v) / cnt)[app]

    Xd = np.column_stack([dm(c) for c in cols])
    keep = Xd.std(0) > 0
    Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=False) if k]
    yd = dm(U[y].astype(float).values)
    sec = U["code"].astype("category").cat.codes.values
    nsec = int(sec.max()) + 1
    XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
    np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(Xy, sec, Xd * yd[:, None])
    b = np.linalg.pinv(XX.sum(0)) @ Xy.sum(0)
    W = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=2000).astype(float)
    bb = np.array([np.linalg.pinv(np.tensordot(w, XX, 1)) @ (w @ Xy) for w in W])
    return pd.DataFrame(
        {
            "term": names,
            "per_1000": 1000 * b,
            "lo": 1000 * np.percentile(bb, 2.5, 0),
            "hi": 1000 * np.percentile(bb, 97.5, 0),
        }
    ).set_index("term")


raw = U.groupby(["band", "unit"])["prior_tie"].agg(["size", "sum", "mean"])
print(
    f"units {len(U)} | applications {U['project_num'].nunique()} | contact PI linked "
    f"{U.drop_duplicates('project_num')['contact_linked'].mean():.3f}"
)
print(raw.assign(per_1000=lambda d: 1000 * d["mean"]).round(1).to_string())
print(
    "hit rate by prior tie (per 1,000):",
    (1000 * U.groupby("prior_tie")["hit"].mean()).round(1).to_dict(),
    "| units with a prior tie",
    int(U["prior_tie"].sum()),
)
out = []
bal = fit("prior_tie")
for t in ("on:1-3", "on:4-10", "on:11+"):
    out.append({"model": "balance: prior tie, listed minus off-roster", "term": t, **bal.loc[t].to_dict()})
base, adj = fit("hit"), fit("hit", ("prior_tie",))
out.append({"model": "excess of co-PIs", "term": "on:1-3", **base.loc["on:1-3"].to_dict()})
out.append({"model": "excess of co-PIs, prior tie added", "term": "on:1-3", **adj.loc["on:1-3"].to_dict()})
out.append(
    {"model": "excess of co-PIs, prior tie added", "term": "prior_tie", **adj.loc["prior_tie"].to_dict()}
)
T = pd.DataFrame(out)
T.to_csv(R / "strategic/use_balance.csv", index=False)
print(T.round(1).to_string(index=False))
