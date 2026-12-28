"""Do the two sets of co-PI institution labels give the same use test on the same applications?

    uv run python -I src/use_labels_fixed.py

Set B (the main analysis) takes co-PI institutions from award records, high-confidence labels and reviewed
medium-confidence labels; set A takes award records and high-confidence labels only. The model of
strategic_full.py (application fixed effects, fit band, institution size and reviewer paper count,
study-section resampling) is fitted under each set on the applications that enter the model under both.
Reads data/nih/strategic/units.parquet and data/nih/copi_A/strategic/units.parquet and writes
results/nih/strategic/use_labels_fixed.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS  # noqa: E402

KEY = ["project_num", "cid"]


def in_model(U: pd.DataFrame) -> pd.DataFrame:
    return U[U.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())]


def fit(U: pd.DataFrame) -> dict:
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
    app = U["project_num"].astype("category").cat.codes.values
    cnt = np.bincount(app)

    def dm(v):
        return v - (np.bincount(app, weights=v) / cnt)[app]

    Xd = np.column_stack([dm(c) for c in cols])
    keep = Xd.std(0) > 0
    Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=False) if k]
    yd = dm(U["hit"].astype(float).values)
    sec = U["code"].astype("category").cat.codes.values
    nsec = int(sec.max()) + 1
    XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
    np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(Xy, sec, Xd * yd[:, None])
    beta = np.linalg.lstsq(XX.sum(0), Xy.sum(0), rcond=None)[0]
    W = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=2000).astype(float)
    bb = np.array([np.linalg.lstsq(np.tensordot(w, XX, 1), w @ Xy, rcond=None)[0] for w in W])
    i = names.index("on:1-3")
    top = U[(U["unit"] == "on") & (U["band"] == "1-3")]
    off = U[(U["unit"] == "off") & (U["band"] == "1-3")]
    n13 = top.groupby("project_num").size().reindex(U["project_num"].unique(), fill_value=0).mean()
    return {
        "applications": U["project_num"].nunique(),
        "pairs": len(U),
        "study_sections": nsec,
        "top_listed_units": len(top),
        "top_listed_hits": int(top["hit"].sum()),
        "top_off_units": len(off),
        "top_off_hits": int(off["hit"].sum()),
        "excess_per_1000_institutions": 1000 * beta[i],
        "lo": 1000 * np.percentile(bb[:, i], 2.5),
        "hi": 1000 * np.percentile(bb[:, i], 97.5),
        "top_listed_per_application": n13,
        "excess_per_1000_applications": 1000 * beta[i] * n13,
        "lo_app": 1000 * np.percentile(bb[:, i], 2.5) * n13,
        "hi_app": 1000 * np.percentile(bb[:, i], 97.5) * n13,
        "upper95_one_sided_app": 1000 * np.percentile(bb[:, i], 95) * n13,
    }


A = in_model(pd.read_parquet(DATA / "nih" / "copi_A" / "strategic" / "units.parquet"))
B = in_model(pd.read_parquet(DATA / "nih" / "strategic" / "units.parquet"))
KEY += ["uid"] if "uid" in B.columns else []  # units by school (strategic_full.py with UNIT=school)
both = set(A["project_num"]) & set(B["project_num"])
Ac, Bc = A[A["project_num"].isin(both)], B[B["project_num"].isin(both)]
rows = []
for name, U in [("A, all", A), ("B, all", B), ("A, shared applications", Ac), ("B, shared applications", Bc)]:
    rows.append({"labels": name, **fit(U.reset_index(drop=True))})
T = pd.DataFrame(rows)
T.to_csv(RESULTS / "nih" / "strategic" / "use_labels_fixed.csv", index=False)
print(T.round(2).T.to_string())
print(
    f"applications in the model: A {A['project_num'].nunique()}, B {B['project_num'].nunique()}, "
    f"both {len(both)}"
)
print(f"only A {len(set(A['project_num']) - both)}, only B {len(set(B['project_num']) - both)}")
M = Ac.merge(Bc, on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True)
print("pairs on shared applications:", M["_merge"].value_counts().to_dict())
J = M[M["_merge"] == "both"]
print("unit or band differs:", int(((J["unit_a"] != J["unit_b"]) | (J["band_a"] != J["band_b"])).sum()))
for lab, m in [
    ("top-band listed", (J["unit_b"] == "on") & (J["band_b"] == "1-3")),
    ("top-band off-roster", (J["unit_b"] == "off") & (J["band_b"] == "1-3")),
    ("all pairs", J["hit_b"].notna()),
]:
    g = J[m]
    ha, hb = g["hit_a"].astype(bool), g["hit_b"].astype(bool)
    print(
        f"{lab}, pairs under both sets of labels: hits A {int(ha.sum())}, B {int(hb.sum())}, hit in B only "
        f"{int((hb & ~ha).sum())}, hit in A only {int((ha & ~hb).sum())}"
    )
for side, name in [("left_only", "A"), ("right_only", "B")]:
    g = M[M["_merge"] == side]
    hit = g["hit_a" if name == "A" else "hit_b"]
    print(f"pairs under {name} only: {len(g)}, hits {int(hit.sum())}")
