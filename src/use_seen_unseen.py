"""Seen against unseen reviewers in the NIH use test, from the units of strategic_full.py.

    uv run python -I src/use_seen_unseen.py <units.parquet> <out.csv>

Listed ("on") reviewers held a standing seat in the year before the due date; unseen reviewers are standing
reviewers first listed on the study section at the meeting itself, whom applicants could not have seen. Both
sit on the panel and are recused by the same rule. Two fits of the model of lpm() in strategic_full.py
(application fixed effects, band terms, institution size and paper-count classes, 2,000 resamples of study
sections, seed 42):

  against off-roster   lpm() itself: on and unseen against off-roster reviewers, on applications that have
                       both; adds the contrast on:1-3 minus unseen:1-3 from the same draws
  seen against unseen  off-roster units dropped: listed against unseen reviewers, on applications that have
                       both, so no reviewer from outside the meeting enters
"""

import sys

import numpy as np
import pandas as pd

BANDS = ["1-3", "4-10", "11+", "unscored"]


def fit(D: pd.DataFrame, arms: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    names, cols = [], []
    for b in BANDS:
        for u in arms:
            names.append(f"{u}:{b}")
            cols.append(((D["unit"] == u) & (D["band"] == b)).astype(float).values)
    for b in BANDS[1:]:
        names.append(f"band:{b}")
        cols.append((D["band"] == b).astype(float).values)
    for j in range(1, 5):
        for c in ("size5", "pf5"):
            names.append(f"{c}:{j}")
            cols.append((D[c] == j).astype(float).values)
    X = np.column_stack(cols)
    y = D["hit"].astype(float).values
    app = D["project_num"].astype("category").cat.codes.values
    cnt = np.bincount(app)
    Xd = X - (np.apply_along_axis(lambda c: np.bincount(app, weights=c), 0, X) / cnt[:, None])[app]
    yd = y - (np.bincount(app, weights=y) / cnt)[app]
    keep = Xd.std(0) > 0
    Xd, names = Xd[:, keep], [n for n, k_ in zip(names, keep, strict=False) if k_]
    sec = D["code"].astype("category").cat.codes.values
    nsec = int(sec.max()) + 1
    XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
    np.add.at(Xy, sec, Xd * yd[:, None])
    beta = np.linalg.lstsq(XX.sum(0), Xy.sum(0), rcond=None)[0]
    Wb = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=2000).astype(float)
    bb = np.array([np.linalg.lstsq(np.tensordot(wb, XX, 1), wb @ Xy, rcond=None)[0] for wb in Wb])
    return names, beta, bb


def rows(model: str, names: list[str], beta: np.ndarray, bb: np.ndarray, terms: list, pairs: list) -> list:
    out = []
    for t in terms:
        i = names.index(t)
        out.append((model, t, 1000 * beta[i], *(1000 * np.percentile(bb[:, i], [2.5, 97.5]))))
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        d = bb[:, i] - bb[:, j]
        out.append(
            (model, f"{a} minus {b}", 1000 * (beta[i] - beta[j]), *(1000 * np.percentile(d, [2.5, 97.5])))
        )
    return out


def counts(D: pd.DataFrame, label: str) -> None:
    top = D[D["band"] == "1-3"].groupby("unit")["hit"].agg(units="size", hits="sum")
    print(
        f"{label}: units {len(D)}, applications {D['project_num'].nunique()}, study sections"
        f" {D['code'].nunique()}"
    )
    print("top band by arm:\n" + top.to_string())


U = pd.read_parquet(sys.argv[1])
res = []

D = U[U.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())]
counts(D, "against off-roster")
names, beta, bb = fit(D, ["on", "unseen"])
res += rows("against off-roster", names, beta, bb, ["on:1-3", "unseen:1-3", "on:11+"],
            [("on:1-3", "unseen:1-3"), ("on:1-3", "on:11+")])  # fmt: skip

V = U[U["unit"] != "off"]
V = V[V.groupby("project_num")["unit"].transform(lambda s: (s == "on").any() and (s == "unseen").any())]
counts(V, "seen against unseen")
names, beta, bb = fit(V, ["on"])
res += rows("seen against unseen", names, beta, bb, ["on:1-3", "on:11+"], [("on:1-3", "on:11+")])

out = pd.DataFrame(res, columns=["model", "term", "per_1000", "lo", "hi"])
print(out.round(2).to_string(index=False))
out.round(3).to_csv(sys.argv[2], index=False)
