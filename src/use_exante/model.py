"""The model of the NIH test for use and its resampling, for the scripts of this folder.

fit() is lpm() of build/strategic_full.py: a linear probability model of a unit's hit (a co-PI of the
application at the unit) with application fixed effects, the group of the unit by fit band, fit band, and
fifths of unit size and of the reviewer's paper count. Intervals come from 2,000 multinomial resamples of
study sections (seed 42). With the defaults it returns the coefficients of the main test; the options name
other groups of listed units, add covariates and let several fits share one set of resamples."""

import numpy as np
import pandas as pd

BANDS = ["1-3", "4-10", "11+", "unscored"]
B_DRAWS, SEED = 2000, 42


def compared(D: pd.DataFrame) -> pd.DataFrame:
    """Applications with an off-roster unit and a unit of another group."""
    ok = D.groupby("project_num")["unit"].agg(lambda s: (s != "off").any() and (s == "off").any())
    return D[D["project_num"].map(ok)]


def weights(nsec: int, draws: int = B_DRAWS, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(nsec, np.full(nsec, 1 / nsec), size=draws).astype(float)


def design(D: pd.DataFrame, arms: tuple, bands: list, covs: tuple, extra: tuple) -> tuple:
    """Names, the regressors with the application means taken out, and each unit's application (code and
    size)."""
    names, cols = [], []
    for e in extra:
        names.append(e)
        cols.append(D[e].astype(float).values)
    for b in bands:
        for u in arms:
            names.append(f"{u}:{b}")
            cols.append(((D["unit"] == u) & (D["band"] == b)).astype(float).values)
    for b in bands[1:]:
        names.append(f"band:{b}")
        cols.append((D["band"] == b).astype(float).values)
    for j in range(1, 5):
        for c in covs:
            names.append(f"{c}:{j}")
            cols.append((D[c] == j).astype(float).values)
    X = np.column_stack(cols)
    app = D["project_num"].astype("category").cat.codes.values
    cnt = np.bincount(app)
    Xd = X - (np.column_stack([np.bincount(app, weights=c) for c in X.T]) / cnt[:, None])[app]
    keep = Xd.std(0) > 0
    return [n for n, k in zip(names, keep, strict=True) if k], Xd[:, keep], app, cnt


def fit(
    D: pd.DataFrame,
    arms: tuple = ("on", "unseen"),
    bands: list = BANDS,
    covs: tuple = ("size5", "pf5"),
    extra: tuple = (),
    sections: list | None = None,
    W: np.ndarray | None = None,
    listed: tuple = ("on",),
) -> dict:
    """D: units of the applications to compare (see compared()). arms: the groups of units set against
    off-roster units. sections and W let several fits share one set of resamples: sections is the ordered
    list the weights refer to. listed names the groups counted as listed units."""
    names, Xd, app, cnt = design(D, arms, bands, covs, extra)
    yv = D["hit"].astype(float).values
    yd = yv - (np.bincount(app, weights=yv) / cnt)[app]
    sections = sorted(D["code"].unique()) if sections is None else sections
    nsec, p = len(sections), Xd.shape[1]
    sec = pd.Categorical(D["code"], categories=sections).codes
    assert (sec >= 0).all(), "a unit's study section is not in `sections`"
    XX, Xy = np.zeros((nsec, p, p)), np.zeros((nsec, p))
    order = np.argsort(sec, kind="stable")
    cuts = np.searchsorted(sec[order], np.arange(nsec + 1))
    for s in range(nsec):
        i = order[cuts[s] : cuts[s + 1]]
        if len(i):
            XX[s], Xy[s] = Xd[i].T @ Xd[i], Xd[i].T @ yd[i]
    W = weights(nsec) if W is None else W
    assert W.shape[1] == nsec
    beta = np.linalg.lstsq(XX.sum(0), Xy.sum(0), rcond=None)[0]
    bb = np.full((len(W), p), np.nan)
    low_rank = 0
    full = int(np.linalg.matrix_rank(XX.sum(0)))
    for k, wb in enumerate(W):
        A = np.tensordot(wb, XX, 1)
        low_rank += int(np.linalg.matrix_rank(A) < full)
        bb[k] = np.linalg.lstsq(A, wb @ Xy, rcond=None)[0]
    first = ~D["project_num"].duplicated().values
    top_on = (D["unit"].isin(listed) & (D["band"] == "1-3")).values
    top_off = ((D["unit"] == "off") & (D["band"] == "1-3")).values
    return {
        "names": names,
        "beta": beta,
        "bb": bb,
        "apps": int(first.sum()),
        "nsec": int(np.bincount(sec[first], minlength=nsec).astype(bool).sum()),
        "top_on": (int(top_on.sum()), int(yv[top_on].sum())),
        "top_off": (int(top_off.sum()), int(yv[top_off].sum())),
        "low_rank_draws": low_rank,
    }


def summary(est: float, draws: np.ndarray, scale: float = 1000.0) -> dict:
    """Estimate and two-sided 95% interval, in hits per 1,000."""
    d = draws[np.isfinite(draws)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"estimate": scale * est, "lo": scale * lo, "hi": scale * hi}


def per_unit(F: dict, term: str = "on:1-3") -> dict:
    i = F["names"].index(term)
    return summary(F["beta"][i], F["bb"][:, i])
