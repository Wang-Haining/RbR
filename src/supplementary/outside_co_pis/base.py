"""Shared by the scripts of this folder: folders, resampling of study sections, and the tables of src/use_exante."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
RESULTS = SRC.parent / "results" / "supplementary" / "outside_co_pis"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(1, str(SRC / "use_exante"))
from shared import UN, WORK, M  # noqa: E402, F401

KEEP = WORK / "out" / "supplementary" / "outside_co_pis"
DRAWS = 2000
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 110)


def weights(codes) -> np.ndarray:
    """Resampling weights of study sections: draws x sections, seed 42; codes is the sorted list of sections."""
    n = len(codes)
    return np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)


def ratio(num: pd.Series, den: pd.Series, code: pd.Series, codes: np.ndarray | None = None) -> tuple:
    """Summed num over summed den with a 95% interval from resampling study sections; codes: the sections of the whole comparison."""
    codes = np.sort(code.unique()) if codes is None else codes
    a = (
        pd.Series(np.asarray(num, float))
        .groupby(np.asarray(code))
        .sum()
        .reindex(codes, fill_value=0)
        .to_numpy()
    )
    b = (
        pd.Series(np.asarray(den, float))
        .groupby(np.asarray(code))
        .sum()
        .reindex(codes, fill_value=0)
        .to_numpy()
    )
    W = weights(codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (W @ a) / (W @ b)
    return a.sum() / b.sum(), *np.nanpercentile(z, [2.5, 97.5])


def paired(cols: dict, code: pd.Series, f) -> tuple:
    """f(sums) for sums of each column over resampled study sections: the estimate and its 95% interval, all columns on the same draws."""
    codes = np.sort(code.unique())
    W = weights(codes)
    s = {
        k: pd.Series(np.asarray(v, float))
        .groupby(np.asarray(code))
        .sum()
        .reindex(codes, fill_value=0)
        .to_numpy()
        for k, v in cols.items()
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        z = f({k: W @ v for k, v in s.items()})
    return float(f({k: v.sum() for k, v in s.items()})), *np.nanpercentile(z, [2.5, 97.5])


POOL = {"standing": "standing reviewers only", "all": "standing and temporary reviewers"}


def share(x: pd.DataFrame) -> dict:
    """Loss and random benchmark as shares of the fit advantage of the panel before, in percent, and their difference."""
    c = {"l": x["loss"], "r": x["rand"], "a": x["adv"]}
    a, lo, hi = paired(c, x["code"], lambda s: 100 * s["l"] / s["a"])
    r, rlo, rhi = paired(c, x["code"], lambda s: 100 * s["r"] / s["a"])
    d, dlo, dhi = paired(c, x["code"], lambda s: 100 * (s["l"] - s["r"]) / s["a"])
    return {
        "loss %": a,
        "lo": lo,
        "hi": hi,
        "random %": r,
        "r_lo": rlo,
        "r_hi": rhi,
        "loss minus random": d,
        "d_lo": dlo,
        "d_hi": dhi,
        "mean loss, fit units": x["loss"].mean(),
        "mean advantage before, fit units": x["adv"].mean(),
    }
