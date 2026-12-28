"""Shared by the scripts of this folder: folders, resampling weights, the model of the main comparison (src/use_exante/model.py) and the review
group of every study section. Application-level tables stay in TABLES; only counts and estimates go to RESULTS."""

# ruff: noqa: E401, E402, F401, I001

import os, sys
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "use_exante")]
from paths import OUT, ROOT

RESULTS = ROOT / "results" / "supplementary" / "seats_and_sections"
TABLES = OUT / "supplementary" / "seats_and_sections" / "tables"
RESULTS.mkdir(parents=True, exist_ok=True)
import model as M  # the model of the main comparison

SEED, DRAWS, BANDS = 42, 2000, M.BANDS


def weights(n: int, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Resampling counts of n clusters, drawn with replacement."""
    return M.weights(n, draws, seed)


def groups() -> pd.Series:
    """Study section to review group."""
    return pd.read_parquet(TABLES / "section_group.parquet").set_index("code")["irg"]


def effective(n) -> float:
    n = np.asarray(n, float)
    return float(n.sum() ** 2 / (n**2).sum())


def interval(draws: np.ndarray) -> tuple:
    d = draws[np.isfinite(draws)]
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
