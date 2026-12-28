"""Shared by the scripts of this folder: the functions of units.py and model.py, loaded without running units.py, and the folders.

Two tests of recruitment at NIH use the same model. By earlier rosters: an institution is listed when it had a standing reviewer on
the rosters of the year before the due date, and off-roster when its last standing seat was one to three years before that date (due.parquet).
By attendance: the listed institutions are those of the standing reviewers at the review meeting (main.parquet)."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
WORK = Path(os.environ.get("COI_WORK", ROOT / "work"))
RESULTS = ROOT / "results" / "nih" / "use_exante"
KEEP_IN = WORK / "out" / "use_exante" / "records"  # application-level tables, never in results/
KEEP_IN.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(SRC), str(SRC / "use_exante")]

_text = (SRC / "use_exante" / "units.py").read_text()
assert _text.count("\nUNITS.mkdir(") == 1
UN = {"__name__": "units", "__file__": str(SRC / "use_exante" / "units.py")}
exec(compile(_text.split("\nUNITS.mkdir(")[0], "units.py", "exec"), UN)
import model as M  # noqa: E402

import school_units as su  # noqa: E402, F401

STORED = WORK / "out" / "use_exante"
DAY = np.timedelta64(1, "D")
TOP = "1-3"
BANDS = M.BANDS


def equal(x: pd.DataFrame, y: pd.DataFrame) -> dict:
    """Columns of y in which x differs, with the number of rows."""
    assert len(x) == len(y), (len(x), len(y))
    bad = {}
    for c in y.columns:
        a, b = x[c].to_numpy(), y[c].to_numpy()
        eq = (a == b) | (pd.isna(a) & pd.isna(b))
        if not eq.all():
            bad[c] = int((~eq).sum())
    return bad


def wilson(k, n, z=1.959963984540054):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    d = 1 + z**2 / n
    mid, half = (p + z**2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, mid - half, mid + half


def point(U: pd.DataFrame, arms: tuple, extra: tuple = ()) -> float:
    """Adjusted excess per 1,000 institutions in the top band, without an interval (applications already compared)."""
    names, X, app, cnt = M.design(U, arms, M.BANDS, ("size5", "pf5"), extra)
    y = U["hit"].astype(float).to_numpy()
    y = y - (np.bincount(app, weights=y) / cnt)[app]
    return 1000 * float(np.linalg.lstsq(X, y, rcond=None)[0][names.index("on:1-3")])
