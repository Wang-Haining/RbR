"""Reviewer exclusion as an applicant's decision: funding probability with and without the target reviewer.

One application of quality q is scored by three assigned reviewers. Reviewer i with fit f_i (in roster SDs
above the roster median) gives

    s_i = q + bias * f_i + e_i,    e_i ~ N(0, sigma_i^2),    sigma_i = sigma0 * exp(-noise * f_i)

and the application is funded when the mean of the three scores exceeds a cutoff. `bias` and `noise` are
free in sign: bias > 0 means closer reviewers score higher, noise > 0 means closer reviewers score more
precisely. Quality is standard normal across applications, so sigma0 follows from the single-reviewer
reliability rho at f = 0: sigma0^2 = (1 - rho) / rho.

Excluding the target swaps the best-fitting reviewer (f1) for the fourth (f4) with probability `assign`,
the chance that the target would have been one of the three assigned. An applicant may also know that the
target scores them `delta` single-reviewer SDs lower than fit implies. Everything here is closed form.

`fits` gives the fits of each application's panel before and after exclusion, from the coded NIH tables in
data/nih, in roster SDs above the roster median: f1 is the target (the best-fitting reviewer with no fixed
tie) and f4 the reviewer who enters the top three when the target leaves; f2 and f3 are set to their mean,
which the tables give exactly (only their split is not stored). Both tables come from the runs that count
the institutional tie by institution (panel_fit/panel_fit_by_application.parquet and
strategic_institution/loophole_by_application.parquet).
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.special import ndtr as cdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA  # noqa: E402

N = NormalDist()


@dataclass(frozen=True)
class Params:
    bias: float  # score shift per roster SD of fit
    noise: float  # log precision gain per roster SD of fit
    rho: float  # single-reviewer reliability at median fit
    payline: float  # share funded
    assign: float = 1.0  # P(target is one of the three assigned)

    @property
    def sigma0(self):
        return np.sqrt((1 - self.rho) / self.rho)


def panel(fits, p):
    """Mean shift and SD of the mean score of a panel with the given fits (last axis = reviewers)."""
    fits = np.asarray(fits, float)
    k = fits.shape[-1]
    shift = p.bias * fits.mean(-1)
    sd = np.sqrt(((p.sigma0 * np.exp(-p.noise * fits)) ** 2).sum(-1)) / k
    return shift, sd


def cutoff(before, p, grid=2001):
    """Fixed cutoff on the mean score that funds `payline` of applications when nobody excludes."""
    q = np.array([N.inv_cdf(x) for x in (np.arange(grid) + 0.5) / grid])
    shift, sd = (a.mean() for a in panel(before, p))  # typical panel
    lo, hi = -10.0, 10.0
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if cdf((q + shift - c) / sd).mean() > p.payline else (lo, c)
    return c


def p_funded(q, fits, c, p, extra=0.0):
    """`extra` is added to the panel's mean score (a known personal shift of one reviewer, over three)."""
    shift, sd = panel(fits, p)
    return cdf((q + shift + extra - c) / sd)


def gain(q, before, after, p, c=None, delta=0.0):
    """Change in funding probability from excluding the target, in probability units.

    `delta` is how much lower the target scores this applicant than fit alone implies, in SDs of a single
    reviewer's score (negative for a known supporter). It leaves the panel with the target.
    """
    c = cutoff(before, p) if c is None else c
    known = -delta / np.sqrt(p.rho) / before.shape[-1]
    return p.assign * (p_funded(q, after, c, p) - p_funded(q, before, c, p, known))


def fits():
    a = pd.read_parquet(DATA / "nih" / "panel_fit" / "panel_fit_by_application.parquet")
    b = pd.read_parquet(DATA / "nih" / "strategic_institution" / "loophole_by_application.parquet")[
        ["project_num", "target_dsd"]
    ]
    d = a.merge(b, on="project_num").dropna(subset=["gaming_loss", "gaming_margin", "target_dsd"])
    d = d[(d["n_recused"] == 1) & (d["target_dsd"] >= d["gaming_margin"])]  # one swap, target is the top fit
    f1 = d["target_dsd"].to_numpy()
    rest = (3 * d["gaming_margin"].to_numpy() - f1) / 2
    f4 = f1 - 3 * d["gaming_loss"].to_numpy()
    before = np.column_stack([f1, rest, rest])
    after = np.column_stack([f4, rest, rest])
    return before, after, d["reachable"].to_numpy()
