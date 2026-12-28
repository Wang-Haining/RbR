"""Fit of the reviewers ranked first to eighth, for every NIH application (Fig. 1a; the grays in Figs. 1a and 1c).

    COI_SRC=<src/> COI_WORK=<work folder> COPI=B UNIT=school SUPP_OUT=<folder>
    uv run python -I src/supplementary/fit_by_rank/by_application.py

Splits, directions and conditions are those of panelfit_nih.py, whose set-up this script imports (nothing is written
at import). In each evaluation one set of every reviewer's papers ranks the standing reviewers at the meeting who have
no fixed tie, and the other set measures their fit. One row per application:

    n_eval     evaluations, up to 40
    m          mean fit of all standing reviewers with both sets, those with a fixed tie included
    g1 .. g8   fit of the reviewer ranked first to eighth, over the evaluations in which there is one
    a1 .. a4   fit on all papers, of the reviewers ranked first to fourth on all papers

m and g are means over evaluations. Writes SUPP_OUT/by_application.parquet, which holds application numbers."""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ["COI_SRC"])
sys.path[:0] = [str(SRC), str(SRC / "build")]
import panelfit_nih as pn  # noqa: E402

assert pn.UNIT == "school"
DEST = Path(os.environ["SUPP_OUT"])
TOP, SEATS = 8, 4
SIM = pn.IX["sim"].to_numpy(dtype=float)  # fit on all papers
COLS = [
    "project_num",
    "n_eval",
    "m",
    *(f"g{k + 1}" for k in range(TOP)),
    *(f"a{k + 1}" for k in range(SEATS)),
]


def first(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    out[: min(n, len(x))] = x[:n]
    return out


def app(project: str) -> tuple | None:
    rows = pn.groups[project]
    r = rows[pn.kind[rows] == "meet"]
    S, el, standing = np.asarray(pn.S[r]), pn.el_[r], ~pn.tmp_[r]
    out = []
    for j in range(pn.K):
        for a, b in ((pn.IA, pn.IB), (pn.IB, pn.IA)):
            ranks, fit = S[:, a, j], S[:, b, j]
            st = np.isfinite(ranks) & np.isfinite(fit) & standing
            e = el & st
            if st.sum() < 5 or e.sum() < 4:
                continue
            order = np.flatnonzero(e)[np.argsort(-ranks[e], kind="stable")]
            out.append([fit[st].mean(), *first(fit[order], TOP)])
    if not out:
        return None
    every = np.sort(SIM[r][el & standing & np.isfinite(SIM[r])])[::-1]
    return (project, len(out), *np.nanmean(out, 0), *first(every, SEATS))


def chunk(projects: list) -> list:
    return [x for x in map(app, projects) if x is not None]


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    projects = list(pn.groups)
    parts = [projects[i : i + 100] for i in range(0, len(projects), 100)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        rows = [x for part in pool.imap_unordered(chunk, parts) for x in part]
    T = pd.DataFrame(rows, columns=COLS).sort_values("project_num", kind="stable", ignore_index=True)
    T.to_parquet(DEST / "by_application.parquet", index=False)
    print("applications", len(T), "| evaluations", int(T["n_eval"].sum()))
