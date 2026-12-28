"""Opportunity and cost at MRC and SNSF when a coauthored paper counts as a tie for five years.

    uv run python -I src/supplementary/coauthor_window/five_years.py

Lays out work/out/supplementary/coauthor_window/run/ as a second root of the repository: a copy of src/, links
to the working tables, and the pairs of MRC and SNSF with the five-year flag of pairs.py in place of the
three-year one. The scripts of the main analysis run there unchanged.

Writes results/supplementary/coauthor_window/estimates.csv. The columns three_* are the estimates of the paper
and the columns five_* those with the longer window. The cost is that of panels of three (panelfit_edge.py,
whose intervals resample meetings). The opportunity is computed here from the per-application tables, with
intervals from 2,000 resamples of meetings (seed 42).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from paths import OUT, RESULTS, ROOT, WORK_BBSRC  # noqa: E402

PAIRS, TABLES = (d / "supplementary/coauthor_window" for d in (OUT, RESULTS))
RUN = PAIRS / "run"
DRAWS = 2000

# ---- the second root; what the scripts write goes into its own folders
if RUN.exists():
    shutil.rmtree(RUN)
shutil.copytree(SRC, RUN / "src", ignore=shutil.ignore_patterns("__pycache__"))
links = {
    f"work/out/{t}.parquet": OUT / f"{t}.parquet"
    for t in (
        "panel_fit_routes_school/nih_by_application",
        "panel_fit_routes_pub/bbsrc_by_application",
        "strategic_B/loophole_by_application",
    )
}
links["work_bbsrc"] = WORK_BBSRC
for t in ("mrc/in", "mrc/gtr", "snsf/raw", "snsf/out", "snsf/fit/out/valid_pairs.parquet"):
    links[f"work_{t}"] = ROOT / f"work_{t}"
for f in ("mrc", "snsf"):
    for t in ("in", "out_split/split_scores.npy"):
        links[f"work_{f}/fit/{t}"] = ROOT / f"work_{f}/fit/{t}"
for new, old in links.items():
    (RUN / new).parent.mkdir(parents=True, exist_ok=True)
    (RUN / new).symlink_to(old.resolve(strict=True))
for f in ("mrc", "snsf"):
    three = pd.read_parquet(ROOT / f"work_{f}/fit/out/use_pairs_all.parquet")
    five = pd.read_parquet(PAIRS / f"{f}_pairs.parquet")
    assert five.drop(columns=["co", "sim"]).equals(three.drop(columns=["co", "sim"]))
    for t in ("out/use_pairs_all.parquet", "out_split/split_index.parquet"):
        (RUN / f"work_{f}/fit/{t}").parent.mkdir(exist_ok=True)
        three.assign(co=five["co"]).to_parquet(RUN / f"work_{f}/fit/{t}", index=False)

# ---- the scripts of the main analysis
env = os.environ | {
    "COI_WORK": str(RUN / "work"),
    "COI_WORK_BBSRC": str(RUN / "work_bbsrc"),
    "UNIT": "school",
}
for step in (
    [("mrc_opportunity.py",), ("snsf_opportunity.py",)],
    [("panelfit_funders.py", "mrc"), ("panelfit_funders.py", "snsf")],
    [("panelfit_edge.py",)],
):
    jobs = []
    for script, *args in step:
        log = (RUN / ("_".join([Path(script).stem, *args]) + ".log")).open("w")
        cmd = [sys.executable, "-I", str(RUN / "src" / script), *args]
        jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    failed = [s[0] for s, j in zip(step, jobs, strict=True) if j.wait()]
    assert not failed, f"{failed}: see the logs in {RUN}"


# ---- the table: (three years, five years), each (n, estimate, lower, upper)
def opportunity(path: Path, column: str, meeting: list[str]) -> tuple:
    d = pd.read_parquet(path).dropna(subset=[column])
    s = d.groupby(meeting)[column].agg(["sum", "size"]).to_numpy(float)
    b = s[np.random.default_rng(42).integers(0, len(s), size=(DRAWS, len(s)))].sum(1)
    return len(d), 100 * d[column].mean(), *np.percentile(100 * b[:, 0] / b[:, 1], [2.5, 97.5])


edge = [pd.read_csv(RESULTS / "nih/panel_fit/routes/edge_table.csv")]
edge.append(pd.read_csv(RUN / "work/out/panel_fit_routes_pub/edge_table_school.csv"))
edge = [t[(t["variant"] == "all") & (t["k"] == 3)].set_index(["funder", "route"]) for t in edge]
rows = []
for funder, table, meeting, columns in (
    ("MRC", "work_mrc/out", ["round", "committee"], ("t_two", "r_two")),
    ("SNSF", "work/out/snsf", ["div", "t"], ("target", "random")),
):
    paths = [r / table / "opportunity_by_application.parquet" for r in (ROOT, RUN)]
    for column, who in zip(columns, ("the highest-fit reviewer", "a random reviewer"), strict=True):
        name = f"opportunity: candidate at the institution of {who}"
        rows.append((funder, name, "% of applications", *(opportunity(p, column, meeting) for p in paths)))
    for route, name in (
        ("maxc", "targeted institutional exclusion"),
        ("maxc_random", "random institution, same applications"),
        ("A", "ordinary collaborator exclusion"),
        ("A_random", "random reviewers, same number as the collaborators"),
        ("B", "ordinary institutional exclusion"),
        ("B_random", "random reviewers, same number as at the institution"),
    ):
        values = [tuple(t.loc[(funder, route), ["n", "pct", "lo", "hi"]]) for t in edge]
        rows.append((funder, f"cost: {name}", "% of the fit advantage lost", *values))
names = [f"{p}_{c}" for p in ("three", "five") for c in ("applications", "estimate", "lower", "upper")]
T = pd.DataFrame([(*r[:3], *r[3], *r[4]) for r in rows], columns=["funder", "estimate", "unit", *names])
T = T.astype({"three_applications": int, "five_applications": int})
TABLES.mkdir(parents=True, exist_ok=True)
T.round(6).to_csv(TABLES / "estimates.csv", index=False)
print(T.round(2).to_string(index=False))
