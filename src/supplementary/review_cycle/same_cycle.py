"""The NIH estimates of Figs. 2 and 5 and Supplementary Fig. 1 and of the two tests of recruitment on the applications whose review cycle is the
same by both readings of cycles.py.

    uv run python -I src/supplementary/review_cycle/same_cycle.py

Keeps, in the per-application tables behind them, the applications with the same cycle by award
dates and by application number, and runs the scripts of the main analysis on them unchanged. The reduced
tables go to work/out/supplementary/review_cycle/work/, which has the layout of work/ and is the COI_WORK of
these runs. No application is moved to another meeting.

Writes results/supplementary/review_cycle/estimates.csv. The columns all_* are the estimates of the paper,
read from their files in results/; the columns same_* are those of the applications with the same cycle. The
rates by attendance on these applications and the intervals of the opportunity are in none of those files and are
computed here for both. Rates have Wilson intervals; all other intervals resample study sections as in the
main analysis.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from paths import OUT, RESULTS  # noqa: E402

WORK = OUT / "supplementary/review_cycle/work"
S, TABLES = WORK / "out", RESULTS / "supplementary/review_cycle"
ROUTES = "panel_fit_routes_school/nih_by_application.parquet"
SECTIONS = "strategic_B/loophole_by_application.parquet"
POOLS = "supplementary/named_reviewer/pools_by_application.parquet"
OPPORTUNITY = "open/strategic_B_past_school/loophole_by_application.parquet"
UNITS = "open/strategic_B_past_school/units.parquet"  # by attendance: applications with an outside co-PI
UNITS_ALL = "open/strategic_B_all_past_school/units.parquet"  # by attendance: all funded applications
NIH = [ROUTES, SECTIONS, POOLS, OPPORTUNITY, UNITS, UNITS_ALL]
NIH += [f"use_exante/{t}.parquet" for t in ("pairs_prior", "main", "main_due_fit", "due")]
NIH += [f"use_members/{t}.parquet" for t in ("apps", "members_due", "history")]
OTHERS = [f"panel_fit_routes_pub/{f}_by_application.parquet" for f in ("bbsrc", "mrc", "snsf")]
DRAWS = 2000

# ---- the reduced tables; panelfit_edge.py reads the other funders in the same run, so theirs are linked
cycles = pd.read_parquet(OUT / "supplementary/review_cycle/cycles.parquet")
same = cycles.loc[cycles["by_dates"] == cycles["by_number"], "project_num"]
for t in (*NIH, *OTHERS):
    (S / t).parent.mkdir(parents=True, exist_ok=True)
    (S / t).unlink(missing_ok=True)
    if t in OTHERS:
        (S / t).symlink_to((OUT / t).resolve())
        continue
    x = pq.read_table(OUT / t)
    x = x.filter(pc.is_in(x["project_num"], value_set=pa.array(same, x.schema.field("project_num").type)))
    pq.write_table(x, S / t)
    del x

# ---- the scripts of the main analysis
common, named, use = (S / "supplementary" / f for f in ("common_sample", "named_reviewer", "use"))
use.mkdir(exist_ok=True)
runs = [
    ("panelfit_edge.py",),
    ("panelfit_foresight_temp.py",),
    ("supplementary/common_sample/common_sample.py", S / ROUTES, S / SECTIONS, common),
    ("supplementary/named_reviewer/named_full.py", S / POOLS, S / SECTIONS, named),
    ("local/use_test_from_units.py", S / UNITS, use),
    ("use_seen_unseen.py", S / UNITS_ALL, use / "seen_unseen.csv"),
    ("use_exante/estimates.py",),
]
env = os.environ | {"COI_WORK": str(WORK), "UNIT": "school"}
jobs = []
for script, *args in runs:
    log = (WORK / (Path(script).stem + ".log")).open("w")
    cmd = [sys.executable, "-I", str(SRC / script), *map(str, args)]
    jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
failed = [r[0] for r, j in zip(runs, jobs, strict=True) if j.wait()]
assert not failed, f"{failed}: see the logs in {WORK}"

# ---- the table: (all applications, applications with the same cycle), each (n, estimate, lower, upper)
rows = []


def add(item: str, estimate: str, unit: str, *values: tuple) -> None:
    names = [f"{p}_{c}" for p in ("all", "same") for c in ("applications", "estimate", "lower", "upper")]
    rows.append(
        {"item": item, "estimate": estimate, "unit": unit} | dict(zip(names, sum(values, ()), strict=True))
    )


def read(published: str, reduced: Path, where: dict, columns: list) -> list:
    """The one row that `where` selects, in the file of results/ and in that of the reduced run."""
    out = []
    for f in (RESULTS / published, reduced):
        t = pd.read_csv(f)
        t = t[np.logical_and.reduce([t[k] == v for k, v in where.items()])]
        assert len(t) == 1, (f, where)
        out.append(tuple(t[columns].iloc[0]))
    return out


LOST = "% of the fit advantage lost"
for route, name in (
    ("maxc", "targeted institutional exclusion"),
    ("maxc_random", "random institution, same applications"),
    ("A", "ordinary collaborator exclusion"),
    ("A_random", "random reviewers, same number as the collaborators"),
    ("B", "ordinary institutional exclusion"),
    ("B_random", "random reviewers, same number as at the institution"),
):
    w = {"funder": "NIH", "variant": "main", "k": 3, "route": route}
    f = ("nih/panel_fit/routes/edge_table.csv", S / "panel_fit_routes_pub/edge_table_school.csv")
    add("Fig. 2a", name, LOST, *read(*f, w, ["n", "pct", "lo", "hi"]))
for key, name in (
    ("random_before_due", "random institution, earlier rosters only"),
    ("random_meeting", "random institution, meeting roster known"),
    ("aimed_before_due", "targeted institution, earlier rosters only"),
    ("aimed_meeting", "targeted institution, meeting roster known"),
    ("collaborator", "ordinary collaborator exclusion"),
):
    w = {"cohort": "common", "key": key, "denominator_kind": "collaborator base"}
    f = ("supplementary/common_sample/gradient_long.csv", common / "gradient_long.csv")
    add("Supplementary Fig. 1", name, LOST, *read(*f, w, ["n", "estimate", "lower", "upper"]))
for rank, who in (("1", "highest-fit"), ("2", "second"), ("3", "third"), ("random", "random")):
    for pool, measure, step in (
        ("standing", "1 unit holds a candidate", "candidate at the institution"),
        ("standing", "2 and listed at the meeting", "candidate, and the reviewer attended"),
        ("standing and temporary", "5 and removed from the panel", "recruitment excludes the reviewer"),
    ):
        w = {"naming": "other half", "layer": "any", "rank": rank, "pool": pool, "measure": measure}
        f = ("supplementary/named_reviewer/named_full_long.csv", named / "named_full_long.csv")
        values = read(*f, w, ["n", "estimate", "lower", "upper"])
        add("Fig. 2c", f"{who} reviewer on earlier rosters: {step}", "% of applications", *values)
for case, name in (
    ("main", "meeting roster known, standing reviewers"),
    ("temp", "meeting roster known, standing and temporary reviewers"),
    ("exante_year", "earlier rosters only, standing reviewers"),
    ("exante_year_temp", "earlier rosters only, standing and temporary reviewers"),
):
    w = {"sample": "common", "variant": case}
    f = ("nih/panel_fit/routes/foresight_temp.csv", S / "panel_fit_routes_pub/foresight_temp_school.csv")
    add("Fig. 5c", name, LOST, *read(*f, w, ["n", "aimed", "aimed_lo", "aimed_hi"]))


def compared(path: Path) -> pd.DataFrame:
    """The units of the applications with both a listed (or new) and an off-roster institution, as in lpm()."""
    u = pd.read_parquet(path, columns=["project_num", "unit", "band", "hit"])
    off = u["unit"].eq("off").groupby(u["project_num"])
    return u[off.transform("any") & ~off.transform("all")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 1000 * p, 1000 * (c - h), 1000 * (c + h)


units, units_all = ([compared(o / f) for o in (OUT, S)] for f in (UNITS, UNITS_ALL))
size, size_all = ([(u["project_num"].nunique(),) for u in v] for v in (units, units_all))


def rate(u: pd.DataFrame, group: str, band: str) -> tuple:
    hit = u.loc[(u["unit"] == group) & (u["band"] == band), "hit"]
    return wilson(int(hit.sum()), len(hit))


BANDS = ("1-3", "4-10", "11+")
ATTENDANCE = "Extended Data Table 4, by attendance"
for group, name in (("on", "listed"), ("off", "off-roster")):
    for band in BANDS:
        values = [n + rate(u, group, band) for n, u in zip(size, units, strict=True)]
        add(
            ATTENDANCE,
            f"{name} institutions with a co-PI, fit rank {band}",
            "per 1,000 institutions",
            *values,
        )
for band in BANDS:
    f = ("nih/strategic/use_test.csv", use / "use_test.csv")
    values = read(*f, {"term": f"on:{band}"}, ["beta_per_1000", "lo", "hi"])
    values = [n + v for n, v in zip(size, values, strict=True)]
    add(ATTENDANCE, f"adjusted excess, fit rank {band}", "per 1,000 institutions", *values)
f = ("nih/strategic_all/seen_unseen.csv", use / "seen_unseen.csv")
values = read(*f, {"model": "against off-roster", "term": "on:1-3"}, ["per_1000", "lo", "hi"])
name = "adjusted excess, all funded applications, fit rank 1-3"
add(ATTENDANCE, name, "per 1,000 institutions", *(n + v for n, v in zip(size_all, values, strict=True)))
values = [tuple(100 * x / rate(u, "on", "1-3")[0] for x in v) for u, v in zip(units_all, values, strict=True)]
unit = "% of the rate at listed institutions"
add(ATTENDANCE, name, unit, *(n + v for n, v in zip(size_all, values, strict=True)))


def opportunity(o: Path, column: str) -> tuple:
    t = pd.read_parquet(o / OPPORTUNITY, columns=["code", column])
    s = t.groupby("code")[column].agg(["sum", "size"]).to_numpy(float)
    b = s[np.random.default_rng(42).integers(0, len(s), size=(DRAWS, len(s)))].sum(1)
    return len(t), 100 * t[column].mean(), *np.percentile(100 * b[:, 0] / b[:, 1], [2.5, 97.5])


for column, name in (
    ("reachable", "candidate at the institution of the highest-fit reviewer"),
    ("reachable_random_untied", "candidate at the institution of a random reviewer"),
):
    add("Extended Data Fig. 5a", name, "% of applications", *(opportunity(o, column) for o in (OUT, S)))
for item, key, name in (
    (
        "Fig. 4b",
        "roster before the due date",
        "adjusted excess, both groups from rosters before the due date",
    ),
    (
        "Service at the meeting",
        "did not sit minus sat",
        "listed institutions, reviewer did not sit minus sat",
    ),
):
    f = ("nih/use_exante/estimates.csv", S / "use_exante/estimates.csv")
    cols = ["applications", "per_1000_institutions", "institutions_lo", "institutions_hi"]
    add(item, name, "per 1,000 institutions", *read(*f, {"key": key}, cols))

T = pd.DataFrame(rows).astype({"all_applications": int, "same_applications": int})
T.round(6).to_csv(TABLES / "estimates.csv", index=False)
print(T.round(2).to_string(index=False))
