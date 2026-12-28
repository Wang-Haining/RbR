"""Copy the results out of the working folders.

    uv run python -I src/build/export.py [aggregates|tables]      (one part only; both parts when neither is named)

aggregates   tables and printed summaries go to results/ unchanged: the NIH analyses to results/nih, with the test for
             use taken from the runs that compare former members (out/open), and the summaries, counts and estimates of
             BBSRC, MRC and SNSF to results/bbsrc, results/mrc, results/snsf and results/uk_use. Two tables are stacked
             from the funders' own: panel fit as a percentile of the roster (nih/panel_fit/routes/pc_table.csv) and
             opportunity by rank (opportunity_rank/summary_four_funders.csv). The manual review of the institutions of
             team members enters as two counts (nih/copi/review_sample.csv), and nih/data/canon_coverage.txt is the first
             line of the summary of the test for use.
tables       application-level tables go to data/ with every identifier replaced by a code: applications, meetings,
             reviewers, investigators, award serial numbers, institutions and their schools at NIH, applications and
             people at BBSRC, applications at MRC, applications and institutes at SNSF, and the organizations of the
             test for use at BBSRC and MRC. Codes follow the sort order of the identifiers, an institution that is not
             known stays empty, and rows and all other columns are left as they are, so a statistic computed from data/
             equals the one computed from the working tables. Columns that hold names, titles or abstracts are dropped,
             and with them the institute of the highest-fit member at SNSF; the largest tables keep only the columns
             that are read. The tables under data/work/ have the layout of the working folder, so scripts that take
             their paths from paths.py run on them with COI_WORK=data/work. data/manifest.csv lists the tables with
             their rows, columns, bytes and SHA-256. The code book stays in the working folder (codebook.parquet).

With UNIT=school the NIH analyses and tables are taken from the runs that count the institutional tie by school (folders
with the suffix _school), the main analysis. Files with no such run keep the institution as the unit: the yearly counts
of compared applications, which do not depend on it, the coauthorship distances of the outside team members of funded
applications (nih/collab/distance_calibration.csv), and the two tables that the incentive calculation reads
(src/exclusion/model.py), the panel's fit before and after its highest-fit reviewer leaves
(data/nih/panel_fit/panel_fit_by_application.parquet) and the fit of that reviewer from the opportunity table of the
same unit (data/nih/strategic_institution).
"""

import hashlib
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bbsrc_dates as bd  # noqa: E402
from paths import DATA, IN, IN_BBSRC, OUT, OUT_BBSRC, OUT_PAST, RESULTS, ROOT, WORK  # noqa: E402

NIH, BBSRC, MRC, SNSF = RESULTS / "nih", RESULTS / "bbsrc", RESULTS / "mrc", RESULTS / "snsf"
UNIT = os.environ.get("UNIT", "")  # "school": the NIH runs that count the institutional tie by school
U = "_" + UNIT if UNIT else ""
USE_B, USE_ALL = OUT_PAST / f"strategic_B_past{U}", OUT_PAST / f"strategic_B_all_past{U}"
ANALYSIS = [
    "by_section.csv",
    "fig_enrichment.csv",
    "h2.csv",
    "headline.csv",
    "robustness_by_measure.csv",
    "scale_by_year.csv",
    "summary.txt",
    "threshold_bands.csv",
    "threshold_curve.csv",
]
USE = ["hit_rates.csv", "loophole.csv", "summary.txt", "use_test.csv"]
DERIVED = [
    "planted_signal.csv",
    "repeat_collab.csv",
    "seen_unseen.csv",
    "seen_unseen.log",
    "use_bands.csv",
    "use_labels_fixed.csv",
]

# the fit advantage lost at the four funders and the checks on the aimed tie, from the runs by school
ROUTES_NIH, ROUTES_DST = OUT / f"panel_fit_routes{U}", NIH / "panel_fit" / "routes"
FIT_LOSS = [
    (
        bd.ROUTES,
        [
            (f"edge_table{U}.csv", "edge_table.csv"),
            (f"edge_sums{U}.csv", "edge_sums.csv"),
            (f"benchmark_table{U}.csv", "benchmark_table.csv"),
        ],
        ROUTES_DST,
    ),
    (
        bd.ROUTES,
        [
            (f"temp_split{U}.csv", "temp_split.csv"),
            (f"foresight_temp{U}.csv", "foresight_temp.csv"),
            (f"foresight_temp_relative{U}.csv", "foresight_temp_relative.csv"),
        ],
        ROUTES_DST,
    ),
    (bd.ROUTES, ["bbsrc_core_common.csv"], ROUTES_DST),
    (ROUTES_NIH, ["nih_summary.csv"], ROUTES_DST),
    (ROUTES_NIH / "team_check", [("shares.csv", "team_check_shares.csv")], ROUTES_DST),
    (OUT / f"panel_fit_noisy{U}", ["noisy_table.csv"], NIH / "panel_fit" / "noisy_assignment"),
]
# the funders' tables of the panel's percentile of fit (panelfit_pc.py), stacked in this order into one table
PC_TABLES = [
    ROUTES_NIH / "nih_pc_table.csv",
    *(bd.ROUTES / f"{x}_pc_table.csv" for x in ("bbsrc", "mrc", "snsf")),
]

# opportunity by rank at each funder (opportunity_rank.py), one column per funder in this order
RANK_FUNDERS = ["nih", "mrc", "bbsrc", "snsf"]
RANK_SRC, RANK_DST = OUT / "opportunity_rank", RESULTS / "opportunity_rank"

# (source directory, file names, destination directory); a pair of names is (source, destination)
AGGREGATES = [
    (
        OUT / f"analysis_nih_B{U}",
        [*ANALYSIS, "fig_enrichment_collab.csv"],
        NIH / "analysis",
    ),
    (OUT / f"analysis_nih_A{U}", ANALYSIS, NIH / "copi_A" / "analysis"),
    (USE_B, USE, NIH / "strategic"),
    (USE_B / "derived", DERIVED, NIH / "strategic"),
    (USE_B / "derived" / "strategic", ["use_balance.csv"], NIH / "strategic"),
    (OUT_PAST / f"strategic_A_past{U}", USE, NIH / "copi_A" / "strategic"),
    (
        OUT_PAST / f"strategic_B_sym_past{U}",
        ["hit_rates.csv", "summary.txt", "use_test.csv"],
        NIH / "strategic_sym",
    ),
    (USE_ALL, ["summary.txt"], NIH / "strategic_all"),
    (USE_ALL / "derived", ["seen_unseen.csv", "seen_unseen.log"], NIH / "strategic_all"),
    (OUT_PAST / "strategic_B_all_past" / "derived", ["compared_by_year.csv"], NIH / "strategic_all"),
    (OUT / "collab_timing", ["numbers.csv"], NIH / "collab_timing"),
    (OUT / "collab_timing", ["use_flow.csv"], NIH / "flow"),
    # run by school only
    *([(OUT_PAST / "collab_aim", ["summary.csv", "joined.csv"], NIH / "collab_aim")] if U else []),
    (OUT_PAST / "table1", ["table1.csv"], NIH / "table1"),
    (OUT / f"panel_fit_B{U}", ["cross_fit.csv", "temp_summary.txt"], NIH / "panel_fit"),
    *(FIT_LOSS if U else []),  # run by school only
    (OUT / f"rcdc_B{U}", ["robustness.csv", "summary.txt"], NIH / "rcdc"),
    (OUT / "collab_B", ["distance_calibration.csv"], NIH / "collab"),
    (OUT / (f"collab{U}" if U else "collab_B"), ["distance_opportunity.csv"], NIH / "collab"),
    (OUT / f"exante_B{U}", ["summary.txt"], NIH / "exante"),
    (OUT / f"exante_full_B{U}", ["summary.txt"], NIH / "exante_full"),
    # run by school only
    *([(OUT / "use_exante", ["estimates.csv"], NIH / "use_exante")] if U else []),
    *([(OUT / f"collab{U}", ["distance_benchmark.csv"], NIH / "collab")] if U else []),
    (
        OUT,
        [
            "grant_ties_summary.txt",
            "match_check.txt",
            "oa_pick_summary.txt",
            "oa_works_summary.txt",
            "validate_summary.txt",
        ],
        NIH,
    ),
    (OUT, [("app_inst_summary_B.txt", "app_inst_summary.txt"), "data_counts.csv"], NIH / "data"),
    (OUT, [("app_inst_summary_A.txt", "app_inst_summary.txt")], NIH / "copi_A"),
    (IN, ["assemble_summary.txt", "sep_share.txt"], NIH / "data"),
    (WORK / "copi", ["copi_labels_summary.csv", "copi_labels_final_summary.txt"], NIH / "copi"),
    (OUT_BBSRC, ["match_summary.txt"], BBSRC),
    (bd.OUT, ["price_summary.txt", "opportunity_summary.txt", "opportunity_core_summary.txt"], BBSRC),
    (ROOT / "work_mrc" / "out", ["opportunity_summary.txt"], MRC),
    (bd.ROUTES, [("mrc_price_counts.txt", "price_counts.txt")], MRC),
    (
        OUT / "snsf",
        [
            "opportunity_summary.txt",
            ("use_estimates_past.csv", "use_estimates.csv"),
            ("use_summary_past.txt", "use_summary.txt"),
        ],
        SNSF,
    ),
    (bd.ROUTES, [("snsf_price_counts.txt", "price_counts.txt")], SNSF),
    (
        WORK / "uk_unified" / "past",
        [
            ("estimates.csv", "past_estimates.csv"),
            ("seen_unseen_strict.csv", "strict_estimates.csv"),
            "first_time_pool.csv",
        ],
        RESULTS / "uk_use",
    ),
    (OUT / "table1", ["table1_funders.csv"], RESULTS / "table1_funders"),
    (RANK_SRC, [f"{k}_summary.csv" for k in RANK_FUNDERS], RANK_DST),
]

# identifier columns and the kind of thing each one names
APP, MEETING, REVIEWER, INVESTIGATOR = "application", "meeting", "reviewer", "investigator"
INSTITUTION, SCHOOL = "institution", "school"
B_APP, B_PERSON = "bbsrc_application", "bbsrc_person"
M_APP, S_APP, S_UNIT = "mrc_application", "snsf_application", "snsf_institute"
UK_ORG = "uk_organization"
PREFIX = {
    APP: "A",
    MEETING: "M",
    REVIEWER: "R",
    INVESTIGATOR: "P",
    "serial": "S",
    INSTITUTION: "N",
    SCHOOL: "T",
    B_APP: "B",
    B_PERSON: "Q",
    M_APP: "C",
    S_APP: "F",
    S_UNIT: "U",
    UK_ORG: "O",
}

D_NIH, D_BBSRC, D_MRC, D_SNSF = DATA / "nih", DATA / "bbsrc", DATA / "mrc", DATA / "snsf"
D_OUT = DATA / "work" / "out"  # the layout of the working folder
ROUTE = ["variant", "k", "route", "n_eval", "n_base", "n_removed", "fix", "r_fix", "rg_fix", "panel"]
ROUTE += ["roster_mean", "hit"]
ROSTER_UNIT = ["project_num", "cid", "unit", "band", "size5", "pf5", "code", "hit"]
NIH_UNIT = {"project_num": APP, "agenda": MEETING, "cid": INSTITUTION, "uid": SCHOOL}
UK_APP = ("funder", {"BBSRC": B_APP, "MRC": M_APP})  # one column for the applications of both councils
UK_UNIT = ["comparison", "funder", "app", "meeting", "committee", "org", "arm", "band", "size", "n_prof"]
UK_UNIT += ["links", "ex_name", "ex_any", "ex_20", "other_visible", "copi_elsewhere", "coi", "any", "collab"]
NOISY = ["project_num", "variant", "route", "n_removed", "fix", "fix_sd", "r_fix", "r_fix_sd", "rg_fix"]
NOISY += ["rg_fix_sd", "panel", "roster_mean", "sd", "closest_on_panel", "panel_rank"]

# (source file, destination file, {column: kind}, columns to keep or None for all)
TABLES = [
    (
        USE_B / "units.parquet",
        D_NIH / "strategic" / "units.parquet",
        NIH_UNIT,
        None,
    ),
    (
        USE_B / "units_prior.parquet",
        D_NIH / "strategic" / "units_prior.parquet",
        NIH_UNIT,
        None,
    ),
    (
        OUT_PAST / f"strategic_A_past{U}" / "units.parquet",
        D_NIH / "copi_A" / "strategic" / "units.parquet",
        NIH_UNIT,
        None,
    ),
    (
        USE_B / "loophole_by_application.parquet",
        D_NIH / "strategic" / "loophole_by_application.parquet",
        {"project_num": APP},
        None,
    ),
    # the incentive calculation (src/exclusion/model.py) reads the next two, by institution: panel_fit.py has
    # no run by school, and the fit of the highest-fit reviewer, the one column kept of the second, comes from
    # the opportunity table of that unit
    (
        OUT / "panel_fit_B" / "panel_fit_by_application.parquet",
        D_NIH / "panel_fit" / "panel_fit_by_application.parquet",
        {"project_num": APP},
        None,
    ),
    (
        OUT_PAST / "strategic_B_past" / "loophole_by_application.parquet",
        D_NIH / "strategic_institution" / "loophole_by_application.parquet",
        {"project_num": APP},
        ["project_num", "target_dsd"],
    ),
    (
        OUT / f"panel_fit_B{U}" / "temp_by_application.parquet",
        D_NIH / "panel_fit" / "temp_by_application.parquet",
        {"project_num": APP},
        None,
    ),
    (
        OUT / f"exante_B{U}" / "exante_by_application.parquet",
        D_NIH / "exante" / "exante_by_application.parquet",
        {"project_num": APP, "target": REVIEWER},
        None,
    ),
    (
        OUT / f"exante_full_B{U}" / "by_application.parquet",
        D_NIH / "exante_full" / "by_application.parquet",
        {"project_num": APP, "target": REVIEWER},
        None,
    ),
    (
        OUT / f"rcdc_B{U}" / "panel_fit_rcdc.parquet",
        D_NIH / "rcdc" / "panel_fit_rcdc.parquet",
        {"project_num": APP},
        None,
    ),
    (
        OUT / "copi_gap.parquet",
        D_NIH / "copi" / "copi_gap.parquet",
        {
            "project_num": APP,
            "contact_pi": INVESTIGATOR,
            "copi_id": INVESTIGATOR,
            "serial": "serial",
            "contact_cid": INSTITUTION,
        },
        [
            "project_num",
            "serial",
            "due",
            "contact_pi",
            "contact_cid",
            "copi_id",
            "cat",
            "gap_days",
            "oa_linked",
        ],
    ),
    (
        WORK / "copi" / "copi_labels_final.parquet",
        D_NIH / "copi" / "copi_labels_final.parquet",
        {"copi_id": INVESTIGATOR, "cid_A": INSTITUTION, "cid_B": INSTITUTION},
        ["copi_id", "due", "half", "confidence", "cid_B", "known_B", "cid_A", "known_A"],
    ),
    (
        OUT / "validate_v1.csv",
        D_NIH / "validate_v1.csv",
        {"project_num": APP},
        None,
    ),
    (
        OUT / "validate_v2.csv",
        D_NIH / "validate_v2.csv",
        {"project_num": APP, "person": REVIEWER},
        None,
    ),
    (
        IN_BBSRC / "apps.parquet",
        D_BBSRC / "apps.parquet",
        {"app": B_APP},
        ["app", "round", "committee"],
    ),
    (
        bd.OUT / "price_by_application.parquet",
        D_BBSRC / "price_by_application.parquet",
        {"app": B_APP},
        None,
    ),
    (
        bd.OUT / "opportunity_by_application.parquet",
        D_BBSRC / "opportunity_by_application.parquet",
        {"app": B_APP},
        ["app", "round", "committee", "ri", "t_earlier", "r_earlier", "t_other", "r_other", "t_two", "r_two"],
    ),
    (
        bd.OUT / "opportunity_core_by_application.parquet",
        D_BBSRC / "opportunity_core_by_application.parquet",
        {"app": B_APP},
        None,
    ),
    (
        bd.OUT / "pairs.parquet",
        D_BBSRC / "pairs.parquet",
        {"app": B_APP, "person": B_PERSON},
        ["app", "round", "committee", "person", "role", "sim", "inst", "co", "self", "n_prof"],
    ),
    (
        ROOT / "work_mrc" / "out" / "opportunity_by_application.parquet",
        D_MRC / "opportunity_by_application.parquet",
        {"app": M_APP},
        [
            "app",
            "round",
            "committee",
            "complete_board",
            "days_since_meeting",
            "n_scored",
            "n_no_tie",
            "t_earlier",
            "r_earlier",
            "t_two",
            "r_two",
        ],
    ),
    (
        OUT / "snsf" / "opportunity_by_application.parquet",
        D_SNSF / "opportunity_by_application.parquet",
        {"app": S_APP},
        [
            "app",
            "div",
            "t",
            "n_office",
            "n_no_inst_tie",
            "r_office",
            "r_office_group",
            "r_office_disc",
            "n_scored",
            "n_no_tie",
            "target",
            "random",
            "target_group",
            "random_group",
            "target_disc",
            "random_disc",
        ],
    ),
    # cost to the panel: every panel size, set of rosters and route, by application
    (
        ROUTES_NIH / "nih_by_application.parquet",
        D_OUT / ROUTES_NIH.name / "nih_by_application.parquet",
        {"project_num": APP},
        ["project_num", *ROUTE],
    ),
    *[
        (
            bd.ROUTES / f"{funder}_by_application.parquet",
            D_OUT / bd.ROUTES.name / f"{funder}_by_application.parquet",
            {"app": kind},
            columns + ROUTE,
        )
        for funder, kind, columns in (
            ("bbsrc", B_APP, ["app"]),
            ("mrc", M_APP, ["app", "cluster"]),
            ("snsf", S_APP, ["app", "cluster"]),
        )
    ],
    (
        OUT / "strategic_B" / "loophole_by_application.parquet",
        D_OUT / "strategic_B" / "loophole_by_application.parquet",
        {"project_num": APP},
        ["project_num", "code"],
    ),
    (
        OUT / f"panel_fit_noisy{U}" / "noisy_by_application.parquet",
        D_NIH / "panel_fit" / "noisy_by_application.parquet",
        {"project_num": APP},
        NOISY,
    ),
    (
        OUT / "supplementary" / "named_reviewer" / "pools_by_application.parquet",
        D_NIH / "named_reviewer" / "pools_by_application.parquet",
        {"project_num": APP},
        None,
    ),
    # use across funders
    (
        USE_ALL / "units.parquet",
        D_NIH / "strategic_all" / "units.parquet",
        NIH_UNIT,
        None,
    ),
    (
        WORK / "uk_unified" / "past" / "strict_rows.parquet",
        DATA / "uk_use" / "strict_rows.parquet",
        {"app": UK_APP},
        None,
    ),
    (
        WORK / "uk_unified" / "past" / "units.parquet",
        DATA / "uk_use" / "units.parquet",
        {"app": UK_APP, "org": UK_ORG},
        UK_UNIT,
    ),
    (
        OUT / "snsf" / "use_rows_past.parquet",
        D_SNSF / "use_rows.parquet",
        {"GrantNumber": S_APP, "cluster": S_UNIT},
        None,
    ),
    # use, with both groups read from the rosters before the due date
    *[
        (
            OUT / "use_exante" / f"{name}.parquet",
            D_OUT / "use_exante" / f"{name}.parquet",
            {"project_num": APP, "cid": INSTITUTION},
            columns,
        )
        for name, columns in (
            ("main", ROSTER_UNIT),
            ("main_due_fit", ROSTER_UNIT),
            (
                "due",
                [
                    *ROSTER_UNIT,
                    "best_where",
                    "any_standing",
                    "tenure",
                    "on_latest",
                    "seats_1y",
                    "meetings_1y",
                ],
            ),
            ("pairs_prior", ["project_num", "cid", "prior_tie_due"]),
            ("records/due_all_funded", ROSTER_UNIT),
        )
    ],
    # the same pairs with the institution's earlier funding, field and collaboration
    (
        OUT / "use_exante" / "records" / "history.parquet",
        D_OUT / "use_exante" / "records" / "history.parquet",
        {"project_num": APP},
        None,
    ),
    # reviewers made ineligible by the institutions of outside co-PIs
    (
        OUT / "supplementary" / "outside_co_pis" / "events_by_application.parquet",
        D_OUT / "supplementary" / "outside_co_pis" / "events_by_application.parquet",
        {"project_num": APP},
        ["project_num", "code", "a", *(f"d{s}_{v}" for v in ("main", "sure", "loose") for s in ("", "_std"))],
    ),
    (
        OUT / "use_members" / "apps.parquet",
        D_OUT / "use_members" / "apps.parquet",
        {"project_num": APP},
        ["project_num", "due"],
    ),
    (
        OUT / "use_members" / "members_due.parquet",
        D_OUT / "use_members" / "members_due.parquet",
        {"project_num": APP, "person": REVIEWER, "cid": INSTITUTION},
        ["project_num", "person", "vis", "cid", "name_any", "name_else", "where"],
    ),
    (
        OUT / "use_members" / "history.parquet",
        D_OUT / "use_members" / "history.parquet",
        {"project_num": APP, "person": REVIEWER},
        ["project_num", "person", "first_standing"],
    ),
    # ties by fit, and the closeness of candidates and of actual team members in the coauthorship network
    (
        OUT / f"analysis_nih_B{U}" / "enrichment_rows.parquet",
        D_NIH / "analysis" / "enrichment_rows.parquet",
        {"project_num": APP, "agenda": MEETING},
        None,
    ),
    (
        OUT / "school_rule" / "rows.parquet",
        D_OUT / "school_rule" / "rows.parquet",
        {"project_num": APP, "person": REVIEWER},
        [
            "project_num",
            "person",
            "target",
            *(f"{d}_{u}" for d in ("any", "d1", "d2") for u in ("hi", "inst")),
        ],
    ),
    (
        OUT / "school_rule" / "new_reviewers.parquet",
        D_OUT / "school_rule" / "new_reviewers.parquet",
        {"project_num": APP, "person": REVIEWER},
        ["project_num", "person", "applicant_inst", "sim_specter2", "target_sim", "above"],
    ),
    (
        OUT / "school_rule_patch" / "new_reviewer_flags.parquet",
        D_OUT / "school_rule_patch" / "new_reviewer_flags.parquet",
        {"project_num": APP, "person": REVIEWER},
        ["project_num", "person", "sim_specter2", "above", "any_hi", "d1_hi", "d2_hi"],
    ),
    (
        OUT / "collab_B" / "distance_calibration.parquet",
        D_NIH / "collab" / "distance_calibration.parquet",
        {"project_num": APP},
        ["project_num", "linked", "d1", "d2", "d2_nohub"],
    ),
]


def read(path: Path, keep: list | None) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    df = pd.read_parquet(path, columns=keep and [c for c in keep if c != "serial"])
    return df.reset_index() if df.index.name else df  # an identifier stored as the index


def by_kind(df: pd.DataFrame, col: str, kind) -> list:
    """An identifier column as (kind, its values): one kind, or one for the rows of each funder."""
    if isinstance(kind, str):
        return [(kind, df[col])]
    funder, kinds = kind
    return [(k, df.loc[df[funder] == f, col]) for f, k in kinds.items()]


def pc_table() -> int:
    """Stack the funders' percentile tables under one header; returns the one file results/ received."""
    parts = [p.read_text().splitlines() for p in PC_TABLES]
    assert all(x[0] == parts[0][0] for x in parts), "the percentile tables have different columns"
    ROUTES_DST.mkdir(parents=True, exist_ok=True)
    (ROUTES_DST / "pc_table.csv").write_text(
        "\n".join([parts[0][0], *(r for x in parts for r in x[1:])]) + "\n"
    )
    return 1


def rank_table() -> int:
    """The four funders' opportunity by rank side by side; returns the one file results/ received."""
    parts = [
        pd.read_csv(RANK_SRC / f"{k}_summary.csv").set_index("measure")["value"].rename(k)
        for k in RANK_FUNDERS
    ]
    assert all(p.index.equals(parts[0].index) for p in parts), "the opportunity tables have different rows"
    RANK_DST.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, axis=1).to_csv(RANK_DST / "summary_four_funders.csv")
    return 1


def aggregates() -> int:
    """Copy the aggregate files; returns how many files results/ received."""
    n = (pc_table() if U else 0) + rank_table()
    for src, names, dst in AGGREGATES:
        dst.mkdir(parents=True, exist_ok=True)
        for name in names:
            a, b = name if isinstance(name, tuple) else (name, name)
            shutil.copyfile(src / a, dst / b)
            n += 1
    first = (USE_B / "summary.txt").read_text().split("\n", 1)[0]
    (NIH / "data" / "canon_coverage.txt").write_text(first + "\n")

    # the manual review of co-PI institutions: the reviewed sample of high-confidence labels, as counts
    rev = pd.read_excel(
        WORK / "copi" / "copi_institution_review_reviewed.xlsx", sheet_name="Review_unknown", dtype=str
    )
    rev = rev[(rev["priority"] == "3") & (rev["confidence"] == "high")]
    confirmed = int((rev["your_verdict"].fillna("").str.strip().str.lower() == "ok").sum())
    pd.Series({"sampled": len(rev), "confirmed": confirmed}, name="value").rename_axis("key").to_csv(
        NIH / "copi" / "review_sample.csv"
    )
    return n + 2


def tables() -> dict:
    """Write the coded application-level tables, their list and the code book; returns the codes by kind."""
    frames = []
    for src, dst, cols, keep in TABLES:
        df = read(src, keep)
        if "serial" in cols:
            df["serial"] = df["project_num"].str.extract(r"^\d([A-Z0-9]{3}[A-Z]{2}\d{6})")[0]
        frames.append((df, dst, cols, keep))

    values = {}
    for df, _, cols, _ in frames:
        for col, kind in cols.items():
            for k, ids in by_kind(df, col, kind):
                values.setdefault(k, set()).update(str(v) for v in ids.dropna().unique() if v != "")
    codes = {}
    for kind, vals in values.items():
        width = len(str(len(vals)))
        codes[kind] = {v: f"{PREFIX[kind]}{i:0{width}d}" for i, v in enumerate(sorted(vals), 1)}

    files = []
    for df, dst, cols, keep in frames:
        for col, kind in cols.items():
            new = [
                ids.map({v: codes[k][str(v)] if v != "" else v for v in ids.dropna().unique()})
                for k, ids in by_kind(df, col, kind)
            ]
            df[col] = pd.concat(new).reindex(df.index)
        if keep:
            df = df[keep]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.suffix == ".csv":
            df.to_csv(dst, index=False)
        else:
            df.to_parquet(dst, index=False)
        content = dst.read_bytes()
        name = dst.relative_to(DATA).as_posix()
        files.append((name, len(df), df.shape[1], len(content), hashlib.sha256(content).hexdigest()))
    listing = pd.DataFrame(files, columns=["file", "rows", "columns", "bytes", "sha256"])
    listing.sort_values("file").to_csv(DATA / "manifest.csv", index=False)

    book = pd.DataFrame(
        [(kind, v, c) for kind, m in codes.items() for v, c in m.items()],
        columns=["kind", "identifier", "code"],
    )
    book.to_parquet(WORK / "codebook.parquet", index=False)
    return codes


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["aggregates"], ["tables"]), sys.argv[1:]
    if sys.argv[1:] != ["tables"]:
        print(f"aggregates {aggregates()} files")
    if sys.argv[1:] != ["aggregates"]:
        codes = tables()
        print(f"coded tables {len(TABLES)} | " + " | ".join(f"{kind} {len(m)}" for kind, m in codes.items()))
