"""NIH, standing reviewers, panels of three: the cost of each exclusion on common applications.

    uv run python -I src/supplementary/common_sample/common_sample.py ROUTES SECTIONS OUT_DIR [--draws 5000] [--seed 42]

ROUTES is the per-application table of panelfit_nih.py run with UNIT=school; SECTIONS gives each application's
study section. Nothing but OUT_DIR is written.

Routes. collaborator: the reviewers recused as recent collaborators (route A of panelfit_nih.py). institution:
the reviewers recused only for sharing an institution with the applicant team (route B). aimed: the costliest
institution among those that hold a candidate team member (maxc), chosen on the meeting roster (variant main)
or on the rosters of the year before the due date (variant exante_year). random: one of those institutions at
random (cmean). Each loss is the application's mean over its split evaluations, as stored.

Cohorts.
    ed3      collaborator and aimed (meeting roster) both measured
    common   ed3 and aimed (rosters before the due date) measured
    all40    common, and every row that enters (collaborator, the roster mean, aimed and random under both
             rosters) rests on all 40 split evaluations
    with_institution   common and the institution route recuses someone

Denominators. "collaborator base": the fit advantage of the panel before the collaborators are recused
(the collaborator row's panel minus the roster mean of the application's main max row), summed over the
cohort; every route of the cohort is divided by it. "own base": each route divided by the advantage of its
own starting panel.

Intervals. Study sections are resampled with replacement; one set of draws per cohort serves every route and
every contrast of that cohort, so a contrast is the difference inside each draw. Percentile intervals.
Writes gradient_long.csv, paired_diffs.csv, sample_flow.csv and per_draw_check.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("routes", type=Path)
p.add_argument("sections", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

cols = [
    "project_num",
    "variant",
    "k",
    "route",
    "n_eval",
    "n_base",
    "n_removed",
    "fix",
    "panel",
    "roster_mean",
]
d = pd.read_parquet(a.routes, columns=cols)
d = d[
    (d["k"] == "3")
    & d["variant"].isin(["main", "exante_year"])
    & d["route"].isin(["A", "B", "max", "maxc", "cmean"])
]
assert not d.duplicated(["project_num", "variant", "route"]).any()
w = d.pivot(
    index="project_num",
    columns=["variant", "route"],
    values=["fix", "panel", "roster_mean", "n_eval", "n_base", "n_removed"],
)


def col(what: str, variant: str, route: str) -> pd.Series:
    return w[what, variant, route]


t = pd.DataFrame(index=w.index)
rm = col("roster_mean", "main", "max")
for name, route in (("collaborator", "A"), ("institution", "B")):
    ok = (
        (col("n_removed", "main", route) > 0)
        & col("fix", "main", route).notna()
        & col("panel", "main", route).notna()
        & rm.notna()
    )
    t[name] = col("fix", "main", route).where(ok)
    t[name + "_adv"] = (col("panel", "main", route) - rm).where(ok)
    t[name + "_n_eval"], t[name + "_n_base"] = col("n_eval", "main", route), col("n_base", "main", route)
for name, variant in (("meeting", "main"), ("before_due", "exante_year")):
    ok = (
        col("fix", variant, "maxc").notna()
        & col("panel", variant, "maxc").notna()
        & col("roster_mean", variant, "maxc").notna()
    )
    t["aimed_" + name] = col("fix", variant, "maxc").where(ok)
    t["random_" + name] = col("fix", variant, "cmean").where(ok)
    t["aimed_" + name + "_adv"] = (col("panel", variant, "maxc") - col("roster_mean", variant, "maxc")).where(
        ok
    )
    t["aimed_" + name + "_n_eval"] = col("n_eval", variant, "maxc")
    t["random_" + name + "_n_eval"] = col("n_eval", variant, "cmean")
t["max_n_eval"] = col("n_eval", "main", "max")
sec = (
    pd.read_parquet(a.sections, columns=["project_num", "code"])
    .drop_duplicates("project_num")
    .set_index("project_num")["code"]
)
t["section"] = sec.reindex(t.index)

has = {k: t[k].notna() for k in ("collaborator", "institution", "aimed_meeting", "aimed_before_due")}
ed3 = has["collaborator"] & has["aimed_meeting"]
common = ed3 & has["aimed_before_due"]
assert t.loc[common, ["random_meeting", "random_before_due"]].notna().all().all()
n40 = [
    "collaborator_n_eval",
    "collaborator_n_base",
    "max_n_eval",
    "aimed_meeting_n_eval",
    "random_meeting_n_eval",
    "aimed_before_due_n_eval",
    "random_before_due_n_eval",
]
all40 = common & (t[n40] == 40).all(axis=1)
with_inst = common & has["institution"]
cohorts = {"ed3": ed3, "common": common, "all40": all40, "with_institution": with_inst}
assert t.loc[ed3 | common, "section"].notna().all()

flow = [
    ("applications with a panel of three (main max row)", int(col("fix", "main", "max").notna().sum())),
    ("collaborator route recuses someone", int(has["collaborator"].sum())),
    ("institution route recuses someone", int(has["institution"].sum())),
    ("aimed, meeting roster, measured", int(has["aimed_meeting"].sum())),
    ("aimed, rosters before the due date, measured", int(has["aimed_before_due"].sum())),
    ("ed3: collaborator and aimed (meeting)", int(ed3.sum())),
    ("ed3 without aimed (before the due date)", int((ed3 & ~has["aimed_before_due"]).sum())),
    ("common", int(common.sum())),
    (
        "common, collaborator row on fewer than 40 evaluations",
        int((common & ~((t["collaborator_n_eval"] == 40) & (t["collaborator_n_base"] == 40))).sum()),
    ),
    (
        "common, an aimed, random or roster-mean row on fewer than 40",
        int((common & ~(t[n40[2:]] == 40).all(axis=1)).sum()),
    ),
    ("all40", int(all40.sum())),
    ("with_institution: common and institution", int(with_inst.sum())),
    (
        "collaborator and institution both recuse someone (any aim)",
        int((has["collaborator"] & has["institution"]).sum()),
    ),
    (
        "with_institution and all 40 evaluations on every row incl. institution",
        int((with_inst & all40 & (t["institution_n_eval"] == 40)).sum()),
    ),
]
pd.DataFrame(flow, columns=["step", "applications"]).to_csv(a.out / "sample_flow.csv", index=False)

ROUTES = {  # name -> (loss column, own advantage column, pool, roster the choice is made on, route)
    "collaborator": ("collaborator", "collaborator_adv", "standing", "meeting", "collaborators recused"),
    "aimed_meeting": ("aimed_meeting", "aimed_meeting_adv", "standing", "meeting", "aimed institution"),
    "random_meeting": (
        "random_meeting",
        "aimed_meeting_adv",
        "standing",
        "meeting",
        "random candidate institution",
    ),
    "aimed_before_due": (
        "aimed_before_due",
        "aimed_before_due_adv",
        "standing",
        "year before the due date",
        "aimed institution",
    ),
    "random_before_due": (
        "random_before_due",
        "aimed_before_due_adv",
        "standing",
        "year before the due date",
        "random candidate institution",
    ),
    "institution": ("institution", "institution_adv", "standing", "meeting", "team institutions recused"),
}
CONTRASTS = [
    ("aimed_meeting", "collaborator"),
    ("aimed_before_due", "collaborator"),
    ("aimed_meeting", "aimed_before_due"),
    ("aimed_meeting", "random_meeting"),
    ("aimed_before_due", "random_before_due"),
    ("random_meeting", "random_before_due"),
    ("aimed_meeting", "institution"),
    ("aimed_before_due", "institution"),
    ("collaborator", "institution"),
]
long, diffs, check = [], [], []
for cname, mask in cohorts.items():
    z = t[mask]
    names = [r for r in ROUTES if z[ROUTES[r][0]].notna().all()]
    num = [ROUTES[r][0] for r in names]
    den = list(dict.fromkeys(ROUTES[r][1] for r in names))
    S = z.groupby("section", sort=True)[num + den].sum()
    G = len(S)
    rng = np.random.default_rng(a.seed)
    C = np.zeros((a.draws, G))  # how often each section enters each draw
    for i in range(
        0, a.draws, 128
    ):  # the batches of 128 follow coi_gradient.py so that both use the same draws
        ix = rng.integers(0, G, size=(min(128, a.draws - i), G))
        for j, row in enumerate(ix):
            C[i + j] = np.bincount(row, minlength=G)
    B = pd.DataFrame(C @ S.to_numpy(), columns=S.columns)  # resampled sums
    tot = S.sum()
    base, bbase = tot["collaborator_adv"], B["collaborator_adv"]
    assert (bbase > 0).all() and all((B[c] > 0).all() for c in den)
    check.append(
        f"{cname}: applications {len(z)}, sections {G}, draws {a.draws}, first draw section counts sum"
        f" {int(C[0].sum())}"
    )
    for r in names:
        lo_col, own, pool, roster, route = ROUTES[r]
        for dn, dv, bd in (("collaborator base", base, bbase), ("own base", tot[own], B[own])):
            est, bs = 100 * tot[lo_col] / dv, 100 * B[lo_col] / bd
            lo, hi = np.percentile(bs, [2.5, 97.5])
            long.append(
                dict(
                    cohort=cname,
                    n=len(z),
                    n_sections=G,
                    pool=pool,
                    roster=roster,
                    route=route,
                    key=r,
                    denominator_kind=dn,
                    numerator=tot[lo_col],
                    denominator=dv,
                    estimate=est,
                    lower=lo,
                    upper=hi,
                    unit="% of fit advantage",
                    mean_loss_per_application=tot[lo_col] / len(z),
                )
            )
    for left, right in CONTRASTS:
        if left not in names or right not in names:
            continue
        ll, rr = ROUTES[left][0], ROUTES[right][0]
        est, bs = 100 * (tot[ll] - tot[rr]) / base, 100 * (B[ll] - B[rr]) / bbase
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ratio, br = tot[ll] / tot[rr], B[ll] / B[rr]
        rlo, rhi = np.percentile(br, [2.5, 97.5])
        diffs.append(
            dict(
                cohort=cname,
                n=len(z),
                n_sections=G,
                left=left,
                right=right,
                denominator_kind="collaborator base",
                raw_difference_sum=tot[ll] - tot[rr],
                raw_difference_mean=(tot[ll] - tot[rr]) / len(z),
                left_estimate=100 * tot[ll] / base,
                right_estimate=100 * tot[rr] / base,
                difference=est,
                lower=lo,
                upper=hi,
                unit="percentage points of fit advantage",
                ratio_of_losses=ratio,
                ratio_lower=rlo,
                ratio_upper=rhi,
                share_of_draws_above_zero=float((bs > 0).mean()),
            )
        )
pd.DataFrame(long).assign(draws=a.draws, seed=a.seed).to_csv(a.out / "gradient_long.csv", index=False)
pd.DataFrame(diffs).assign(draws=a.draws, seed=a.seed).to_csv(a.out / "paired_diffs.csv", index=False)
(a.out / "per_draw_check.txt").write_text("\n".join(check) + "\n")
pd.set_option("display.width", 250)
print(pd.DataFrame(flow, columns=["step", "applications"]).to_string(index=False))
L = pd.DataFrame(long)
print(
    L[["cohort", "n", "n_sections", "key", "denominator_kind", "estimate", "lower", "upper"]]
    .round(3)
    .to_string(index=False)
)
print(
    pd.DataFrame(diffs)[
        ["cohort", "left", "right", "difference", "lower", "upper", "raw_difference_mean", "ratio_of_losses"]
    ]
    .round(4)
    .to_string(index=False)
)
