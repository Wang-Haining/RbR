"""First joint papers of PIs and reviewers around the due date: timing, age and thickness of the tie.

    uv run python -I src/collab_timing_fit.py

Reads work/out/collab_timing/pairs.parquet and counts.parquet (src/build/collab_timing.py) and keeps the
applications of the use test on all funded applications (paper_sample.csv: applications with a listed and an
off-roster institution in work/out/open/strategic_B_all_past/units.parquet and a meeting before 2025;
SAMPLE=none keeps every application). Listed reviewers could be recused by a new tie; off-roster reviewers
(former standing members, absent from the meeting) could not. Intervals resample study sections (2,000 resamples, seed 42). Writes summary.txt, numbers.csv and
profile.csv to work/out/collab_timing.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT  # noqa: E402

D = OUT / "collab_timing"
P = pd.read_parquet(D / "pairs.parquet")
C = pd.read_parquet(D / "counts.parquet")
END = os.environ.get(
    "END", "2024-12-31"
)  # meetings before 2025, whose year after the meeting the paper data cover; END=all keeps every meeting
if END != "all":
    P, C = P[P["mdate"] <= END].copy(), C[C["mdate"] <= END].copy()
SAMPLE = os.environ.get("SAMPLE", "paper")
N0 = len(C)
if SAMPLE != "none":
    keep = set(pd.read_csv(D / "paper_sample.csv")["project_num"])
    P, C = P[P["project_num"].isin(keep)].copy(), C[C["project_num"].isin(keep)].copy()
PALL = P.copy()  # the bound keeps papers dated January 1
P = P[~P["first_jan1"]].copy()  # year-only dates
P["day1"] = pd.to_datetime(P["first"]).dt.day == 1  # many journal dates are recorded as the first of a month
LOG, NUM = [], []
rng = np.random.default_rng(42)
codes = np.array(sorted(C["code"].unique()))
B = 2000
draws = [rng.choice(len(codes), len(codes)) for _ in range(B)]


def say(s=""):
    LOG.append(s)
    print(s)


def by_code(d, num, den):
    """Per study section and group: sums of a numerator and a denominator column."""
    g = d.groupby(["code", "group"])[[num, den]].sum().unstack("group").reindex(codes).fillna(0)
    return {
        k: (
            (g[num, k].to_numpy(), g[den, k].to_numpy())
            if (num, k) in g
            else (np.zeros(len(codes)), np.zeros(len(codes)))
        )
        for k in ("listed", "off")
    }


def contrast(d, num, den, label, scale=100.0, unit="%", key=None):
    """Share (num/den) by group and the listed minus off-roster difference, with a study-section interval."""
    s = by_code(d, num, den)
    est = {k: scale * s[k][0].sum() / max(s[k][1].sum(), 1) for k in s}
    bs = []
    for ix in draws:
        v = [scale * s[k][0][ix].sum() / max(s[k][1][ix].sum(), 1) for k in ("listed", "off")]
        bs.append(v[0] - v[1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if key:
        NUM.append(
            (
                key,
                int(s["listed"][0].sum()),
                int(s["listed"][1].sum()),
                int(s["off"][0].sum()),
                int(s["off"][1].sum()),
                est["listed"],
                est["off"],
                est["listed"] - est["off"],
                lo,
                hi,
            )
        )
    say(
        f"{label}: listed {est['listed']:.2f}{unit} ({int(s['listed'][0].sum()):,} of"
        f" {int(s['listed'][1].sum()):,}) | off-roster {est['off']:.2f}{unit} ({int(s['off'][0].sum()):,} of"
        f" {int(s['off'][1].sum()):,}) | difference {est['listed'] - est['off']:+.2f} (95% CI {lo:+.2f} to"
        f" {hi:+.2f})"
    )


say(f"meetings {C['mdate'].min().date()} to {C['mdate'].max().date()}")
say(f"applications before the sample restriction {N0:,}")
say(
    f"applications {len(C):,} | study sections {len(codes)} | pairs: listed {C['n_listed'].sum():,},"
    f" off-roster {C['n_off'].sum():,}"
)
say(
    "pairs with a joint paper of at most 20 authors (year-only dates dropped): listed"
    f" {(P['group'] == 'listed').sum():,}, off-roster {(P['group'] == 'off').sum():,}"
)

say("\n== 1. Timing: the first joint paper in the year before the due date")
P["one"] = 1
for nm, sub in (
    ("first joint paper is a preprint", P[P["first_preprint"]]),
    ("articles and preprints not dated the first of a month", P[~P["day1"]]),
    ("articles and preprints, all dates", P),
    ("first joint paper is an article", P[~P["first_preprint"]]),
):
    y = sub[(sub["t"] <= 0) & (sub["t"] >= -365)].copy()
    for w in (30, 90):
        y["in"] = (y["t"] >= -w).astype(int)
        contrast(
            y, "in", "one", f"{nm}, last {w} days (uniform {100 * (w + 1) / 366:.1f}%)", key=f"share{w}|{nm}"
        )
say("the same windows one year earlier (the first joint paper 13 to 24 months before the due date)")
for nm, sub in (("articles and preprints", P), ("first joint paper is a preprint", P[P["first_preprint"]])):
    y = sub[(sub["t"] <= -365) & (sub["t"] >= -730)].copy()
    for w in (30, 90):
        y["in"] = (y["t"] >= -365 - w).astype(int)
        contrast(y, "in", "one", f"{nm}, placebo {w} days")

say("\n== 2. Rate: first joint papers per 10,000 pairs")
RATE = {}
R = C.melt(
    id_vars=["project_num", "code"], value_vars=["n_listed", "n_off"], var_name="group", value_name="pairs"
)
R["group"] = R["group"].map({"n_listed": "listed", "n_off": "off"})
R = R.groupby(["code", "group"], as_index=False)["pairs"].sum()
for nm, sub in (("articles and preprints", P), ("preprint first", P[P["first_preprint"]])):
    tm_ = (sub["mdate"] - sub["due"]).dt.days
    for lo_, hi_, lab in (
        (-30, 0, "last 30 days"),
        (-90, 0, "last 90 days"),
        (-365, -91, "days 365 to 91 before"),
        (-365, 0, "the year before the due date"),
        (None, None, "between the due date and the meeting"),
        (0, 365, "the year after the meeting (a new tie can no longer recuse)"),
    ):
        if lo_ is None:
            e = sub[(sub["t"] > 0) & (sub["t"] < tm_)]
        elif lo_ == 0:
            e = sub[(sub["t"] > tm_) & (sub["t"] <= tm_ + 365)]
        else:
            e = sub[(sub["t"] >= lo_) & (sub["t"] <= hi_)]
        e = e.groupby(["code", "group"]).size().rename("ev").reset_index()
        m = R.merge(e, how="left").fillna({"ev": 0})
        contrast(m, "ev", "pairs", f"{nm}, {lab}", scale=1e4, unit=" per 10,000", key=f"rate|{nm}|{lab}")
        RATE[nm, lab] = m

for nm in ("articles and preprints", "preprint first"):
    pre, post = (
        RATE[nm, "the year before the due date"],
        RATE[nm, "the year after the meeting (a new tie can no longer recuse)"],
    )
    sp, sq = by_code(pre, "ev", "pairs"), by_code(post, "ev", "pairs")

    def f(s_, ix):
        listed, off = s_["listed"], s_["off"]
        return 1e4 * (listed[0][ix].sum() / listed[1][ix].sum() - off[0][ix].sum() / off[1][ix].sum())

    full = np.arange(len(codes))
    est = f(sp, full) - f(sq, full)
    lo, hi = np.percentile([f(sp, ix) - f(sq, ix) for ix in draws], [2.5, 97.5])
    NUM.append((f"interaction|{nm}", 0, 0, 0, 0, f(sp, full), f(sq, full), est, lo, hi))
    say(
        f"{nm}: listed minus off-roster in the year before the due date, minus the same in the year after the"
        f" meeting: {est:+.2f} per 10,000 pairs (95% CI {lo:+.2f} to {hi:+.2f})"
    )

say("\n== 3. Age of the ties that exist at the due date (a joint paper in the three years before it)")
T = P[P["n_3y_before_due"] > 0].copy()
T["age"] = pd.cut(
    -T["t"],
    [-1, 91, 365, 730, 10**6],
    labels=["within 3 months", "3 to 12 months", "1 to 2 years", "more than 2 years"],
)
tab = pd.crosstab(T["age"], T["group"])
say((100 * tab / tab.sum()).round(1).astype(str).add("%").join(tab.add_suffix(" n")).to_string())
T["young"] = (T["age"] == "within 3 months").astype(int)
T["year"] = (-T["t"] <= 365).astype(int)
contrast(T, "young", "one", "ties whose first joint paper is within 3 months of the due date")
contrast(T, "year", "one", "ties whose first joint paper is within a year of the due date", key="age_year")

say("\n== 4. Thickness of those ties")
T["single"] = (T["n_before_due"] == 1).astype(int)
contrast(T, "single", "one", "ties resting on one joint paper")
K = T[
    T["rev_n_before"] >= 5
].copy()  # the reviewer has at least 5 earlier papers, so regular coauthors can be seen
K["lone"] = (K["n_regular"] == 0).astype(int)
contrast(
    K, "lone", "one", "reviewer on the first joint paper without a regular coauthor of their own", key="lone"
)
for age, d in K.groupby("age", observed=True):
    contrast(d, "lone", "one", f"  lone, first joint paper {age}")
K["thin"] = ((K["n_regular"] == 0) & (K["n_before_due"] == 1)).astype(int)
contrast(K, "thin", "one", "one joint paper and no regular coauthor", key="thin")
for age, d in K.groupby("age", observed=True):
    contrast(d, "thin", "one", f"  one joint paper and no regular coauthor, first joint paper {age}")
for age, d in T.groupby("age", observed=True):
    contrast(d, "single", "one", f"  one joint paper, first joint paper {age}")
pos = T[(T["rev_pos"] >= 0) & (T["first_n_listed_authors"] >= 3)]
say(
    "author order check: reviewer last on the first joint paper"
    f" {100 * (pos['rev_pos'] == pos['first_n_listed_authors'] - 1).mean():.1f}%, first"
    f" {100 * (pos['rev_pos'] == 0).mean():.1f}% (papers of 3 or more listed authors, n {len(pos):,}; mean"
    f" authors {pos['first_n_listed_authors'].mean():.1f})"
)

say(
    "\n== 5. Bound: applications in which a PI's first joint paper with a listed reviewer falls just before"
    " the due date"
)
n_apps = int((C["n_listed"] > 0).sum())
L = P[P["group"] == "listed"]
tm = (L["mdate"] - L["due"]).dt.days
say(f"days from the due date to the meeting: median {int((C['mdate'] - C['due']).dt.days.median())}")
e = L[(L["t"] > 0) & (L["t"] < tm)]
ep = e[e["first_preprint"]]
say(
    f"between the due date and the meeting: {e['project_num'].nunique():,} of {n_apps:,} applications"
    f" ({100 * e['project_num'].nunique() / n_apps:.2f}%); preprint first: {ep['project_num'].nunique():,}"
    f" ({100 * ep['project_num'].nunique() / n_apps:.2f}%)"
)
LA = PALL[PALL["group"] == "listed"]
e = LA[(LA["t"] >= -30) & (LA["t"] < (LA["mdate"] - LA["due"]).dt.days)]
ep = e[e["first_preprint"]]
say(f"papers dated January 1 counted in the next line: {int(e['first_jan1'].sum())} pairs")
NUM.append(
    (
        "bound",
        e["project_num"].nunique(),
        n_apps,
        ep["project_num"].nunique(),
        n_apps,
        100 * e["project_num"].nunique() / n_apps,
        100 * ep["project_num"].nunique() / n_apps,
        np.nan,
        np.nan,
        np.nan,
    )
)
NUM.append(
    (
        "sample",
        len(C),
        N0,
        int(C["n_listed"].sum()),
        int(C["n_off"].sum()),
        len(codes),
        np.nan,
        np.nan,
        np.nan,
        np.nan,
    )
)
say(
    f"from 30 days before the due date to the meeting: {e['project_num'].nunique():,} of {n_apps:,}"
    f" applications ({100 * e['project_num'].nunique() / n_apps:.2f}%); preprint first:"
    f" {ep['project_num'].nunique():,} ({100 * ep['project_num'].nunique() / n_apps:.2f}%)"
)
say(
    f"day -4 (the first of the due month): listed {int((L['t'] == -4).sum())} of"
    f" {int(((L['t'] <= 0) & (L['t'] >= -30)).sum())} in the last 30 days; preprints"
    f" {int(((L['t'] == -4) & L['first_preprint']).sum())}"
)
for w in (30, 90):
    e = L[(L["t"] <= 0) & (L["t"] >= -w)]
    ep = e[e["first_preprint"]]
    say(
        f"last {w} days: {e['project_num'].nunique():,} of {n_apps:,} applications"
        f" ({100 * e['project_num'].nunique() / n_apps:.2f}%); preprint first:"
        f" {ep['project_num'].nunique():,} ({100 * ep['project_num'].nunique() / n_apps:.2f}%)"
    )

say("\n== 6. Monthly profile (30-day bins from the due date), written to profile.csv")
P["bin"] = np.floor(P["t"] / 30).astype(int)
prof = (
    P[(P["bin"] >= -24) & (P["bin"] < 12)]
    .groupby(["bin", "group", "first_preprint"])
    .size()
    .unstack(["group", "first_preprint"])
    .fillna(0)
    .astype(int)
)
prof.columns = [f"{g}_{'preprint' if p else 'article'}" for g, p in prof.columns]
prof.to_csv(D / "profile.csv")
say(prof.loc[-6:2].to_string())

pd.DataFrame(
    NUM,
    columns=["key", "listed_num", "listed_den", "off_num", "off_den", "listed", "off", "diff", "lo", "hi"],
).to_csv(D / "numbers.csv", index=False)
(D / "summary.txt").write_text("\n".join(LOG) + "\n")
