"""New exclusions brought by outside co-PIs (NIH): both pools side by side, the first three places, and what each count leaves out.

    uv run python -I src/supplementary/outside_co_pis/exclusions.py        # after counts.py, panels.py and half_scores.py

Writes to results/supplementary/outside_co_pis/:
exclusions.csv               applications and seats with a new exclusion, by definition, standing reviewers and all seats, share of the 4,456 (Fig. 2b)
exclusions_first_three.csv   a new exclusion among the three best-matched eligible reviewers, and the applications where that is not known;
                             an application with several excluded reviewers can have a place for one and no fit score for another
exclusions_seats.csv         reviewers at the co-PIs' institutions by role and by what else ties them to the team; mail reviewers apart
exclusions_steps.csv         from the applications with a new exclusion to those with a panel in the fit analysis, by exclusive reasons"""

# ruff: noqa: B023, E731, UP031

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import KEEP, ratio  # noqa: E402
from base import RESULTS as RES  # noqa: E402

KEY = ["project_num", "person"]
A = pd.read_parquet(KEEP / "apps_all.parquet").set_index("project_num")
S = pd.read_parquet(KEEP / "seats_outside.parquet")
K = pd.read_parquet(KEEP / "collab_only_outside.parquet")
X = pd.read_parquet(KEEP / "events_by_application.parquet")
E = pd.read_parquet(KEEP / "events.parquet").set_index("project_num")
P = pd.read_parquet(KEEP / "panels.parquet")
P = P[P["version"] == "main"]
ML = pd.read_parquet(KEEP / "mail.parquet")
OUT = X.index[X["a"]]
N = len(OUT)
assert N == 4456
code = A["code"].reindex(OUT)


def share(apps: set, base=None) -> tuple:
    z = pd.Series(OUT.isin(apps), index=OUT)
    b = pd.Series(True, index=OUT) if base is None else pd.Series(OUT.isin(base), index=OUT)
    return tuple(100 * v for v in ratio(z & b, b, code))


# ---- the two pools side by side
only_out = S["why"].eq("also collaborated, with outside co-PIs only")
sets = {
    "new exclusion by institution alone (main: same university, schools not known to differ)": S[
        S["new_main"]
    ],
    "   the co-PI and the reviewer share a school for certain": S[S["new_sure"]],
    "   any school of the university": S[S["new_loose"]],
    "institution, also counting those who collaborated with outside co-PIs only": S[
        S["hi"] & (S["new_main"] | only_out)
    ],
}
inst = sets["institution, also counting those who collaborated with outside co-PIs only"]
both = pd.concat([inst[[*KEY, "temp"]], K[[*KEY, "temp"]]]).drop_duplicates(KEY)
sets["institution or recent collaboration of outside co-PIs, nobody else on the team tied"] = both
sets["   of them, by collaboration only"] = both.merge(
    S.loc[S["new_main"], KEY], on=KEY, how="left", indicator=True
).query("_merge == 'left_only'")
rows = []
for lab, x in sets.items():
    r = {"new exclusion": lab}
    for pool, y in (("standing and temporary", x), ("standing", x[~x["temp"].astype(bool)])):
        a = set(y["project_num"])
        p, lo, hi = share(a)
        r |= {
            f"{pool}: applications": len(a),
            f"{pool}: % of 4,456": p,
            f"{pool}: lo": lo,
            f"{pool}: hi": hi,
            f"{pool}: seats": len(y),
            f"{pool}: % of 48,852": 100 * len(a) / len(A),
        }
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(RES / "exclusions.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 95)
print(R.round(1).T.to_string(header=False))
for i, v in enumerate(("main", "sure", "loose")):  # the applications of counts.py
    assert (R.iloc[i, 1], R.iloc[i, 7]) == (X[f"d_{v}"].sum(), X[f"d_std_{v}"].sum()), v

# ---- the first three places
rows = []
for pool, q, d in (
    ("standing and temporary", "all", S[S["new_main"]]),
    ("standing", "standing", S[S["new_main"] & ~S["temp"]]),
):
    a = set(d["project_num"])
    scored = set(d.loc[d["sim_specter2"].notna(), "project_num"])
    unscored = set(d.loc[d["sim_specter2"].isna(), "project_num"])
    ranked = set(X.index[X["ranked"].fillna(False).astype(bool)]) & set(OUT)
    top = set(X.index[X["e_all_main" if q == "all" else "e_std_main"]]) & set(OUT)
    first = set(X.index[X["e_all1_main" if q == "all" else "e_std1_main"]]) & set(OUT)
    can = a & ranked & scored
    assert top <= can and first <= top
    not_known = (a - top) & (unscored | (a - ranked))
    clear = a - top - not_known
    partly = not_known & can  # one excluded reviewer has a place outside the three, another has no fit score
    known = top | clear
    f = lambda k, b: ratio(pd.Series(OUT.isin(k), index=OUT), pd.Series(OUT.isin(b), index=OUT), code)
    t = lambda k, b: "%.1f%% (%.1f to %.1f)" % tuple(100 * v for v in f(k, b))
    rows += [
        (pool, "applications with a new exclusion by institution alone", len(a), ""),
        (
            pool,
            "applications of the 4,456 whose eligible reviewers can be ranked (five scored standing reviewers, four of them eligible)",
            len(ranked),
            t(ranked, set(OUT)),
        ),
        (
            pool,
            "with a new exclusion, a ranking, and a fit score for at least one of the excluded reviewers",
            len(can),
            t(can, a),
        ),
        (
            pool,
            "an excluded reviewer among the three best-matched eligible reviewers of the pool",
            len(top),
            "",
        ),
        (pool, "   of the applications with a new exclusion", len(top), t(top, a)),
        (pool, "   of those where a place can be given", len(top), t(top, can)),
        (
            pool,
            "   of those where it is known for every excluded reviewer, or one is among the three",
            len(top),
            t(top, known) + f" of {len(known)}",
        ),
        (pool, "   of all 4,456", len(top), t(top, set(OUT))),
        (pool, "   the best-matched one", len(first), t(first, can) + " of those where a place can be given"),
        (pool, "every excluded reviewer is scored and none is among the three", len(clear), t(clear, a)),
        (
            pool,
            "not known: no excluded reviewer found among the three, and at least one without a score or no ranking",
            len(not_known),
            t(not_known, a),
        ),
        (pool, "   no excluded reviewer has a place", len(not_known - can), ""),
        (
            pool,
            "   one excluded reviewer has a place outside the three, another has no fit score",
            len(partly),
            "",
        ),
    ]
    assert len(top) + len(clear) + len(not_known) == len(a) and can == known | partly and not known & partly
R = pd.DataFrame(rows, columns=["pool", "quantity", "applications", "share (95% interval)"])
R.to_csv(RES / "exclusions_first_three.csv", index=False)
print(R.to_string(index=False))

# ---- seats by what else ties the reviewer
z = S[S["hi"]]
Q = pd.crosstab(z["why"], np.where(z["temp"], "temporary", "standing"), margins=True, margins_name="all")
Q.to_csv(RES / "exclusions_seats.csv")
print(Q.to_string())
print(
    "applications with a reviewer of the same unit",
    z["project_num"].nunique(),
    "| of them with a new exclusion",
    S.loc[S["new_main"], "project_num"].nunique(),
    "| every such reviewer tied otherwise",
    len(set(z["project_num"]) - set(S.loc[S["new_main"], "project_num"])),
)

# ---- steps to the applications with a panel
H = pd.read_parquet(KEEP / "half_scores.parquet") if (KEEP / "half_scores.parquet").exists() else None
if H is not None:
    rows = []
    for lab, pool, x in (
        ("standing", "standing", H[H["new_main"] & ~H["temp"]]),
        ("standing or temporary", "all", H[H["new_main"]]),
    ):
        a, s, h = (
            set(x["project_num"]),
            set(x.loc[x["sim_specter2"].notna(), "project_num"]),
            set(x.loc[x["halves"], "project_num"]),
        )
        got = set(P.loc[(P["pool"] == pool) & (P["removed"] > 0), "project_num"]) & set(
            OUT
        )  # others: applicant institution not linked
        rows += [
            (lab, "a new exclusion by institution alone", len(a)),
            (lab, "minus: none of the excluded reviewers has a fit score", len(a - s)),
            (lab, "minus: a fit score, but fewer than the ten papers that two halves need", len(s - h)),
            (lab, "minus: scored in both halves, but no panel of the meeting can be formed", len(h - got)),
            (lab, "an excluded reviewer who can sit on the panels", len(got)),
        ]
        assert got <= h and len(a) - len(a - s) - len(s - h) - len(h - got) == len(got)
    _, g2 = (
        set(P.loc[(P["pool"] == q) & (P["removed"] > 0), "project_num"]) & set(OUT)
        for q in ("standing", "all")
    )
    pair = g2 & set(P.loc[P["pool"] == "standing", "project_num"])
    rows += [
        ("standing or temporary", "minus: no panel of standing reviewers alone", len(g2 - pair)),
        ("standing or temporary", "compared with and without temporary reviewers", len(pair)),
    ]
    m = set(ML["project_num"])
    rows += [
        (
            "mail",
            "applications with a mail reviewer at the co-PI's institution, outside every count above",
            len(m),
        ),
        ("mail", "   without any other new exclusion", len(m - set(S.loc[S["new_main"], "project_num"]))),
        (
            "mail",
            "   mail reviewers who also sat at the meeting",
            len(set(map(tuple, ML[KEY].to_numpy())) & set(map(tuple, S[KEY].to_numpy()))),
        ),
    ]
    R = pd.DataFrame(rows, columns=["pool", "step", "applications"])
    R.to_csv(RES / "exclusions_steps.csv", index=False)
    print(R.to_string(index=False))
