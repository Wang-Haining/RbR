"""SNSF: in which fields the actual co-applicants from another university work, against an eligible person drawn at random. Counts only.
Writes snsf_co_applicants.csv and snsf_co_applicants_paired.csv in results/supplementary/unit_of_exclusion/.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_co_applicants.py        # seconds, after snsf_same_start.py

Unit: an application and a co-applicant, so a person on two applications counts twice. The applications are those compared in snsf_same_start.py. A
co-applicant is placed by the own grant nearest to the call deadline within five years, else by the workplace on record, and is from another university
when both universities are known and differ. A research institution that names a class ("other", "companies") is unknown.

Own grants: project grants held as responsible applicant that started in the five years before the deadline, the application left out. The shares are of
the co-applicants with such a grant in the application's division; the others are not classified. A field is shared when one of these grants has the
application's group of disciplines (27) or main discipline (152).

Random draw: from the persons at the co-applicant's university who meet the definition of a candidate in the application's division, so nobody on the
application and no member in office. The expected share is the mean, over co-applicants, of the share of these persons who meet the condition. A
co-applicant whose university has no such person is left out of it. Intervals: 2,000 resamples of the combinations of division and call deadline, seed 42.

The paired table sets the actual co-applicants against the random draw on the same appearances, those whose university has such a person: both shares,
their difference in percentage points and their ratio. One resample gives all four, and every combination of division and call deadline of the
applications compared is resampled, whether or not it holds one of these appearances."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES, KEEP = (ROOT / x / "supplementary" / "unit_of_exclusion" for x in ("results", "work/out"))
sys.path[:0] = [str(ROOT / "src")]
import panelfit_funders as pf  # noqa: E402

CLASS = re.compile(r"unassignable|companies|other |non-profit|not assigned|foreign", re.I)
GROUP, DISC = "MainDiscipline_Level2", "MainDisciplineNumber"
LINE = "f = pd.read_parquet(path).merge("
ns = pf.setup("snsf_opportunity.py", "rec, own = [], 0", LINE, LINE)
A, g, office, on_app, YEARS = (ns[k] for k in ("A", "g", "office", "on_app", "YEARS"))


def univ(x) -> str:
    return "" if not isinstance(x, str) or not x.strip() or CLASS.search(x) else x.strip()


info = pd.concat([pd.read_parquet(f) for f in sorted(KEEP.glob("snsf_same_start_info_main*.parquet"))])
g["uni"], A["uni"] = g["ResearchInstitution"].map(univ), A["ResearchInstitution"].map(univ)
A = A[A["GrantNumber"].isin(set(info["app"]))]
pu = pd.read_parquet(ROOT / "work_snsf" / "out" / "person_units.parquet")
pu = pu[pu["role"] == "co-applicant"].assign(theirs=lambda d: d["univ"].map(univ))
C = pu[["GrantNumber", "PersonNumber", "theirs", "source"]].merge(
    A[["GrantNumber", "uni", "div", "t", GROUP, DISC]], on="GrantNumber"
)
known = (C["theirs"] != "") & (C["uni"] != "")
away = C[known & (C["theirs"] != C["uni"])]
own_grants = g.dropna(subset=["start", "applicant"])
by_person = dict(tuple(own_grants.groupby("applicant")))
by_place = dict(tuple(own_grants[own_grants["uni"] != ""].groupby(["div", "uni"])))


def window(v, a):
    """The grants of a table that started in the five years before the deadline of the application, itself left out."""
    return v[(v["start"] < a.t) & (v["start"] >= a.t - YEARS) & (v["GrantNumber"] != a.GrantNumber)]


rows = []
for a in away.itertuples():
    mine = window(by_person.get(a.PersonNumber, own_grants.iloc[:0]), a)
    here = mine[mine["div"] == a.div]
    named, partners = on_app.get(a.GrantNumber, [set(), set()])
    sit = {m.PersonNumber for m in office[a.div, a.t] if m.PersonNumber == m.PersonNumber}
    pool = window(by_place.get((a.div, a.theirs), own_grants.iloc[:0]), a)
    pool = pool[~pool["applicant"].isin(named | partners | sit)]
    n = pool["applicant"].nunique()
    fields = {"group": GROUP, "disc": DISC}
    want = {k: getattr(a, c) for k, c in fields.items()}
    rows.append(
        {
            "app": a.GrantNumber,
            "person": a.PersonNumber,
            "cluster": f"{a.div}|{a.t}",
            "any": len(mine) > 0,
            "own": len(here) > 0,
            "there": bool((here["uni"] == a.theirs).any()),
        }
        | {k: bool((here[c] == want[k]).any()) for k, c in fields.items()}
        | {
            f"exp_{k}": pool.loc[pool[c] == want[k], "applicant"].nunique() / n if n else np.nan
            for k, c in fields.items()
        }
    )
X = pd.DataFrame(rows)
codes = np.sort(info["cluster"].unique())
draw = np.random.default_rng(42).multinomial(len(codes), np.full(len(codes), 1 / len(codes)), 2000)


def share(v, of) -> list:
    """Share of the sum of v in the sum of `of`, %, with its interval."""
    s = (
        pd.DataFrame({"v": np.asarray(v, float), "of": np.asarray(of, float)})
        .groupby(X.loc[of.index, "cluster"].to_numpy())
        .sum()
        .reindex(codes, fill_value=0)
    )
    return [
        100 * s["v"].sum() / s["of"].sum(),
        *np.percentile(100 * (draw @ s["v"]) / (draw @ s["of"]), [2.5, 97.5]),
    ]


H = X[X["own"]]
E = H[H["exp_group"].notna()]
one = lambda d: pd.Series(1.0, index=d.index)  # noqa: E731
blank = ["", "", ""]
out = [
    ("applications compared", len(A), "", *blank),
    ("co-applicants on them (application and person)", len(C), "", *blank),
    ("   both universities known", int(known.sum()), len(C), *blank),
    ("   from another university", len(away), int(known.sum()), *blank),
    ("      persons", away["PersonNumber"].nunique(), "", *blank),
    ("      applications", away["GrantNumber"].nunique(), "", *blank),
    (
        "      placed by an own grant near the deadline",
        int((away["source"] == "own grant near the date").sum()),
        len(away),
        *blank,
    ),
    (
        "co-applicants from another university with an own project grant that started in the five years before the deadline, any division",
        int(X["any"].sum()),
        len(X),
        *share(X["any"], one(X)),
    ),
    ("   with one in the application's division", len(H), len(X), *share(X["own"], one(X))),
    ("      persons", H["person"].nunique(), "", *blank),
    ("      applications", H["app"].nunique(), "", *blank),
    ("      with one at the university where they are placed", int(H["there"].sum()), len(H), *blank),
    (
        "of those with one in the division: in the application's group of disciplines",
        int(H["group"].sum()),
        len(H),
        *share(H["group"], one(H)),
    ),
    (
        "of those with one in the division: in the application's main discipline",
        int(H["disc"].sum()),
        len(H),
        *share(H["disc"], one(H)),
    ),
    (
        "   expected of another eligible person at the co-applicant's university: group of disciplines",
        "",
        len(E),
        *share(E["exp_group"], one(E)),
    ),
    (
        "   expected of another eligible person at the co-applicant's university: main discipline",
        "",
        len(E),
        *share(E["exp_disc"], one(E)),
    ),
]
T = pd.DataFrame(out, columns=["what", "n", "of", "%", "lo", "hi"])
T.to_csv(RES / "snsf_co_applicants.csv", index=False)
print(T.to_string(index=False))

# ---- the actual co-applicants and the random draw on the same appearances
ITEMS = {
    "actual, %": lambda s: 100 * s["actual"] / s["n"],
    "random, %": lambda s: 100 * s["random"] / s["n"],
    "actual minus random, percentage points": lambda s: 100 * (s["actual"] - s["random"]) / s["n"],
    "actual / random": lambda s: s["actual"] / s["random"],
}
pairs = []
for k, field in (("group", "group of disciplines"), ("disc", "main discipline")):
    s = (
        pd.DataFrame({"n": 1.0, "actual": E[k].astype(float), "random": E[f"exp_{k}"]})
        .groupby(E["cluster"])
        .sum()
    )
    again = {c: draw @ s[c].reindex(codes, fill_value=0).to_numpy() for c in s}
    assert again["n"].min() > 0
    row = {
        "field": field,
        "appearances from another university": len(X),
        "with an own project grant in the division": len(H),
        "with another eligible person at the university": len(E),
        "persons": E["person"].nunique(),
        "applications": E["app"].nunique(),
        "actual, n": int(E[k].sum()),
    }
    for name, f in ITEMS.items():
        row[name] = f(s.sum())
        row[f"{name}, lo"], row[f"{name}, hi"] = np.percentile(f(again), [2.5, 97.5])
    pairs.append(
        row
        | {
            "combinations of division and deadline resampled": len(codes),
            "combinations of division and deadline with at least one of these appearances": len(s),
        }
    )
P = pd.DataFrame(pairs)
P.to_csv(RES / "snsf_co_applicants_paired.csv", index=False)
print(P.T.to_string(header=False))
