"""The NIH test for use with both groups read from the rosters before the due date.

    uv run python -I src/use_exante/estimates.py

Reads the unit tables of units.py, the earlier ties of build/use_prior.py (pairs_prior.parquet beside them)
and the member tables of build/use_members.py and build/use_history.py. Writes out/use_exante/estimates.csv,
one row per estimate, for funded applications with a co-PI at another institution; the rows on attendance
cover all funded applications, and the column `sample` says which. An estimate is the excess of co-PIs at
listed institutions of the top band (fit ranks 1 to 3) over off-roster institutions of the same band, per
1,000 institutions and per 1,000 applications, with 95% intervals from 2,000 resamples of study sections
(seed 42). Per application it is the excess per institution times the mean number of such institutions per
application, which is fixed at its sample value in the interval too, as in build/strategic_full.py. Rows,
by key:

main                          the main test (units.py, main.parquet)
papers before the due date    the main test with fit from the papers of the five years before the due date
roster before the due date    both groups read from the rosters before the due date (due.parquet); with
                              `prior tie`, the contact PI's earlier tie to the institution added
sat, did not sit              the listed institutions of that reading in two groups, by whether the
                              institution's highest-fit listed reviewer sat at the meeting as a standing
                              reviewer (absent or present as a temporary reviewer: did not sit). One model
                              holds both groups, each against off-roster institutions, so the difference
                              shares its applications, covariates and resamples. With `history`, the model
                              adds the earlier tie and what the rosters showed about that reviewer before
                              the due date (time since the first standing seat, a seat at the study
                              section's last meeting before the due date, a meeting missed in the year
                              before), for listed institutions of the top band, centered on their means there
..., any reviewer             the two groups by whether any listed reviewer of the institution sat
term running, term ending     the two groups by what an applicant could know: the highest-fit listed
                              reviewer's first standing seat less than 3.5 years before the due date, or
                              earlier (with the meeting four months after the due date, 3.5 years is the end
                              of a four-year term)
both tests: ...               on the applications compared under all three readings, with one set of
                              resamples: the main test, the reading from the rosters before the due date,
                              their difference, the part of that reading at reviewers who sat and the
                              part at reviewers who did not, and the first of these parts minus the main
                              test
sat, of those listed, ...     all funded applications: pairs of an application and a reviewer listed in the
                              year before its due date, and the share who sat at the meeting as standing
                              reviewers, for all pairs and by the time since the reviewer's first standing
                              seat
reviewer named as a PI, ...   institutions of the top band at which a listed or former reviewer of the study
                              section is, by name, a PI of the application, by group
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import model as M  # noqa: E402

from paths import OUT  # noqa: E402

UNITS, MEMBERS = OUT / "use_exante", OUT / "use_members"
OUTSIDE, ALL = "applications with a co-PI at another institution", "all funded applications"
SAT, NOT, OFF = "sat at the meeting", "did not sit", "off-roster"
EARLY, LATE = "first seat less than 3.5 years before", "first seat 3.5 years before or earlier"
TERM_END = 3.5  # years from the first standing seat to the due date
rows = []


def per_application(u: dict, m: float) -> dict:
    """An excess per 1,000 institutions as an excess per 1,000 applications with m such institutions each."""
    out = {"institutions_per_application": m, "per_1000_applications": u["estimate"] * m}
    return out | {"applications_lo": u["lo"] * m, "applications_hi": u["hi"] * m}


def count(D: pd.DataFrame, group: str) -> tuple:
    """Top-band institutions of a group and the co-PIs at them."""
    t = D[(D["unit"] == ("off" if group == OFF else group)) & (D["band"] == "1-3")]
    return len(t), int(t["hit"].sum())


def row(key: str, F: dict, listed: tuple, comparison: tuple, u: dict) -> dict:
    out = {"key": key, "sample": OUTSIDE, "applications": F["apps"], "study_sections": F["nsec"]}
    out |= {"listed_institutions": listed[0], "listed_hits": listed[1]}
    out |= {"comparison_institutions": comparison[0], "comparison_hits": comparison[1]}
    return out | {
        "per_1000_institutions": u["estimate"],
        "institutions_lo": u["lo"],
        "institutions_hi": u["hi"],
    }


def reading(key: str, U: pd.DataFrame, arms: tuple, extra: tuple = ()) -> None:
    """One reading of the rosters: listed against off-roster institutions."""
    F = M.fit(M.compared(U), arms=arms, extra=extra)
    u = M.per_unit(F)
    rows.append(row(key, F, F["top_on"], F["top_off"], u) | per_application(u, F["top_on"][0] / F["apps"]))


def grouped(U: pd.DataFrame, first: np.ndarray, names: tuple) -> pd.DataFrame:
    """U with its listed units in two groups; off-roster units stay the comparison."""
    return U.assign(unit=np.where(U["unit"] == "off", "off", np.where(first, names[0], names[1])))


def history(D: pd.DataFrame) -> tuple:
    """What the rosters showed about the highest-fit listed reviewer before the due date, for top-band
    listed units, centered there."""
    top = ((D["unit"] != "off") & (D["band"] == "1-3")).to_numpy()
    years = (D["tenure"] / 365.25).to_numpy()
    terms = {
        "first seat 1 to 2 years before": (years >= 1) & (years < 2),
        "first seat 2 to 3 years before": (years >= 2) & (years < 3),
        "first seat 3 to 3.5 years before": (years >= 3) & (years < TERM_END),
        "first seat 3.5 years before or earlier": years >= TERM_END,
        "no seat at the last meeting before the due date": ~D["on_latest"].to_numpy(bool),
        "missed a meeting in the year before": (D["seats_1y"] < D["meetings_1y"]).to_numpy(),
    }
    out = {}
    for k, v in terms.items():
        x = np.where(top, v, False).astype(float)
        x[top] -= x[top].mean()
        out[k] = x
    return D.assign(**out), tuple(out)


def two_groups(U: pd.DataFrame, arms: tuple, keys: tuple, with_history: bool = False) -> None:
    """Each group of listed units minus off-roster units, then the second group minus the first; a key of
    None leaves a contrast out."""
    D, extra = M.compared(U), ()
    if with_history:
        D, h = history(D)
        extra = ("earlier_tie", *h)
    F = M.fit(D, arms=arms, listed=arms, extra=extra)
    assert F["low_rank_draws"] == 0, keys
    i = {a: F["names"].index(f"{a}:1-3") for a in arms}
    for key, a, b in zip(keys, (arms[0], arms[1], arms[1]), (OFF, OFF, arms[0]), strict=True):
        if key is None:
            continue
        est, draws = F["beta"][i[a]], F["bb"][:, i[a]]
        if b != OFF:
            est, draws = est - F["beta"][i[b]], draws - F["bb"][:, i[b]]
        u = M.summary(est, draws)
        r = row(key, F, count(D, a), count(D, b), u)
        if b == OFF and not with_history:
            r |= per_application(u, count(D, a)[0] / F["apps"])
        rows.append(r)


prior = pd.read_parquet(UNITS / "pairs_prior.parquet")
main, main_due_fit = pd.read_parquet(UNITS / "main.parquet"), pd.read_parquet(UNITS / "main_due_fit.parquet")
due = pd.read_parquet(UNITS / "due.parquet")
due = due.merge(prior, on=["project_num", "cid"], how="left", validate="many_to_one")
assert due["prior_tie_due"].notna().all()
# the earlier tie counts coauthors who had not held a standing seat on the study section before the due date
due = due.assign(earlier_tie=due["prior_tie_due"])
listed = due["unit"] != "off"
assert due.loc[listed, "tenure"].notna().all() and (due.loc[listed, "meetings_1y"] > 0).all()

# ---- the readings
reading("main", main, ("on", "unseen"))
reading("papers before the due date", main_due_fit, ("on", "unseen"))
reading("roster before the due date", due, ("on",))
reading("roster before the due date, prior tie", due, ("on",), extra=("earlier_tie",))

# ---- listed institutions by what happened at the meeting and by what the rosters showed before the due date
by_best = grouped(due, (due["best_where"] == "standing").to_numpy(), (SAT, NOT))
by_any = grouped(due, due["any_standing"].to_numpy(bool), (SAT, NOT))
by_term = grouped(due, (due["tenure"] / 365.25 < TERM_END).to_numpy(), (EARLY, LATE))
two_groups(by_best, (SAT, NOT), ("sat", "did not sit", "did not sit minus sat"))
two_groups(by_best, (SAT, NOT), (None, None, "did not sit minus sat, history"), with_history=True)
keys = ("sat, any reviewer", "did not sit, any reviewer", "did not sit minus sat, any reviewer")
two_groups(by_any, (SAT, NOT), keys)
two_groups(by_term, (EARLY, LATE), ("term running", "term ending", "term ending minus running"))

# ---- the main test and the reading from the rosters before the due date, same applications and resamples
D = {"main": main, "main_due_fit": main_due_fit, "due": due, "groups": by_best}
D = {k: M.compared(v) for k, v in D.items()}
common = set.intersection(*[set(v["project_num"]) for v in D.values()])
D = {k: v[v["project_num"].isin(common)] for k, v in D.items()}
secs = sorted(set().union(*[set(v["code"]) for v in D.values()]))
W = M.weights(len(secs))
F0 = M.fit(D["main"], sections=secs, W=W)
F2 = M.fit(D["due"], arms=("on",), sections=secs, W=W)
FG = M.fit(D["groups"], arms=(SAT, NOT), listed=(SAT, NOT), sections=secs, W=W)
i0, i2 = F0["names"].index("on:1-3"), F2["names"].index("on:1-3")
m0, m2 = F0["top_on"][0] / F0["apps"], F2["top_on"][0] / F2["apps"]
e, f = {}, {}  # the estimate per application and its resamples, the institutions per application fixed
e["main"], f["main"] = F0["beta"][i0] * m0, F0["bb"][:, i0] * m0
e["due"], f["due"] = F2["beta"][i2] * m2, F2["bb"][:, i2] * m2
for a in (SAT, NOT):
    j = FG["names"].index(f"{a}:1-3")
    m = count(D["groups"], a)[0] / FG["apps"]
    e[a], f[a] = FG["beta"][j] * m, FG["bb"][:, j] * m
lines = (
    ("both tests: main", ("main",), ()),
    ("both tests: roster before the due date", ("due",), ()),
    ("both tests: difference", ("due",), ("main",)),
    ("both tests: sat", (SAT,), ()),
    ("both tests: did not sit", (NOT,), ()),
    ("both tests: sat minus main", (SAT,), ("main",)),
)
for key, plus, minus in lines:
    est = sum(e[k] for k in plus) - sum(e[k] for k in minus)
    q = M.summary(est, sum(f[k] for k in plus) - sum(f[k] for k in minus))
    rows.append(
        {
            "key": key,
            "sample": OUTSIDE,
            "applications": len(common),
            "per_1000_applications": q["estimate"],
            "applications_lo": q["lo"],
            "applications_hi": q["hi"],
        }
    )

# ---- attendance of the reviewers listed in the year before the due date, all funded applications
A = pd.read_parquet(MEMBERS / "apps.parquet", columns=["project_num", "due"])
V = pd.read_parquet(MEMBERS / "members_due.parquet")
named = V["name_any"] & ~V["name_else"]  # a PI of the application, at the reviewer's own institution
named = pd.MultiIndex.from_frame(V.loc[named, ["project_num", "cid"]]).unique()
H = pd.read_parquet(MEMBERS / "history.parquet")
V = V[V["vis"]].merge(H, on=["project_num", "person"], validate="1:1")
V = V.merge(A, on="project_num", validate="many_to_one")
years = V["due"].to_numpy("datetime64[D]") - V["first_standing"].to_numpy("datetime64[D]")
years = years.astype(int) / 365.25
cuts = (
    ("sat, of those listed", np.ones(len(V), bool)),
    ("sat, first seat under 3.5 years before", years < TERM_END),
    ("sat, first seat 3.5 years before or earlier", years >= TERM_END),
)
for key, w in cuts:
    g = V[w]
    rows.append(
        {
            "key": key,
            "sample": ALL,
            "applications": g["project_num"].nunique(),
            "pairs": len(g),
            "share_of_pairs_%": 100 * len(g) / len(V),
            "sat_%": 100 * (g["where"] == "standing").mean(),
        }
    )

# ---- top-band institutions where a listed or former reviewer of the study section is a PI of the application
top = due[due["band"] == "1-3"]
at = pd.MultiIndex.from_frame(top[["project_num", "cid"]])
group = np.where(top["unit"] == "off", OFF, np.where(top["best_where"] == "standing", SAT, NOT))
for g in (SAT, NOT, OFF):
    t = top[(group == g) & at.isin(named)]
    rows.append(
        {
            "key": f"reviewer named as a PI, {g}",
            "sample": OUTSIDE,
            "listed_institutions": len(t),
            "listed_hits": int(t["hit"].sum()),
        }
    )
E = pd.DataFrame(rows)
E.to_csv(UNITS / "estimates.csv", index=False)
pd.set_option("display.width", 320)
pd.set_option("display.max_colwidth", 50)
print(E.round(2).to_string(index=False))
