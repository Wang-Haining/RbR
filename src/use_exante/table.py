"""Every estimate of the two tests in one table, ranks 1 to 3 unless the row says otherwise, per 1,000 institutions.

    uv run python -I src/use_exante/table.py        # last; nothing is estimated here

Writes results/nih/use_exante/table.csv."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import RESULTS as RES  # noqa: E402

C = ["excess_per_1000_institutions", "institutions_lo", "institutions_hi"]
F = {
    n: pd.read_csv(RES / f"{n}.csv")
    for n in ("bands", "balance_adjusted", "places", "schools", "all_funded", "blocking", "own_reviewers")
}
rows = []


def add(label, b=None, a=None, band="1-3"):
    """b, a: (file, analysis) of the test by earlier rosters and of the test by attendance."""
    r = {"row": label}
    for t, x in (("by earlier rosters:", b), ("by attendance:", a)):
        if x is None:
            continue
        d = F[x[0]]
        k = d["analysis"] == x[1]
        assert k.sum(), x
        s = d[k & (d["band"] == band)].iloc[0]
        r |= {
            f"{t} applications": int(s["applications"]),
            f"{t} estimate": s[C[0]],
            f"{t} lo": s[C[1]],
            f"{t} hi": s[C[2]],
            f"{t} source": f"{x[0]}.csv",
        }
    rows.append(r)


E = "bands"
B, A = (E, "By earlier rosters"), (E, "By attendance")
add("ranks 1 to 3", B, A)
add("ranks 4 to 10", B, A, "4-10")
add("ranks 11 and below", B, A, "11+")
w = pd.read_csv(RES / "band_contrast.csv").set_index("analysis")
g = {
    t: w.loc[n]
    for t, n in (("by earlier rosters:", "By earlier rosters"), ("by attendance:", "By attendance"))
}
rows.append(
    {"row": "ranks 1 to 3 minus ranks 11 and below"}
    | {f"{t} {k}": g[t][c] for t in g for k, c in (("estimate", "estimate"), ("lo", "lo"), ("hi", "hi"))}
    | {
        "by earlier rosters: applications": 3007,
        "by attendance: applications": 3010,
        "by earlier rosters: source": "band_contrast.csv",
        "by attendance: source": "band_contrast.csv",
    }
)
h = w.loc["By earlier rosters: all balance measures added"]
rows.append(
    {
        "row": "ranks 1 to 3 minus ranks 11 and below, all balance measures added",
        "by earlier rosters: applications": 3007,
        "by earlier rosters: estimate": h["estimate"],
        "by earlier rosters: lo": h["lo"],
        "by earlier rosters: hi": h["hi"],
        "by earlier rosters: source": "band_contrast.csv",
    }
)
add(
    "the ten balance measures of both tests added",
    ("balance_adjusted", "By earlier rosters: these ten measures added"),
    ("balance_adjusted", "By attendance: these ten measures added"),
)
add("all balance measures added", (E, "By earlier rosters: all balance measures added"))
add("earlier ties of the contact PI added", (E, "By earlier rosters: earlier tie of the contact PI added"))
add(
    "only institutions with another standing reviewer left out",
    ("blocking", "By earlier rosters: only the institutions with a standing reviewer left out"),
    ("blocking", "By attendance: only the institutions with a standing reviewer left out"),
)
add(
    "no institution left out for other reviewers on the rosters",
    ("blocking", "By earlier rosters: no such rule"),
    ("blocking", "By attendance: no such rule"),
)
add(
    "same review cycle",
    (E, "By earlier rosters: same review cycle by dates and by application number"),
    (E, "By attendance: same review cycle by dates and by application number"),
)
add(
    "same review cycle, stricter",
    (E, "By earlier rosters: stricter agreement of the review cycle"),
    (E, "By attendance: stricter agreement of the review cycle"),
)
add(
    "co-PIs placed by own awards before the due date only",
    ("places", "Complete cases: own award before the due date"),
)
add(
    "co-PIs placed by any record before the due date",
    ("places", "Complete cases: any record before the due date"),
)
add("a co-PI at any school of the university", ("schools", "A co-PI at any school of the university counts"))
add("co-PIs with a recorded school only", ("schools", "Only a co-PI whose school is on record counts"))
add(
    "applications in both tests",
    (E, "By earlier rosters, applications in both"),
    (E, "By attendance, applications in both"),
)
add(
    "without applications whose co-PI was a reviewer of the section",
    ("own_reviewers", "By earlier rosters: without the applications of these co-PIs"),
    ("own_reviewers", "By attendance: without the applications of these co-PIs"),
)
add(
    "those reviewers removed from the lists, applications kept",
    ("own_reviewers", "By earlier rosters: these reviewers removed, applications kept"),
    ("own_reviewers", "By attendance: these reviewers removed, applications kept"),
)
add(
    "all funded applications",
    ("all_funded", "By earlier rosters, all funded applications"),
    ("all_funded", "By attendance, all funded applications"),
)
R = pd.DataFrame(rows)
R.to_csv(RES / "table.csv", index=False)
print(R.round(2).to_string(index=False))
