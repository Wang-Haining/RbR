"""Applications whose co-PI is a current or former reviewer of the study section: where they enter, and both tests without them.

    uv run python -I src/use_exante/own_reviewers.py

A reviewer is the co-PI when the last and first name of a PI placed at the reviewer's institution match the roster. Two versions: without these
applications, and with the applications kept and only these reviewers taken off the lists (ranks and institutions are formed again).
Writes own_reviewers.csv (estimates) and own_reviewers_counts.csv to results/nih/use_exante/."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines  # noqa: E402
from shared import RESULTS, UN, M  # noqa: E402

T = UN["load"]()
A, V, MT = T["apps"], T["members_due"], T["members_meeting"]
out = set(A.loc[A["ext"].map(len) > 0, "project_num"])
s = V[V["name_any"] & ~V["name_else"] & V["project_num"].isin(out)]
own, pairs = set(s["project_num"]), set(map(tuple, s[["project_num", "person"]].to_numpy()))
due, main = (M.compared(pd.read_parquet(UN["UNITS"] / f"{k}.parquet")) for k in ("due", "main"))


def without(x: pd.DataFrame) -> pd.DataFrame:
    return x[[p not in pairs for p in map(tuple, x[["project_num", "person"]].to_numpy())]].reset_index(
        drop=True
    )


apps = set(A.loc[A["in_test_e0"] & A["outside"], "project_num"])
at = without(MT[MT["project_num"].isin(apps)])
kept = {
    "By earlier rosters": M.compared(UN["due_units"](T | {"members_due": without(V)})),
    "By attendance": M.compared(
        UN["main_units"](
            T | {"members_meeting": at.assign(sim_due=at["sim_md"], n_prof_due=at["n_prof_md"])}, due_fit=True
        )
    ),
}
rows = []
for t, U, arms in (("By earlier rosters", due, ("on",)), ("By attendance", main, ("on", "unseen"))):
    for lab, D in (
        ("all applications", U),
        ("without the applications of these co-PIs", U[~U["project_num"].isin(own)]),
        ("these reviewers removed, applications kept", kept[t]),
    ):
        rows += lines(f"{t}: {lab}", D, M.fit(D, arms=arms))
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "own_reviewers.csv", index=False)
counts = [
    ("applications with a co-PI at another institution, meetings from 2017", len(out), len(own)),
    ("reviewer-application rows", int(V["project_num"].isin(out).sum()), len(s)),
    (
        "   on the rosters of the year before the due date",
        int((V["vis"] & V["project_num"].isin(out)).sum()),
        int(s["vis"].sum()),
    ),
    (
        "applications compared by earlier rosters",
        due["project_num"].nunique(),
        len(own & set(due["project_num"])),
    ),
    (
        "applications compared by attendance",
        main["project_num"].nunique(),
        len(own & set(main["project_num"])),
    ),
]
N = pd.DataFrame(counts, columns=["what", "n", "of them, the co-PI is a reviewer of the section"])
N.to_csv(RESULTS / "own_reviewers_counts.csv", index=False)
print(N.to_string(index=False))
print(
    R[
        [
            "analysis",
            "band",
            "applications",
            "listed_n",
            "listed_hits",
            "off_roster_n",
            "off_roster_hits",
            "excess_per_1000_institutions",
            "institutions_lo",
            "institutions_hi",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
