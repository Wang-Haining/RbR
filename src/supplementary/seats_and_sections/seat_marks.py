"""Seat changes that are not plain first gains or last losses, and the main estimates without them.

Marks, for every change of seat_events.py: the institution had held a seat on the section more than three years before (or came back later); two or
more reviewers at once; the reviewer moved between institutions with the seat; the reviewer held a standing seat on another study section in the year
before a gain (or took one up in the year after a loss), which is also what a renamed or merged section looks like. Also marked: the institution was
seated on another section of the same review group in that year. Same rows, matched institutions and weights as seat_estimate.py. Writes
seat_marks.csv."""

# ruff: noqa: B023, E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seat_lib import *

r = pd.read_parquet(TABLES / "rosters.parquet", columns=["code", "person", "cid", "date", "temp"])
r = r[~r["temp"]].copy()
r["d"] = day(r["date"])
G = groups()
of_section = {
    k: (v["d"].to_numpy(), v["cid"].to_numpy(), v["person"].to_numpy()) for k, v in r.groupby("code")
}
of_person = {k: (v["d"].to_numpy(), v["code"].to_numpy()) for k, v in r.groupby("person")}
r["g"] = r["code"].map(G)
of_group = {
    k: (v["d"].to_numpy(), v["code"].to_numpy())
    for k, v in r[(r["cid"] != "") & r["g"].notna()].groupby(["g", "cid"])
}
out = []
for z in E.itertuples():
    gain = z.kind == "entry"
    t = np.datetime64(z.b if gain else z.e, "D")
    d, c, p = of_section[z.code]
    near = lambda x: (x < t) & (x >= t - Y1) if gain else (x > t) & (x <= t + Y1)
    here = p[(d == t) & (c == z.cid)]
    back = bool((d[c == z.cid] < t).any() if gain else (d[c == z.cid] > t).any())
    other = any(((of_person[q][1] != z.code) & near(of_person[q][0])).any() for q in here)
    gd, gc = of_group[(z.g, z.cid)]
    out.append(
        (z.ev, back, len(set(here)) > 1, bool(z.moved), bool(other), bool(((gc != z.code) & near(gd)).any()))
    )
M_ = pd.DataFrame(out, columns=["ev", "returned", "several", "moved", "other_section", "group"]).set_index(
    "ev"
)
K = M_.join(META["kind"])
names = {
    "returned": "the institution had held a seat before, or came back later (more than three years apart)",
    "several": "two or more members at once",
    "moved": "the member moved between institutions with the seat",
    "other_section": "the member came from, or went to, a seat on another study section within a year",
    "group": "the institution was seated on another section of the lineage group in that year",
}
rows = [
    {
        "change": k,
        "item": lab,
        "events": int(K.loc[K["kind"] == k, c].sum()),
        "of": int((K["kind"] == k).sum()),
    }
    for k in ("entry", "exit")
    for c, lab in names.items()
]
drop = K["returned"] | K["moved"] | K["other_section"]
for n, o in enumerate(("co-PI at the institution", "co-PI at the institution, not a member of the section")):
    R = per_event(
        pd.read_parquet(
            TABLES / f"seat_rows_{n}.parquet", columns=["ev", "row", "side", "round", "t", "y", "c", "cy"]
        )
    )
    for k in ("entry", "exit"):
        for lab, m in (
            ("all events", np.ones(len(R), bool)),
            (
                "without returns, moves between institutions and members from or to another section",
                ~drop.reindex(R.index).to_numpy(bool),
            ),
            (
                "institution not seated elsewhere in the lineage group in that year",
                ~K["group"].reindex(R.index).to_numpy(bool),
            ),
        ):
            rows.append(row(R[(R["kind"] == k) & m], change=k, item=f"{o}: {lab}"))
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "seat_marks.csv", index=False)
print(
    R[
        [
            "change",
            "item",
            "events",
            "of",
            "with_outcome_before",
            "with_outcome_after",
            "difference",
            "lo",
            "hi",
        ]
    ]
    .round(2)
    .to_string()
)
