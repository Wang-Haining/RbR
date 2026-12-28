"""Both tests when the comparison group may include institutions with somebody else on the rosters.

    uv run python -I src/use_exante/blocking.py

Three versions of the comparison group: the rule as used (nobody of the institution on the rosters of the year before the due date, or at the
meeting), only institutions with a standing reviewer left out, and no such rule. Writes results/nih/use_exante/blocking.csv."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines  # noqa: E402
from shared import KEEP_IN, RESULTS, UN, M  # noqa: E402

T = UN["load"]()
ROLE = pd.read_parquet(KEEP_IN / "rosters.parquet")
KEY = ["project_num", "cid"]
A0 = T["apps"].copy()
EMPTY = pd.Series([[] for _ in range(len(A0))], index=A0.index)
rows = []
for t, fn, col, name, arms in (
    ("By earlier rosters", UN["due_units"], "vis_cids_any", "year", ("on",)),
    ("By attendance", UN["main_units"], "meeting_cids_any", "meeting", ("on", "unseen")),
):
    blocked = (
        A0[["project_num", col]]
        .explode(col)
        .dropna()
        .rename(columns={col: "cid"})
        .drop_duplicates()
        .assign(there=True)
    )
    T["apps"] = A0.assign(**{col: EMPTY})
    U = fn(T)
    T["apps"] = A0
    U = U.merge(blocked, on=KEY, how="left").merge(ROLE, on=KEY, how="left")
    U["there"], U[f"{name}_standing"] = U["there"].fillna(False).astype(bool), U[f"{name}_standing"].fillna(0)
    for lab, s in (
        ("rule as used", ~U["there"]),
        (
            "only the institutions with a standing reviewer left out",
            ~(U["there"] & (U[f"{name}_standing"] > 0)),
        ),
        ("no such rule", U["there"] | True),
    ):
        V = U[(U["unit"] != "off") | s]
        C = M.compared(UN["finish"](V.drop(columns=["band", "size5", "pf5"]), V["inst_size"].tolist()))
        r = lines(f"{t}: {lab}", C, M.fit(C, arms=arms))
        rows += [{"test": t} | x for x in r]
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "blocking.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 80)
print(
    R[
        [
            "analysis",
            "band",
            "applications",
            "study_sections",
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
