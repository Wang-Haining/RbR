"""How much of a roster can be named before the deadline, and how many of those named then review. Counts by meeting, no fit scores.

    uv run python -I src/supplementary/unit_of_exclusion/foresight.py

BBSRC  members on the committee's page and in the pool of experts, last archived copy before the deadline, against the people who attended the
       committee's meeting (src/build/bbsrc_opportunity_core.py for the lists and the name match).
MRC    members on the board's list in force at the closing date, against the list in force on the day of the meeting (src/mrc_opportunity.py).
       MRC publishes no attendance.
NIH    standing reviewers listed in the year before the due date who sat as standing reviewers: the figure of the main analysis (64.7%).
Intervals: 2,000 resamples of meetings, seed 42. Writes
results/supplementary/unit_of_exclusion/foresight.csv."""

import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "supplementary" / "unit_of_exclusion"
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "build")]
from bbsrc_dates import OUT, due_compact  # noqa: E402
from paths import IN_BBSRC as IN  # noqa: E402

rng = np.random.default_rng(42)
rows = []


def k(s) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def add(funder: str, what: str, num, den, unit: str = "meetings") -> None:
    num, den = np.asarray(num, float), np.asarray(den, float)
    ix = rng.integers(0, len(num), (2000, len(num)))
    b = 100 * num[ix].sum(1) / den[ix].sum(1)
    rows.append(
        {
            "funder": funder,
            "quantity": what,
            unit: len(num),
            "named": int(den.sum()),
            "of them": int(num.sum()),
            "%": 100 * num.sum() / den.sum(),
            "lo": np.percentile(b, 2.5),
            "hi": np.percentile(b, 97.5),
            "named per meeting, mean": den.mean(),
        }
    )


# ---- BBSRC
core = pd.read_csv(IN / "core.csv", dtype=str).fillna("")
core["nk"] = core["last"].map(k) + "|" + core["first"].map(k).str[:1]
snaps = {c: {d: set(g2["nk"]) for d, g2 in g.groupby("captured")} for c, g in core.groupby("committee")}
pool = pd.read_csv(IN / "pool.csv", dtype=str).fillna("")
pool["nk"] = pool["last"].map(k) + "|" + pool["first"].map(k).str[:1]
psn = {d: set(g["nk"]) for d, g in pool.groupby("captured")}
P = pd.read_parquet(OUT / "pairs.parquet", columns=["round", "committee", "person"]).drop_duplicates()
pp = P["person"].str.split("|", expand=True)
P["nk"] = pp[1].map(k) + "|" + pp[2].map(k).str[:1]
at = P.groupby(["round", "committee"])["nk"].agg(set)
of_round = P.groupby("round")["nk"].agg(set)
R = []
for (rd, com), who in at.items():
    due = due_compact(rd)
    b, pb = [d for d in sorted(snaps.get(com, {})) if d <= due], [d for d in sorted(psn) if d <= due]
    if b and pb:
        c, p = snaps[com][b[-1]], psn[pb[-1]]
        R.append(
            (
                rd,
                com,
                len(c),
                len(c & who),
                len(p),
                len(p & who),
                len(p & of_round[rd]),
                len(who),
                len(who & (c | p)),
                len(who & c),
            )
        )
R = pd.DataFrame(
    R,
    columns=[
        "round",
        "committee",
        "core",
        "core_at",
        "pool",
        "pool_at",
        "pool_round",
        "attend",
        "attend_named",
        "attend_core",
    ],
)
add(
    "BBSRC",
    "core members on the page before the deadline who attended the committee's meeting",
    R["core_at"],
    R["core"],
)
add(
    "BBSRC",
    "pool members named before the deadline who attended the committee's meeting",
    R["pool_at"],
    R["pool"],
)
one = R.drop_duplicates("round")
add("BBSRC", "   who attended any of the committees that round", one["pool_round"], one["pool"], "meetings")
add("BBSRC", "attendees named on either list before the deadline", R["attend_named"], R["attend"])
add("BBSRC", "   on the committee's page", R["attend_core"], R["attend"])

# ---- MRC
src = (ROOT / "src" / "mrc_opportunity.py").read_text()
ns = {"__file__": str(ROOT / "src" / "mrc_opportunity.py"), "__name__": "mrc_opportunity_setup"}
exec(src.split("# ---- applications, rounds, fit")[0], ns)
Q = pd.read_csv(ROOT / "work_mrc" / "in" / "rounds.csv", dtype=str)
apps = pd.read_parquet(ROOT / "work_mrc" / "fit" / "in" / "apps.parquet", columns=["round"])
Q = Q[(Q["meeting"] + Q["board"]).isin(set(apps["round"]))]
z, miss = [], 0
for q in Q.itertuples():
    a, b = ns["in_force"](q.board, pd.Timestamp(q.closing)), ns["in_force"](q.board, pd.Timestamp(q.meets))
    if a is None or b is None:
        miss += 1
        continue
    a, b = set(a["nkey"]), set(b["nkey"])
    z.append((len(a), len(a & b), len(b)))
z = np.array(z)
print("MRC meetings", len(Q), "| without an archived list at one of the two dates", miss)
add(
    "MRC",
    "members on the board's list at the closing date who are on the list on the day of the meeting",
    z[:, 1],
    z[:, 0],
)
add("MRC", "members on the day of the meeting who were on the list at the closing date", z[:, 1], z[:, 2])
rows.append(
    {
        "funder": "NIH",
        "quantity": "standing reviewers listed in the year before the due date who sat as standing reviewers (paper, 34,160 applications)",
        "named": 728057,
        "%": 64.7,
    }
)
T = pd.DataFrame(rows)
T.to_csv(RES / "foresight.csv", index=False)
pd.set_option("display.width", 230)
pd.set_option("display.max_colwidth", 110)
print(T.round(1).to_string(index=False))
