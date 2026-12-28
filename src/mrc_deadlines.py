"""MRC research boards: closing date and meeting date of each round, from archived captures of MRC's
application-deadlines table.

    uv run python -I src/mrc_deadlines.py

Reads work_mrc/raw/rule/deadlines_<capture date>.html (mrc.ukri.org/funding/deadlines/ on the Wayback
Machine) and work_mrc/in/meetings.csv. For each research-board round the row of the latest capture is kept.
Each published outcome workbook is matched to the round of its board whose meeting starts in the same
month or the month before or after. Writes work_mrc/in/rounds.csv (board, meeting month of the workbook,
closing date, meeting date, capture). Workbooks with no round on the table have no closing date and are
not used.
"""

import html
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

W = ROOT / "work_mrc"
BOARD = {"MCMB": "molecular", "IIB": "infections", "NMHB": "neurosciences", "PSMB": "population"}
rows = []
for f in sorted((W / "raw" / "rule").glob("deadlines_*.html")):
    for r in re.findall(r"(?s)<tr.*?</tr>", f.read_text(errors="replace")):
        c = [
            re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()
            for x in re.findall(r"(?s)<t[dh].*?</t[dh]>", r)
        ]
        if len(c) < 9 or not re.search(r"(?i)research boards?:", c[0]) or "New Investigator" in c[0]:
            continue
        b = next(k for k, v in BOARD.items() if v in c[0].lower())
        rows.append((b, c[0], c[6][:8], c[8][:8], f.stem[-8:]))
D = pd.DataFrame(rows, columns=["board", "round", "closing", "meets", "capture"])
D["closing"] = pd.to_datetime(D["closing"], format="%d/%m/%y")
D["meets"] = pd.to_datetime(D["meets"], format="%d/%m/%y")
D["key"] = (
    D["closing"].dt.year * 12 + D["closing"].dt.month
)  # a round keeps its closing month across captures
D = D.sort_values("capture").drop_duplicates(["board", "key"], keep="last")
M = pd.read_csv(W / "in" / "meetings.csv", dtype=str)
out = []
for _, m in M.iterrows():
    t = pd.Timestamp(m["meeting"] + "-15")
    d = D[(D["board"] == m["board"]) & ((D["meets"] - t).abs().dt.days <= 46)]
    if len(d):
        d = d.iloc[(d["meets"] - t).abs().argsort().iloc[:1]]
        out.append(
            (
                m["board"],
                m["meeting"],
                d["closing"].iat[0].date(),
                d["meets"].iat[0].date(),
                d["capture"].iat[0],
            )
        )
R = pd.DataFrame(out, columns=["board", "meeting", "closing", "meets", "capture"])
assert not R.duplicated(["board", "closing"]).any()
R.to_csv(W / "in" / "rounds.csv", index=False)
lag = (pd.to_datetime(R["meets"]) - pd.to_datetime(R["closing"])).dt.days
print(R.to_string())
print(
    f"rounds on the table {len(D)}; outcome workbooks {len(M)}, with a round {len(R)}; days from closing "
    f"date to meeting: median {lag.median():.0f}, range {lag.min()} to {lag.max()}"
)
print("rounds on the table without a workbook:")
print(
    D[
        ~D.set_index(["board", "closing"]).index.isin(
            R.assign(closing=pd.to_datetime(R["closing"])).set_index(["board", "closing"]).index
        )
    ][["board", "round", "closing", "meets"]].to_string()
)
