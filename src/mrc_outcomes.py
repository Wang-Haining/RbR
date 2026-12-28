"""MRC research boards: application references by board meeting, from the published funding-decision
workbooks.

    uv run python -I src/mrc_outcomes.py

Reads work_mrc/raw/outcomes/<board>/*.xlsx (the workbooks linked from the four "funding decisions" pages of
ukri.org; one per board meeting). The sheet used is the grid of references under the scores 10 to 1; the
template sheet named Example (the same 44 references in every workbook that carries it) is skipped. A
reference is funded when its cell has the color of the legend cell Funded, Award or Successful. A workbook
that repeats the references of an earlier meeting of the same board is left out. Writes
work_mrc/in/meetings.csv (board, meeting month, file, sheet, counts) and work_mrc/in/refs.csv (board,
meeting, reference, score, funded).
"""

import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

W = ROOT / "work_mrc"
BOARD = {
    "infections-and-immunity-board": "IIB",
    "molecular-and-cellular-medicine-board": "MCMB",
    "neurosciences-and-mental-health-board": "NMHB",
    "population-and-systems-medicine-board": "PSMB",
}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october"]
MONTHS += ["november", "december"]
REF = re.compile(r"^(MR/[A-Z]\d{5}[\dX]/\d|APP\d+)$")
TEMPLATE = "MR/L018047/1"
YES, NO = {"funded", "award", "successful"}, {"unfunded", "decline", "unsuccessful"}


def when(text: str) -> str:
    """Year and month of the meeting from a title or file name."""
    t = text.lower().replace("febraury", "february")
    y = re.findall(r"(20[12]\d)", t)
    m = [k for k in MONTHS if k in t] or [k for k in MONTHS if re.search(rf"(?<![a-z]){k[:3]}(?![a-z])", t)]
    return f"{y[-1]}-{MONTHS.index(m[0]) + 1:02d}" if y and m else ""


def rgb(c) -> str:
    v = c.fill.fgColor.rgb if c.fill is not None and c.fill.fill_type else ""
    return v if isinstance(v, str) else ""


def grid(ws) -> dict | None:
    """References of a sheet laid out as a grid under a row of scores."""
    cells = [c for row in ws.iter_rows() for c in row if c.value is not None]
    val = {c: str(c.value).strip() for c in cells}
    refs = [c for c in cells if REF.match(val[c])]
    rows: dict = {}
    for c in cells:
        if val[c] in {"10", "9", "8", "7", "6", "5", "4", "3", "2", "1"}:
            rows.setdefault(c.row, {})[c.column] = val[c]
    head = next((r for r in sorted(rows) if len(rows[r]) >= 6), None)
    if not refs or head is None or any(val[c] == TEMPLATE for c in refs):
        return None
    legend = {val[c].lower(): rgb(c) for c in cells if val[c].lower() in YES | NO}
    yes = {v for k, v in legend.items() if k in YES and v}
    no = {v for k, v in legend.items() if k in NO and v}
    title = next((val[c] for c in cells if len(val[c]) > 12 and "board" in val[c].lower()), "")
    out = []
    for c in refs:
        f = True if rgb(c) in yes else False if rgb(c) in no else None
        out.append((val[c], rows[head].get(c.column, ""), f))
    return {"title": title, "sheet": ws.title, "refs": out}


meet, refs, seen = [], [], {}
for d, b in BOARD.items():
    for f in sorted((W / "raw" / "outcomes" / d).glob("*.xlsx")):
        got = [g for g in map(grid, openpyxl.load_workbook(f).worksheets) if g]
        if len(got) != 1:
            print("check", f.name, [(g["sheet"], len(g["refs"])) for g in got])
        if not got:
            continue
        g = max(got, key=lambda g: len(g["refs"]))
        date = when(f.name.split("-", 2)[-1]) or when(g["title"]) or when(g["sheet"])
        same = [m for m in meet if m[0] == b and seen.get((b, m[1])) == {x[0] for x in g["refs"]}]
        if same:  # a second workbook with the references of another meeting of the board
            print("duplicate of", same[0][1], "left out:", f.name)
            continue
        seen[(b, date)] = {x[0] for x in g["refs"]}
        fl = [x[2] for x in g["refs"]]
        meet.append(
            (
                b,
                date,
                g["title"],
                f.name,
                g["sheet"],
                len(fl),
                fl.count(True),
                fl.count(False),
                fl.count(None),
            )
        )
        refs += [(b, date, *x) for x in g["refs"]]
M = pd.DataFrame(
    meet, columns=["board", "meeting", "title", "file", "sheet", "n", "funded", "unfunded", "unknown"]
)
R = pd.DataFrame(refs, columns=["board", "meeting", "reference", "score", "funded"])
M.sort_values(["board", "meeting"]).to_csv(W / "in" / "meetings.csv", index=False)
R.to_csv(W / "in" / "refs.csv", index=False)
print(
    M.sort_values(["board", "meeting"])[
        ["board", "meeting", "sheet", "n", "funded", "unfunded", "unknown"]
    ].to_string()
)
print(
    len(R),
    "rows;",
    R["reference"].nunique(),
    "references;",
    int(R["reference"].str.startswith("MR/").sum()),
    "MR",
)
print("references in more than one meeting:", int(R["reference"].duplicated().sum()))
print(
    "meetings by board:",
    M.groupby("board")["meeting"].nunique().to_dict(),
    "duplicate board-months:",
    int(M.duplicated(["board", "meeting"]).sum()),
    "undated:",
    int((M["meeting"] == "").sum()),
)
