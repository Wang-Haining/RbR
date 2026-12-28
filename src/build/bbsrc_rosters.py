"""BBSRC research committee membership by round, from the membership lists UKRI publishes for each
responsive-mode round.

    uv run python -I src/build/bbsrc_rosters.py

Reads work_bbsrc/in/raw/*.txt (pdftotext -layout of each list) and writes work_bbsrc/in/rosters.csv with one
row per round, committee and member: round (e.g. 2019RM2), committee (A to E), last, first, organization,
role, meeting date when the list gives one.
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN_BBSRC  # noqa: E402

R = IN_BBSRC
TITLES = r"(?:Professor|Prof\.?|Dr\.?|Mr\.?|Mrs\.?|Ms\.?|Miss|Sir|Dame)\s+"
LABELS = (
    r"Chair \(Research Organisation\)|Deputy Chairs?|Committee Members|\(Research "
    r"Organisation\)|Chair\b|Members\b"
)


def round_of(name: str) -> str:
    m = re.search(r"(20\d\d)-?RM-?(\d)", name) or re.search(r"(\d\d)RM(\d)", name)
    y = int(m.group(1))
    return f"{y if y > 100 else 2000 + y}RM{m.group(2)}"


def split_name(s: str) -> tuple:
    s = re.sub(r"\s+", " ", re.sub("^(" + TITLES + ")+", "", s.strip())).strip(" ,")
    if "," in s:
        last, first = [x.strip() for x in s.split(",", 1)]
    else:
        parts = s.split(" ")
        k = len(parts) - 1
        while k > 1 and parts[k - 1].lower() in {
            "de",
            "van",
            "von",
            "der",
            "den",
            "le",
            "la",
            "del",
            "di",
            "da",
        }:
            k -= 1
        first, last = " ".join(parts[:k]), " ".join(parts[k:])
    return last, first


rows = []
for f in sorted((R / "raw").glob("*.txt")):
    rd, com, role, mdate = round_of(f.name), None, "Member", ""
    text = f.read_text(errors="ignore").replace("–", "-").replace("’", "'")
    lines = text.splitlines()
    paren = bool(re.search(r"\(Research Organisation\)", text))
    if paren:  # "First Last (Organisation)" entries, organisation may wrap
        parts = re.split(r"(?m)^\s*Committee ([A-E])\s*$", text)
        for com, body in zip(parts[1::2], parts[2::2], strict=False):
            role = "Chair"
            for seg in re.split(r"(Deputy Chairs?|Committee Members)", body):
                if seg.startswith("Deputy"):
                    role = "Deputy Chair"
                    continue
                if seg.startswith("Committee Members"):
                    role = "Member"
                    continue
                flat = re.sub(r"\s+", " ", re.sub(LABELS, " ", seg))
                # the first deputy chair and members can precede their label on the page; role follows the
                # last label seen
                for m in re.finditer(r"([A-Z][^()]{2,60}?)\s*\(([^()]+)\)", flat):
                    last, first = split_name(m.group(1))
                    rows.append((rd, com, last, first, m.group(2).strip(), role, ""))
        continue
    for ln in lines:
        h = re.match(r"\s*(?:\d\dRM\d[: ]+)?(?:Committee )?([A-E])(?::| Committee Membership|\s*$)", ln)
        if h and not re.search(r"\s{2,}", ln.strip()) or (h and "Committee Membership" in ln):
            com, role = h.group(1), "Member"
            continue
        d = re.match(r"\s*Panel meeting date:\s*(.+)", ln)
        if d:
            mdate = d.group(1).strip()
            continue
        s = ln.strip()
        if not s or com is None or s.startswith("Name"):
            continue
        if re.fullmatch(r"Chair|Deputy Chairs?|Members", s):
            role = {"Chair": "Chair", "Members": "Member"}.get(s, "Deputy Chair")
            continue
        cols = re.split(r"\s{2,}", s)
        if len(cols) >= 3 and cols[-1] in {"Chair", "Member", "Deputy Chair", "Deputy chair"}:
            last, first = split_name(cols[0])
            rows.append(
                (
                    rd,
                    com,
                    last,
                    first,
                    " ".join(cols[1:-1]),
                    cols[-1].title().replace("Deputy Chair", "Deputy Chair"),
                    mdate,
                )
            )
        elif re.search(r"\s-\s", s):
            nm, org = re.split(r"\s-\s", s, maxsplit=1)
            last, first = split_name(nm)
            rows.append((rd, com, last, first, org.strip(), role, mdate))

D = pd.DataFrame(
    rows, columns=["round", "committee", "last", "first", "organisation", "role", "meeting_date"]
).drop_duplicates(["round", "committee", "last", "first"])
D.to_csv(R / "rosters.csv", index=False)
print(D.groupby(["round", "committee"]).size().unstack(fill_value=0).to_string())
print(len(D), "rows;", D[["last", "first"]].drop_duplicates().shape[0], "distinct names")
