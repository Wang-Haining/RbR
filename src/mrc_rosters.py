"""MRC research boards: members and their organizations on each dated capture of the board's membership
page.

    uv run python -I src/mrc_rosters.py

Reads work_mrc/raw/boards/<board>/<timestamp>.html (mrc_rosters_fetch.py). On each capture the members are
the list items, and paragraphs that open with a title, between the page heading and the head-office
contacts. A line reads "Professor First Last (role), unit, organization"; the organization is the part that
names a university when there is one, otherwise the last part naming an institute, school, college, hospital
or trust, otherwise the last part. Writes work_mrc/in/members.csv (board, captured, heading, co-opted, last,
first, role, organization, affiliation, line) and prints, per board, the captures and the number of members
on each.
"""

import html
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

W = ROOT / "work_mrc"
TITLE = r"(?:Professor|Prof\.?|Dr\.?|Sir|Dame|Mr\.?|Mrs\.?|Ms\.?|Miss|Baroness|Lord)"
PART = {"de", "van", "von", "der", "den", "le", "la", "di", "del", "da", "dos", "st", "ter", "ten"}
UNI = re.compile(r"(?i)universit|imperial college|king.?s college|college london")
INST = re.compile(r"(?i)institut|school|college|hospital|trust|centre|center|laborator")


def text(s: str) -> str:
    s = html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("\xa0", " ").replace("’", "'")
    return re.sub(r"\s+", " ", s).strip()


def member(line: str) -> tuple | None:
    s = re.sub(r"\(PDF, *\d+ ?[KM]B\)", "", line)
    s = re.sub(r"\s+,", ",", s).strip(" .;")
    m = re.match(rf"((?:{TITLE} +)+)(.*)", s)
    if not m:
        return None
    s = m.group(2)
    role = " ".join(re.findall(r"\(([^)]*(?:[Cc]hair|member|Member)[^)]*)\)", s))
    s = re.sub(r"\([^)]*\)", "", s)
    name, _, aff = s.partition(",")
    name = re.sub(rf"^(?:{TITLE} +)+", "", name.strip(" ,")).strip()
    tk = name.split()
    if len(tk) < 2 or len(tk) > 6:
        return None
    k = len(tk) - 1
    while k > 1 and tk[k - 1].lower() in PART:
        k -= 1
    parts = [p.strip(" .\u200b") for p in aff.split(",") if p.strip(" .\u200b")]
    for i in range(len(parts) - 1, 0, -1):  # "Queen Mary, University of London", "Crescendo Biologics, Ltd"
        if parts[i] in ("University of London", "Ltd", "Limited", "plc", "Inc"):
            parts[i - 1 : i + 1] = [parts[i - 1] + " " + parts[i]]
    uni, inst = [p for p in parts if UNI.search(p)], [p for p in parts if INST.search(p)]
    org = uni[0] if uni else inst[-1] if inst else parts[-1] if parts else ""
    return " ".join(tk[k:]), " ".join(tk[:k]), role, org, ", ".join(parts)


rows = []
for d in sorted(p for p in (W / "raw" / "boards").iterdir() if p.is_dir()):
    for f in sorted(d.glob("*.html")):
        t = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", "", f.read_text(errors="replace"))
        i = t.find("<h1")
        j = re.search(
            r"(?i)head office contacts?|<h\d[^>]*>\s*(?:<strong>)?\s*Contacts?\b|<aside|<footer", t[i:]
        )
        body = t[i : i + j.start()] if j else t[i:]
        heading, coopt = "", False
        for tag, inner in re.findall(r"(?s)<(h[2-6]|li|p)\b[^>]*>(.*?)</\1>", body):
            x = text(inner)
            if tag.startswith("h") or (tag == "p" and re.match(r"(?i)(board )?membership|co-?opted", x)):
                coopt = bool(re.search(r"(?i)co-?opt", x))
                heading = x if not coopt else heading
                continue
            got = member(x)
            if got:
                rows.append((d.name, f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:8]}", heading, coopt, *got, x))
M = pd.DataFrame(
    rows,
    columns=[
        "board",
        "captured",
        "heading",
        "coopted",
        "last",
        "first",
        "role",
        "organisation",
        "affiliation",
        "line",
    ],
).drop_duplicates(["board", "captured", "last", "first"])
M.to_csv(W / "in" / "members.csv", index=False)
for b, g in M.groupby("board"):
    n = g.groupby("captured").size()
    print(
        b,
        "captures",
        len(n),
        "from",
        n.index.min(),
        "to",
        n.index.max(),
        "| members per capture",
        n.min(),
        "to",
        n.max(),
        "| people",
        g[["last", "first"]].drop_duplicates().shape[0],
        "| no organisation",
        int((g["organisation"] == "").sum()),
    )
    files = {f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:8]}" for p in (W / "raw" / "boards" / b).glob("*.html")}
    print("  captures with no member read:", sorted(files - set(n.index)))
    print(
        "  headings:",
        g.drop_duplicates("heading").groupby("heading")["captured"].min().sort_values().to_dict(),
    )
