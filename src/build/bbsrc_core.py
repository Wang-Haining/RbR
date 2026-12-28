"""Core members of BBSRC Research Committees A to E, from archived copies of the committee pages.

    uv run python -I src/build/bbsrc_core.py

Reads work_bbsrc/in/core/{committee}_{timestamp}.html (Internet Archive captures of the page of each committee) and
writes work_bbsrc/in/core.csv: committee, captured, last, first, organization, one row per member and capture.
"""

import html
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN_BBSRC as IN  # noqa: E402

TITLE = re.compile(r"^(Professor|Prof\.?|Dr\.?|Mr|Mrs|Ms|Miss|Sir|Dame)\s+", re.I)
rows = []
for f in sorted((IN / "core").glob("*.html")):
    com, ts = f.stem.split("_")
    t = f.read_text(encoding="utf8", errors="ignore")
    m = re.search(r"<h2>\s*Core members\s*</h2>(.*?)<h2", t, flags=re.S | re.I)
    if not m:
        print("no core list:", f.name, len(t))
        continue
    body = re.sub(r"<br\s*/?>|</p>|</li>", "\n", m.group(1))
    for line in html.unescape(re.sub(r"<[^>]+>", "", body)).replace("\xa0", " ").split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line or line.lower().startswith("for a list"):
            continue
        line = re.sub(r"\((?:[^)]*Chair[^)]*|[^)]*leave[^)]*)\)", "", line)
        parts = re.split(r"\s+[-–—]\s*|\s*[-–—]\s+", line, maxsplit=1)
        if len(parts) < 2:
            print("line without an organisation:", f.name)
            continue
        name = TITLE.sub("", TITLE.sub("", parts[0].strip())).strip()
        toks = name.split(" ")
        rows.append((com.upper(), ts[:8], toks[-1], " ".join(toks[:-1]), parts[1].strip(" -–")))
C = pd.DataFrame(rows, columns=["committee", "captured", "last", "first", "organisation"])
C.to_csv(IN / "core.csv", index=False)
print(C.groupby(["committee", "captured"]).size().unstack(0).fillna(0).astype(int).to_string())
