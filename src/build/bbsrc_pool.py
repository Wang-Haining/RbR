"""BBSRC Pool of Experts as listed on its public page before each round.

    uv run python -I src/build/bbsrc_pool.py

Reads the archived captures of the Pool of Experts page (work_bbsrc/in/pool_raw/pool_YYYYMMDD.html; Internet
Archive, the file name carries the capture date) and writes work_bbsrc/in/pool.csv: captured, first, last,
organization. Research Committees A to D draw the additional members of each meeting from this pool."""

import html
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN_BBSRC as IN  # noqa: E402

TITLE = r"^(?:Dr|Professor|Prof|Mr|Ms|Mrs|Miss)\.?\s+"
rows = []
for f in sorted((IN / "pool_raw").glob("pool_*.html")):
    cap = re.search(r"(\d{8})", f.name).group(1)
    t = f.read_text(errors="ignore")
    t = t[t.index("<h3>A</h3>") :]
    t = t[: t.index("</article>")] if "</article>" in t else t
    for m in re.finditer(
        r"<tr>\s*<td>[^<]*</td>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*<td>([^<]*)</td>", t
    ):
        rows.append((cap, *(html.unescape(x).strip() for x in m.groups())))
    for line in re.split(r"<br\s*/?>|</p>|<p>", t):
        s = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", line))).strip()
        m = re.match(r"^(.{3,70}?)\s+(?:–|-)\s*(.+)$", s)
        if not m or "Return to top" in s:
            continue
        w = re.sub(TITLE, "", m.group(1)).split()
        if len(w) >= 2:
            rows.append((cap, " ".join(w[:-1]), w[-1], m.group(2).strip()))
D = pd.DataFrame(rows, columns=["captured", "first", "last", "organisation"]).drop_duplicates()
D.to_csv(IN / "pool.csv", index=False)
print(D.groupby("captured").size().to_string())
