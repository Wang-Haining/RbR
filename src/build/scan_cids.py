"""Index NIH review committees by committee number from the public eRA roster site, one request per second.

    uv run python -I src/build/scan_cids.py LOW HIGH

Writes tmp/committees_LOW.csv (cid, code, name, years) for committee numbers LOW to HIGH - 1;
committee_list.py reads these files.
"""

import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import TMP  # noqa: E402

TMP.mkdir(parents=True, exist_ok=True)
lo, hi = int(sys.argv[1]), int(sys.argv[2])
out = TMP / f"committees_{lo}.csv"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["cid", "code", "name", "years"])
    for cid in range(lo, hi):
        url = f"https://public.era.nih.gov/pubroster/standingCommitteRoster.era?CID={cid}"
        text = ""
        for k in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                    text = r.read().decode("utf-8", errors="replace")
                break
            except Exception:  # network error: wait and retry
                time.sleep(5 * 2**k)
        m = re.search(r"<main.*?</main>", text, flags=re.S)
        body = m.group(0) if m else ""
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.S)
        cells = []
        for row in rows:
            c = [
                re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()
                for x in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
            ]
            if len(c) >= 3 and c[0]:
                cells = c
                break
        years = ",".join(sorted(set(re.findall(r"<option[^>]*>\s*(20\d\d)\s*</option>", body))))
        if cells:
            w.writerow([cid, cells[0], cells[2] if len(cells) > 2 else "", years])
            f.flush()
        time.sleep(1.0)
