"""Dated captures of the membership pages of the four MRC research boards from the Wayback Machine.

    uv run python -I src/mrc_rosters_fetch.py

For each board and each of the three addresses the page has had (www.mrc.ac.uk, mrc.ukri.org, www.ukri.org),
lists the captures with status 200 and fetches the first capture of every distinct content digest, unmodified
(id_). Writes work_mrc/raw/boards/<board>/<timestamp>.html and work_mrc/raw/boards/captures.csv. One request
at a time, 2 seconds apart; stops on 403 or 429.
"""

import csv
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

RAW = ROOT / "work_mrc" / "raw" / "boards"
OLD = "about/our-structure/research-boards-panels/"
NEW = "www.ukri.org/about-us/mrc/board-and-panel-membership/"
BOARDS = {
    "IIB": ("infections-immunity-board", "infections-and-immunity-board"),
    "MCMB": ("molecular-cellular-medicine-board", "molecular-and-cellular-medicine-board"),
    "NMHB": ("neurosciences-mental-health-board", "neurosciences-and-mental-health-board"),
    "PSMB": ("population-systems-medicine-board", "population-and-systems-medicine-board"),
}


def get(url: str) -> bytes:
    for attempt in range(4):
        time.sleep(2 + 30 * attempt)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                raise SystemExit(f"stopped: HTTP {e.code} for {url}") from e
            if attempt == 3:
                print("failed", e.code, url, flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 3:
                print("failed", e, url, flush=True)
    return b""


rows = []
for b, (old, new) in BOARDS.items():
    (RAW / b).mkdir(parents=True, exist_ok=True)
    seen = set()
    for page in (f"www.mrc.ac.uk/{OLD}{old}/", f"mrc.ukri.org/{OLD}{old}/", f"{NEW}{new}/"):
        cdx = get(
            "https://web.archive.org/cdx/search/cdx?url="
            + page
            + "&fl=timestamp,original,digest&filter=statuscode:200"
        ).decode()
        for line in cdx.splitlines():
            ts, orig, dig = line.split(" ")
            if dig in seen:
                continue
            seen.add(dig)
            p = RAW / b / f"{ts}.html"
            if not p.exists():
                body = get(f"https://web.archive.org/web/{ts}id_/{orig}")
                if not body:
                    continue
                p.write_bytes(body)
            rows.append((b, ts, orig, dig))
        print(b, page, len(rows), flush=True)
with (RAW / "captures.csv").open("w", newline="") as f:
    csv.writer(f).writerows([("board", "timestamp", "url", "digest"), *rows])
print("done", len(rows), flush=True)
