"""Fetch the meeting rosters of one shard of committees from the public eRA roster site (about one request per
1.3 s).

    uv run python -I src/build/fetch_shard.py SHARD NSHARDS

Reads tmp/committee_list.csv (committee_list.py), takes every NSHARDS-th committee starting at SHARD, saves
the roster pages under tmp/rosters_raw/ and writes tmp/rosters_shardNN.csv, one row per person per meeting.
"""

import csv
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from fetch_rosters import parse_roster  # noqa: E402

from paths import TMP  # noqa: E402

RAW = TMP / "rosters_raw"
BASE = "https://public.era.nih.gov/pubroster"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
shard, nshards = int(sys.argv[1]), int(sys.argv[2])


def get(url: str, path: Path) -> str:
    if path.exists() and path.stat().st_size > 2000:
        return path.read_text(encoding="utf-8", errors="replace")
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                text = r.read().decode("utf-8", errors="replace")
            path.write_text(text, encoding="utf-8")
            time.sleep(1.6)
            return text
        except Exception:  # network error: wait and retry
            time.sleep(5 * 2**k)
    return ""


RAW.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
with open(TMP / "committee_list.csv") as fh:
    rows = list(csv.DictReader(fh))
mine = [r for i, r in enumerate(rows) if i % nshards == shard]
out = []
for r in mine:
    cid, code = r["cid"], r["key"]
    for y in range(2014, 2027):
        idx = get(f"{BASE}/standingCommitteRoster.era?CID={cid}&YEAR={y}", RAW / f"{cid}_index_{y}.html")
        for a in sorted(set(re.findall(r"preRosIndex\.era\?AGENDA=(\d+)&(?:amp;)?CID=" + cid, idx))):
            page = get(f"{BASE}/preRosIndex.era?AGENDA={a}&CID={cid}", RAW / f"{cid}_{a}.html")
            for x in parse_roster(page):
                out.append({"code": code, "cid": cid, "agenda": a, "list_year": y, **x})
    print(code, cid, len(out), flush=True)
if out:
    with open(TMP / f"rosters_shard{shard:02d}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
print("rows", len(out))
