"""One shard of the ROR matching of ror_full.py: every NSHARDS-th institution string not yet cached.

    uv run python -I src/build/ror_full_shard.py SHARD NSHARDS inst_strings.txt org_strings.txt

Reads one string per line from the named files in in/ (assemble.py), skips strings found in any
in/ror_cache*.json, and writes in/ror_cache_SHARD.json in the format of ror_full.py.
"""

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import ror_fix  # noqa: E402

from paths import IN  # noqa: E402

SH, NSH = int(sys.argv[1]), int(sys.argv[2])
CACHE = IN / f"ror_cache_{SH}.json"
base = {}
for f in IN.glob("ror_cache*.json"):
    base.update(json.loads(f.read_text()))
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
strings = []
for f in sys.argv[3:]:
    strings += [x.strip() for x in (IN / f).read_text().splitlines() if x.strip()]
todo = [s for i, s in enumerate(dict.fromkeys(strings)) if i % NSH == SH and s not in base]
for i, s in enumerate(todo):
    best, cs = ror_fix.pick(s)  # one API call, then a place rule among high-scoring candidates
    chosen = next(
        (c for c in cs if c["chosen"] and not c["name"].endswith("System")), None
    )  # a university system would merge campuses
    if chosen:
        cache[s] = {
            "id": chosen["id"],
            "name": chosen["name"],
            "score": chosen["score"],
            "chosen": True,
            "rule": "ror",
        }
    elif best:
        cache[s] = {
            "id": best["id"],
            "name": best["name"],
            "score": best["score"],
            "chosen": False,
            "rule": "place",
        }
    else:
        cache[s] = {"id": "", "name": "", "score": 0, "chosen": False, "rule": ""}
    if i % 100 == 99:
        CACHE.write_text(json.dumps(cache, ensure_ascii=False))
CACHE.write_text(json.dumps(cache, ensure_ascii=False))
mine = [s for s in cache]
n = len(mine)
print(
    "strings",
    n,
    "| ror",
    sum(cache[s]["rule"] == "ror" for s in mine),
    "| place",
    sum(cache[s]["rule"] == "place" for s in mine),
    "| unmatched",
    sum(cache[s]["rule"] == "" for s in mine),
)
