"""Match institution strings to ROR ids with the public ROR affiliation API and the place rule of ror_fix.py.

    uv run python -I src/build/ror_full.py inst_strings.txt org_strings.txt

Reads one string per line from the named files in in/ (assemble.py) and keeps a cache in in/ror_cache.json
{string: {"id", "name", "score", "chosen", "rule"}}; rule is "ror" when the API chose it, "place" when settled
by the city or state of a high-scoring candidate, "" when unmatched.
"""

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import ror_fix  # noqa: E402

from paths import IN  # noqa: E402

CACHE = IN / "ror_cache.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
strings = []
for f in sys.argv[1:]:
    strings += [x.strip() for x in (IN / f).read_text().splitlines() if x.strip()]
todo = [s for s in dict.fromkeys(strings) if s not in cache]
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
n = len(set(strings))
print(
    "strings",
    n,
    "| ror",
    sum(cache[s]["rule"] == "ror" for s in set(strings)),
    "| place",
    sum(cache[s]["rule"] == "place" for s in set(strings)),
    "| unmatched",
    sum(cache[s]["rule"] == "" for s in set(strings)),
)
