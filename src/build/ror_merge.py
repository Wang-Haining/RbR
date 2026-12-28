"""Join the answers of the ROR matching into one file, after the first pass and after the second.

    uv run python -I src/build/ror_merge.py first     # in/ror_cache*.json -> in/ror_merged.json
    uv run python -I src/build/ror_merge.py second    # and in/ror_retry2_*.json -> in/ror_final.json

The first pass is ror_full.py or ror_full_shard.py, the second ror_retry2.py; a string answered in the second pass takes
that answer. ror_filter.py then reads in/ror_final.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN  # noqa: E402

step = sys.argv[1]
assert step in ("first", "second"), step
if step == "first":
    parts, dest = sorted(IN.glob("ror_cache*.json")), IN / "ror_merged.json"
else:
    parts, dest = [IN / "ror_merged.json", *sorted(IN.glob("ror_retry2_*.json"))], IN / "ror_final.json"
d = {}
for f in parts:
    d.update(json.loads(f.read_text()))
dest.write_text(json.dumps(d, ensure_ascii=False))
print(f"{len(parts)} files, {len(d)} strings, {sum(bool(v['id']) for v in d.values())} with a ROR id")
