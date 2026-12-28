"""Keep a city/state-based institution match only when the matched name shares a distinctive word with the
string, with the city and state words removed from both sides.

    uv run python -I src/build/ror_filter.py

Reads in/ror_final.json and writes in/ror_final2.json, in the format of ror_full.py; a place match ("place" or
"place2") without a shared word is emptied.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN  # noqa: E402

d = json.loads((IN / "ror_final.json").read_text())
STOP = {
    "UNIVERSITY",
    "OF",
    "THE",
    "AT",
    "AND",
    "SCHOOL",
    "MEDICINE",
    "MEDICAL",
    "COLLEGE",
    "CENTER",
    "CENTRE",
    "INSTITUTE",
    "HEALTH",
    "SCIENCE",
    "SCIENCES",
    "HOSPITAL",
    "RESEARCH",
    "INC",
    "FOUNDATION",
    "SYSTEM",
    "CAMPUS",
    "DEPARTMENT",
    "DIVISION",
    "LLC",
    "CORPORATION",
    "STATE",
}
ABB = {
    "UNIV": "UNIVERSITY",
    "HLTH": "HEALTH",
    "SCI": "SCIENCE",
    "CTR": "CENTER",
    "INST": "INSTITUTE",
    "COLL": "COLLEGE",
    "RES": "RESEARCH",
    "HOSP": "HOSPITAL",
    "CAN": "CANCER",
    "TX": "TEXAS",
    "UCLA": "LOS ANGELES",
    "UCSF": "SAN FRANCISCO",
    "NY": "NEW YORK",
}


def toks(s):
    s = re.sub(r"[^A-Z ]", " ", s.upper())
    return {ABB.get(t, t) for t in s.split()} - STOP


kept = dropped = 0
for k, v in list(d.items()):
    if v.get("rule") not in ("place", "place2") or not v.get("id"):
        continue
    parts = [p.strip() for p in k.split(",")]
    st = parts[-1] if re.fullmatch(r"[A-Z]{2}", parts[-1] or "") else ""
    city = parts[-2] if st and len(parts) >= 3 else ""
    name = ", ".join(parts[:-2] if city else parts[:-1] if st else parts)
    place = toks(city) | {st}
    a, b = toks(name) - place, toks(v["name"]) - place - toks(city)
    if a & b:
        kept += 1
    else:
        d[k] = {"id": "", "name": "", "score": 0, "chosen": False, "rule": ""}
        dropped += 1
(IN / "ror_final2.json").write_text(json.dumps(d))
print(
    "place matches kept",
    kept,
    "dropped",
    dropped,
    "| entries with id",
    sum(1 for v in d.values() if v.get("id")),
)
