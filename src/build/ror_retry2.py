"""Second pass for institution strings left unmatched: expand abbreviations, drop school words, and accept a
candidate in the same city (or state) with score >= 0.7 that shares a distinctive word with the string.

    uv run python -I src/build/ror_retry2.py SHARD NSHARDS

Reads in/ror_merged.json (the merged ror_cache*.json files), inst_strings.txt and org_strings.txt, takes every
NSHARDS-th string without a ROR id and writes in/ror_retry2_SHARD.json in the format of ror_full.py, with
rule "place2".
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import ror_fix  # noqa: E402

from paths import IN  # noqa: E402

SH, NSH = int(sys.argv[1]), int(sys.argv[2])
d = json.loads((IN / "ror_merged.json").read_text())
ABB = {
    "UNIV": "UNIVERSITY",
    "HLTH": "HEALTH",
    "SCI": "SCIENCE",
    "SCIS": "SCIENCES",
    "CTR": "CENTER",
    "INST": "INSTITUTE",
    "COLL": "COLLEGE",
    "RES": "RESEARCH",
    "HOSP": "HOSPITAL",
    "CAN": "CANCER",
    "TX": "TEXAS",
    "N.J.": "NEW JERSEY",
    "MED": "MEDICAL",
    "FDN": "FOUNDATION",
    "CHLDRN": "CHILDREN",
    "ST": "STATE",
}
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
}


def toks(s):
    return {t for t in re.sub(r"[^A-Z ]", " ", s.upper()).split() if t not in STOP and len(t) > 2}


need = [
    x.strip()
    for f in ("inst_strings.txt", "org_strings.txt")
    for x in (IN / f).read_text().splitlines()
    if x.strip()
]
todo = [s for i, s in enumerate(dict.fromkeys(need)) if i % NSH == SH and not d.get(s, {}).get("id")]
out = {}
for s in todo:
    parts = [p.strip() for p in s.split(",")]
    st = parts[-1] if re.fullmatch(r"[A-Z]{2}", parts[-1] or "") else ""
    city = parts[-2].upper() if st and len(parts) >= 3 else ""
    name = ", ".join(parts[:-2] if city else parts[:-1] if st else parts)
    name = " ".join(ABB.get(w.strip(","), w) for w in re.sub(r"[/&]", " ", name).split())
    variants = [
        name,
        re.sub(r"\b(SCHOOL|COLLEGE) OF MEDICINE\b|\bMEDICAL SCHOOL\b|\bSCHOOL OF MEDICINE\b", "", name).strip(
            " ,"
        ),
    ]
    if city:
        variants = [v + ", " + city for v in variants]
    best = None
    for v in dict.fromkeys(x for x in variants if x):
        cs = ror_fix.candidates(v)
        time.sleep(0.7)
        for c in cs:
            if c["score"] < 0.7 or c["name"].endswith("System"):
                continue
            place_ok = (city and c["city"] == city) or (st and c["state"] == ror_fix.STATES.get(st, "?"))
            if place_ok and (toks(c["name"]) & toks(s) or not toks(s)):
                best = c
                break
        if best:
            break
    out[s] = (
        {"id": best["id"], "name": best["name"], "score": best["score"], "chosen": False, "rule": "place2"}
        if best
        else {"id": "", "name": "", "score": 0, "chosen": False, "rule": ""}
    )
(IN / f"ror_retry2_{SH}.json").write_text(json.dumps(out, ensure_ascii=False))
print("tried", len(todo), "matched", sum(1 for v in out.values() if v["id"]))
