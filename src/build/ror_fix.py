"""Second pass for institution strings the ROR affiliation API did not settle: pick the candidate in the same
city or state."""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN  # noqa: E402

CACHE = IN / "ror_cache.json"
API = "https://api.ror.org/v2/organizations"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
STATES = {
    "AL": "Alabama",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DC": "District of Columbia",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "IA": "Iowa",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "MA": "Massachusetts",
    "MD": "Maryland",
    "ME": "Maine",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MO": "Missouri",
    "MS": "Mississippi",
    "MT": "Montana",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "NE": "Nebraska",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NV": "Nevada",
    "NY": "New York",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VA": "Virginia",
    "VT": "Vermont",
    "WA": "Washington",
    "WI": "Wisconsin",
    "WV": "West Virginia",
    "WY": "Wyoming",
    "HI": "Hawaii",
    "AK": "Alaska",
}


def candidates(s: str) -> list[dict]:
    url = API + "?" + urllib.parse.urlencode({"affiliation": s[:300]})
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                items = json.loads(r.read().decode("utf-8")).get("items", [])
            out = []
            for i in items:
                org = i["organization"]
                names = org.get("names", [])
                name = next(
                    (n["value"] for n in names if "ror_display" in n.get("types", [])),
                    names[0]["value"] if names else "",
                )
                loc = (org.get("locations") or [{}])[0].get("geonames_details", {})
                out.append(
                    {
                        "id": org["id"],
                        "name": name,
                        "score": i.get("score", 0),
                        "chosen": bool(i.get("chosen")),
                        "city": (loc.get("name") or "").upper(),
                        "state": loc.get("country_subdivision_name") or "",
                        "types": org.get("types", []),
                    }
                )
            return out
        except Exception:  # network or parse error: wait and retry
            time.sleep(3 * 2**k)
    return []


def pick(key: str) -> tuple[dict | None, list[dict]]:
    parts = [p.strip() for p in key.split(",")]
    st = parts[-1] if parts and re.fullmatch(r"[A-Z]{2}", parts[-1]) else ""
    city = parts[-2].upper() if st and len(parts) >= 3 else ""
    cs = candidates(key)
    time.sleep(0.7)
    good = [c for c in cs if c["score"] >= 0.9 and not c["name"].endswith("System")]
    same_city = [c for c in good if city and c["city"] == city]
    same_state = [c for c in good if st and c["state"] == STATES.get(st, "?")]
    for pool in (same_city, same_state):
        if len(pool) == 1 or (pool and pool[0]["score"] - (pool[1]["score"] if len(pool) > 1 else 0) >= 0.05):
            return pool[0], cs
    return None, cs


def main() -> None:
    cache = json.loads(CACHE.read_text())
    todo = [k for k, v in cache.items() if not v["id"] or not v.get("chosen")]
    left = []
    for k in todo:
        best, cs = pick(k)
        if best:
            cache[k] = {
                "id": best["id"],
                "name": best["name"],
                "score": best["score"],
                "chosen": best["chosen"],
                "rule": "place",
            }
        else:
            cache[k] = {"id": "", "name": "", "score": 0, "chosen": False, "rule": "none"}
            left.append((k, [(c["name"], c["city"], round(c["score"], 2)) for c in cs[:3]]))
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
    print("rechecked", len(todo), "| settled by place", len(todo) - len(left), "| left", len(left))
    for k, cs in left:
        print("LEFT |", k, "|", cs)
    for k in todo:
        if cache[k]["id"]:
            print("PLACE |", k, "->", cache[k]["name"])


if __name__ == "__main__":
    sys.exit(main())
