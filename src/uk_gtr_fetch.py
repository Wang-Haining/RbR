"""Full link set of every BBSRC award from the public Gateway to Research API.

    uv run python -I src/uk_gtr_fetch.py

Reads work_bbsrc/in/awards.csv (one row per award reference). For each reference fetches the project record
and, from its links, every person (PI_PER, COI_PER, RESEARCH_COI_PER) and every organization (LEAD_ORG,
PP_ORG, COLLAB_ORG, COFUND_ORG, and the EMPLOYED organization of each person). Raw records are cached under
work_bbsrc/gtr_full/{projects,persons,organizations}/<id>.json; a rerun resumes. One request at a time, at
least one second apart. Stops on 403 or 429, and on a 503 that persists over three tries.
"""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import IN_BBSRC, WORK_BBSRC  # noqa: E402

API = "https://gtr.ukri.org/gtr/api/"
HDR = {"Accept": "application/vnd.rcuk.gtr.json-v7", "User-Agent": "research-script"}
RAW = WORK_BBSRC / "gtr_full"
PEOPLE = ("PI_PER", "COI_PER", "RESEARCH_COI_PER")
ORGS = ("LEAD_ORG", "PP_ORG", "COLLAB_ORG", "COFUND_ORG", "PARTICIPANT_ORG")


def get(url: str) -> dict:
    for attempt in range(3):
        time.sleep(1.0 + 20 * attempt)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                raise SystemExit(f"stopped: HTTP {e.code} for {url}") from e
            if e.code == 404:
                return {}
            if e.code != 503 or attempt == 2:
                raise SystemExit(f"stopped: HTTP {e.code} for {url}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 2:
                raise SystemExit(f"stopped: {e} for {url}") from e
    return {}


def cached(kind: str, key: str, url: str) -> dict:
    p = RAW / kind / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    d = get(url)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)
    return d


def project(ref: str) -> dict:
    p = RAW / "projects" / (ref.replace("/", "_") + ".json")
    if p.exists():
        return json.loads(p.read_text())
    d = get(API + "projects?q=" + urllib.parse.quote(ref, safe="") + "&f=pro.gr")
    hit = next(
        (
            x
            for x in d.get("project", [])
            if any(v.get("value") == ref for v in x.get("identifiers", {}).get("identifier", []))
        ),
        {},
    )
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(hit))
    tmp.replace(p)
    return hit


if __name__ == "__main__":
    for k in ("projects", "persons", "organisations"):
        (RAW / k).mkdir(parents=True, exist_ok=True)
    refs = pd.read_csv(IN_BBSRC / "awards.csv")["reference"].tolist()
    for i, ref in enumerate(refs):
        pr = project(ref)
        for lk in pr.get("links", {}).get("link", []) if pr else []:
            key = lk["href"].rsplit("/", 1)[-1]
            if lk["rel"] in PEOPLE:
                per = cached("persons", key, API + "persons/" + key)
                for e in per.get("links", {}).get("link", []) if per else []:
                    if e["rel"] == "EMPLOYED":
                        ok = e["href"].rsplit("/", 1)[-1]
                        cached("organisations", ok, API + "organisations/" + ok)
            elif lk["rel"] in ORGS:
                cached("organisations", key, API + "organisations/" + key)
        if i % 20 == 0:
            print(f"{i + 1}/{len(refs)} awards", flush=True)
    print("done", flush=True)
