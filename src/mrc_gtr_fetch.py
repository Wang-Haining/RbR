"""Full link set of every MRC board application found in Gateway to Research.

    uv run python -I src/mrc_gtr_fetch.py [n | pool]

Reads work_mrc/in/refs.csv (mrc_outcomes.py), keeps the meetings with a dated round (rounds.csv,
mrc_deadlines.py) and, with the functions of uk_gtr_fetch.py, fetches the project
record of each MR/ reference and, for those Gateway to Research holds (funded awards), every person and
organization linked to it. Raw records go to work_mrc/gtr/{projects,persons,organizations}; a rerun resumes.
One request at a time, at least 1.6 seconds apart; stops on 403 or 429. With n, only the first n references.
With pool, the references are instead every application at a meeting before the last closing date, dated or
not: the candidate pool of mrc_opportunity.py is the awards among them, and an award is a reference Gateway to
Research holds (the color that marks an award in the outcome workbooks is missing from many sheets).
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uk_gtr_fetch as G  # noqa: E402
from paths import ROOT  # noqa: E402

W = ROOT / "work_mrc"
G.RAW = W / "gtr"
_get = G.get


def slow(url: str) -> dict:
    time.sleep(0.6)
    return _get(url)


G.get = slow
for k in ("projects", "persons", "organisations"):
    (G.RAW / k).mkdir(parents=True, exist_ok=True)
POOL = len(sys.argv) > 1 and sys.argv[1] == "pool"
_all = pd.read_csv(W / "in" / "refs.csv", dtype=str)
_rounds = pd.read_csv(W / "in" / "rounds.csv", dtype=str)
if POOL:
    refs = _all.loc[_all["meeting"] < _rounds["closing"].max()[:7], "reference"]
else:
    refs = _all.merge(_rounds, on=["board", "meeting"])["reference"]
refs = refs[refs.str.startswith("MR/")].drop_duplicates().tolist()
refs = refs[: int(sys.argv[1]) if len(sys.argv) > 1 and not POOL else None]
found = 0
for i, ref in enumerate(refs):  # project records first: the fit pipeline needs only these
    found += bool(G.project(ref))
    if i % 100 == 0:
        print(f"{i + 1}/{len(refs)} project records, {found} in Gateway to Research", flush=True)
for i, ref in enumerate(refs):  # then the people named on each award
    for lk in G.project(ref).get("links", {}).get("link", []):
        if lk["rel"] in G.PEOPLE:
            key = lk["href"].rsplit("/", 1)[-1]
            G.cached("persons", key, G.API + "persons/" + key)
    if i % 100 == 0:
        print(f"{i + 1}/{len(refs)} references with people", flush=True)
for first in (True, False):  # lead and employing organizations, then partners and collaborators
    for i, ref in enumerate(refs):
        for lk in G.project(ref).get("links", {}).get("link", []):
            key = lk["href"].rsplit("/", 1)[-1]
            if lk["rel"] in G.PEOPLE and first:
                per = G.cached("persons", key, G.API + "persons/" + key)
                for e in per.get("links", {}).get("link", []) if per else []:
                    if e["rel"] == "EMPLOYED":
                        ok = e["href"].rsplit("/", 1)[-1]
                        G.cached("organisations", ok, G.API + "organisations/" + ok)
            elif lk["rel"] in G.ORGS and (lk["rel"] == "LEAD_ORG") == first:
                G.cached("organisations", key, G.API + "organisations/" + key)
        if i % 100 == 0:
            print(f"{i + 1}/{len(refs)} references with organisations, pass {2 - first}", flush=True)
print(f"done: {len(refs)} references, {found} in Gateway to Research", flush=True)
