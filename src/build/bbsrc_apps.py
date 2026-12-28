"""BBSRC funded responsive-mode applications by round and committee, with text and people from Gateway to
Research.

    uv run python -I src/build/bbsrc_apps.py

Reads the awarded-grants workbooks UKRI publishes per round (work_bbsrc/in/raw/*Awarded*.xlsx; sheet
"Committee": Panel, Reference, PI, Institution, Project) and fetches each reference from the Gateway to
Research API. Awards that share a round, committee and title are one application held at several institutions.
Writes work_bbsrc/in/awards.csv (one row per reference), work_bbsrc/in/gtr.json (raw API records, cached) and
work_bbsrc/in/apps.parquet (one row per application: references, institutions, PI and co-investigator names,
title, abstract, technical summary)."""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN_BBSRC  # noqa: E402

R = IN_BBSRC
HDR = {"Accept": "application/vnd.rcuk.gtr.json-v7", "User-Agent": "research-script"}


def get(url: str) -> dict:
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=40) as r:
                return json.load(r)
        except Exception:
            time.sleep(3 * (k + 1))
    return {}


rows = []
for f in sorted((R / "raw").glob("*.xlsx")):
    m = re.search(r"(20\d\d)-?(?:AwardedGrants)?-?RM(\d)", f.name)
    rd = f"{m.group(1)}RM{m.group(2)}"
    ws = openpyxl.load_workbook(f, read_only=True)["Committee"]
    it = ws.iter_rows(values_only=True)
    h = [str(c).strip().lower() for c in next(it)]
    for r in it:
        if r and r[0] is not None:
            d = dict(zip(h, r, strict=False))
            rows.append(
                (
                    rd,
                    str(d["panel"]).strip(),
                    str(d["reference"]).strip(),
                    str(d["pi"]).strip(),
                    str(d["institution"]).strip(),
                    str(d["project"]).strip(),
                )
            )
A = pd.DataFrame(
    rows, columns=["round", "committee", "reference", "pi", "institution", "title"]
).drop_duplicates("reference")
A.to_csv(R / "awards.csv", index=False)
print(A.groupby("round").size().to_string(), len(A))

cache_f = R / "gtr.json"
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}


def fetch(ref: str) -> tuple:
    d = get("https://gtr.ukri.org/gtr/api/projects?q=" + urllib.parse.quote(ref, safe="") + "&f=pro.gr")
    p = next(
        (
            x
            for x in d.get("project", [])
            if any(v.get("value") == ref for v in x.get("identifiers", {}).get("identifier", []))
        ),
        None,
    )
    if not p:
        return ref, {}
    people = []
    for lk in p["links"]["link"]:
        if lk["rel"] in ("PI_PER", "COI_PER"):
            q = get(lk["href"].replace("http://", "https://"))
            people.append(
                {
                    "rel": lk["rel"],
                    "id": q.get("id", ""),
                    "first": q.get("firstName", ""),
                    "other": q.get("otherNames", ""),
                    "last": q.get("surname", ""),
                    "orcid": q.get("orcidId", ""),
                }
            )
    return ref, {
        "id": p["id"],
        "title": p.get("title", ""),
        "abstract": p.get("abstractText", ""),
        "tech": p.get("techAbstractText", ""),
        "start": p.get("start"),
        "dept": p.get("leadOrganisationDepartment", ""),
        "people": people,
    }


todo = [r for r in A["reference"] if r not in cache]
with ThreadPoolExecutor(6) as ex:
    for i, (ref, rec) in enumerate(ex.map(fetch, todo)):
        cache[ref] = rec
        if i % 50 == 0:
            cache_f.write_text(json.dumps(cache))
            print(i, len(cache), flush=True)
cache_f.write_text(json.dumps(cache))

A["found"] = A["reference"].map(lambda r: bool(cache.get(r)))
A["tkey"] = A["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
apps = []
for (rd, com, _tk), g in A.groupby(["round", "committee", "tkey"], sort=False):
    recs = [cache[r] for r in g["reference"] if cache.get(r)]
    people = {(x["last"], x["first"]): x for rec in recs for x in rec["people"]}
    best = max(recs, key=lambda x: len(x["abstract"] or ""), default={})
    apps.append(
        {
            "app": g["reference"].iloc[0],
            "round": rd,
            "committee": com,
            "references": list(g["reference"]),
            "institutions": sorted(set(g["institution"])),
            "sheet_pis": list(g["pi"]),
            "title": g["title"].iloc[0],
            "abstract": best.get("abstract", "") or "",
            "tech": best.get("tech", "") or "",
            "start": best.get("start"),
            "people": json.dumps(list(people.values())),
            "n_people": len(people),
        }
    )
P = pd.DataFrame(apps)
P.to_parquet(R / "apps.parquet", index=False)
print(
    "applications",
    len(P),
    "| with more than one institution",
    int((P["institutions"].str.len() > 1).sum()),
    "| abstract",
    int((P["abstract"].str.len() > 200).sum()),
    "| technical summary",
    int((P["tech"].str.len() > 200).sum()),
    "| references found",
    int(A["found"].sum()),
    "of",
    len(A),
)
