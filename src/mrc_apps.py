"""MRC research boards: inputs of the fit pipeline, in the layout bbsrc_fit.py reads.

    uv run python -I src/mrc_apps.py

Reads work_mrc/in/{refs.csv, rounds.csv, members.csv} and the Gateway to Research records of
mrc_gtr_fetch.py. An application is a reference of a board meeting with a dated round that Gateway to
Research holds (a funded award); a reference that appears at two meetings is kept at the later one. Writes
work_mrc/fit/in/apps.parquet (round = meeting month + board, committee = board, lead organization first in
institutions, people = principal investigator and co-investigators), rosters.csv (every person on any
capture of the board's page, one row per year listed, with the affiliation line as the organization text
used to find the person's papers) and rounds.csv (round, closing date).
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

W = ROOT / "work_mrc"
RAW = W / "gtr"
OUT = W / "fit" / "in"
OUT.mkdir(parents=True, exist_ok=True)


def load(kind: str, key: str) -> dict:
    p = RAW / kind / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else {}


Q = pd.read_csv(W / "in" / "rounds.csv", dtype=str)
R = pd.read_csv(W / "in" / "refs.csv", dtype=str).merge(Q, on=["board", "meeting"])
R = R[R["reference"].str.startswith("MR/")].sort_values("meeting").drop_duplicates("reference", keep="last")
rows, missing = [], 0
for _, r in R.iterrows():
    pr = load("projects", r["reference"].replace("/", "_"))
    if not pr:
        continue
    people, insts, lead = [], [], ""
    for lk in pr["links"]["link"]:
        key = lk["href"].rsplit("/", 1)[-1]
        if lk["rel"] == "LEAD_ORG":
            lead = load("organisations", key).get("name", "")
            missing += not lead
        elif lk["rel"] in ("PI_PER", "COI_PER"):
            per = load("persons", key)
            missing += not per
            if per:
                people.append(
                    {
                        "rel": lk["rel"],
                        "id": key,
                        "first": per.get("firstName") or "",
                        "other": per.get("otherNames") or "",
                        "last": per.get("surname") or "",
                        "orcid": per.get("orcidId"),
                    }
                )
                for e in per.get("links", {}).get("link", []):
                    if e["rel"] == "EMPLOYED":
                        insts.append(load("organisations", e["href"].rsplit("/", 1)[-1]).get("name", ""))
    insts = [lead, *sorted({x for x in insts if x and x != lead})]
    rows.append(
        {
            "app": r["reference"],
            "round": r["meeting"] + r["board"],
            "committee": r["board"],
            "references": [r["reference"]],
            "institutions": insts,
            "sheet_pis": [],
            "title": pr.get("title") or "",
            "abstract": pr.get("abstractText") or "",
            "tech": pr.get("techAbstractText") or "",
            "start": None,
            "people": json.dumps(people),
            "n_people": len(people),
            "category": pr.get("grantCategory") or "",
        }
    )
A = pd.DataFrame(rows)
A.to_parquet(OUT / "apps.parquet", index=False)
M = pd.read_csv(W / "in" / "members.csv", dtype=str).fillna("")
M["round"] = M["captured"].str[:4] + "-00" + M["board"]
M["organisation"] = M["affiliation"]
ros = M.rename(columns={"board": "committee"})[["round", "committee", "last", "first", "organisation"]]
ros.drop_duplicates().to_csv(OUT / "rosters.csv", index=False)
Q.assign(round=Q["meeting"] + Q["board"])[["round", "closing"]].to_csv(OUT / "rounds.csv", index=False)
print(
    f"references in dated rounds {len(R)}; in Gateway to Research {len(A)}; records still missing {missing}; "
    f"abstract of 200 characters or more {int((A['abstract'].str.len() >= 200).sum())}"
)
print(A.groupby("committee").size().to_dict(), A["category"].value_counts().to_dict())
print(R.assign(g=R["reference"].isin(A["app"])).groupby("funded", dropna=False)["g"].agg(["sum", "size"]))
print(
    "roster rows",
    len(ros.drop_duplicates()),
    "people",
    M[["board", "last", "first"]].drop_duplicates().shape[0],
)
