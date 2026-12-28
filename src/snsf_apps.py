"""Inputs of the fit pipeline for SNSF project funding, in the format of mrc_apps.py.

    uv run python -I src/snsf_apps.py

Reads the SNSF open data (work_snsf/raw/datasets/{grants,persons}.csv), the scientific abstracts
(work_snsf/raw/abstracts/grants_with_abstracts.csv, https://data.snf.ch/datasets) and work_snsf/out/
members.csv (snsf_units.py). Writes work_snsf/fit/in:

apps.parquet     one row per funded project-funding grant with a call deadline from 2015-01 to 2024-10 in
                 divisions I to III (the sample of snsf_use.py): app (grant number), round (call month and
                 division), committee (division), title (SNSF's English title when it gives one), abstract
                 (the scientific abstract), lang (a stop-word guess of the abstract's language), people
                 (responsible applicant and co-applicants, with the ORCID on SNSF's record), institutions
                 (text that links an applicant without an ORCID to an OpenAlex author).
rosters.csv      one row per member, division and year of the term (annual reports 2013 to 2024): last and
                 first name and ORCID from persons.csv, organization = the member's institute and research
                 institution. Members SNSF's records do not hold keep the name printed in the report.
rounds.csv       round, closing (the call deadline).
roster_key.csv   who, div and the pipeline's person key, to join the scores back to members.csv.

SNSF writes some institutions differently from OpenAlex; OPENALEX adds the OpenAlex name to the text.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from snsf_units import DISC, OUT, ROOT, explode, read_tables  # noqa: E402

NS: dict = {"__file__": str(HERE / "build" / "bbsrc_fit.py")}
exec(  # noqa: S102  norm of the fit pipeline, so that person keys agree with its output
    (HERE / "build" / "bbsrc_fit.py").read_text().split("def people()")[0].replace("sys.argv[1]", "''"), NS
)
norm = NS["norm"]
IN = ROOT / "fit" / "in"
OPENALEX = {
    "Berne": "Bern",
    "EPF Lausanne": "Ecole Polytechnique Federale de Lausanne",
    "Institute Friedrich Miescher": "Friedrich Miescher Institute for Biomedical Research",
}
WORDS = {
    "en": "the of and in to is are this that we with for on by from will be which as an our these can at",
    "de": "der die das und von zu den mit für ist im eine des auf wird werden sich dem nicht auch",
    "fr": "le la les des et de du en un une est dans pour que qui sur par au nous ce cette sont",
    "it": "il la di che e del della in per un una sono con le dei gli questo nel alla",
}
WORDS = {k: set(v.split()) for k, v in WORDS.items()}


def lang(x: str) -> str:
    w = re.findall(r"[a-zàâäéèêëïîôöùûüçß]+", x.lower())[:400]
    n = {k: sum(t in v for t in w) for k, v in WORDS.items()}
    return max(n, key=n.get) if w else ""


def org(*parts) -> str:
    s = " | ".join(x for x in parts if isinstance(x, str) and x.strip())
    return s + "".join(" | " + v for k, v in OPENALEX.items() if k in s)


def text(x) -> str:
    return x if isinstance(x, str) else ""


g, p = read_tables()
g = g[
    (g["FundingInstrumentPublished"] == "Project funding")
    & g["MainDiscipline_Level1"].isin(DISC)
    & g["CallEndDate"].notna()
    & (g["t"] >= 2015)
    & (g["t"] < 2024.85)
].copy()
g["div"] = g["MainDiscipline_Level1"].map(DISC)
ab = pd.read_csv(ROOT / "raw" / "abstracts" / "grants_with_abstracts.csv", sep=";", low_memory=False)
ab = ab.set_index("GrantNumber")["Abstract"]
assert g["GrantNumber"].isin(ab.index).all()
per = p.drop_duplicates("PersonNumber").set_index("PersonNumber")
roles = pd.concat(
    [
        explode(p, "ResponsibleApplicantGrantNumber").assign(rel="responsible"),
        explode(p, "CoApplicantGrantNumber").assign(rel="co-applicant"),
    ]
)
roles = roles[roles["GrantNumber"].isin(g["GrantNumber"])].drop_duplicates(["GrantNumber", "PersonNumber"])
by_grant = roles.groupby("GrantNumber")
rows = []
for r in g.itertuples():
    ppl = by_grant.get_group(r.GrantNumber) if r.GrantNumber in by_grant.groups else roles.iloc[:0]
    people = [
        {
            "rel": rel,
            "id": f"S{int(pn)}",
            "first": text(per.at[pn, "FirstName"]),
            "last": text(per.at[pn, "LastName"]),
            "orcid": text(per.at[pn, "ORCID"]) or None,
        }
        for pn, rel in zip(ppl["PersonNumber"], ppl["rel"], strict=True)
    ]
    insts = [org(r.ResearchInstitution, r.Institute)]
    insts += sorted(
        {org(per.at[pn, "ResearchInstitution"], per.at[pn, "Institute"]) for pn in ppl["PersonNumber"]}
        - set(insts)
    )
    abstract = text(ab.at[r.GrantNumber])
    rows.append(
        {
            "app": str(r.GrantNumber),
            "round": r.CallEndDate[:7] + r.div,
            "committee": r.div,
            "references": [str(r.GrantNumber)],
            "institutions": [x for x in insts if x],
            "sheet_pis": [],
            "title": text(r.TitleEnglish) or text(r.Title),
            "abstract": abstract,
            "lang": lang(abstract),
            "people": json.dumps(people),
            "n_people": len(people),
            "closing": r.CallEndDate[:10],
        }
    )
A = pd.DataFrame(rows)
IN.mkdir(parents=True, exist_ok=True)
A.drop(columns="closing").to_parquet(IN / "apps.parquet", index=False)
Q = A[["round", "closing"]].drop_duplicates()
assert Q["round"].is_unique
Q.to_csv(IN / "rounds.csv", index=False)

mem = pd.read_csv(OUT / "members.csv")
ros, key = [], []
for m in mem.itertuples():
    known = m.PersonNumber == m.PersonNumber and m.PersonNumber in per.index
    if known:
        first, last, orcid = (text(per.at[m.PersonNumber, c]) for c in ("FirstName", "LastName", "ORCID"))
    else:
        first, _, last = m.name.partition(" ")
        orcid = ""
    where = org(text(m.Institute), text(m.ResearchInstitution), text(m.institution_at_election))
    key.append((m.who, m.div, "R|" + norm(last) + "|" + norm(first), orcid))
    for year in range(int(m.first), int(m.last) + 1):
        ros.append((f"{year}-00{m.div}", m.div, last, first, where, orcid))
R = pd.DataFrame(ros, columns=["round", "committee", "last", "first", "organisation", "orcid"])
R.to_csv(IN / "rosters.csv", index=False)
K = pd.DataFrame(key, columns=["who", "div", "person", "orcid"])
assert not K.duplicated(["div", "person"]).any()
K.to_csv(IN / "roster_key.csv", index=False)
n_people = sum(len(json.loads(x)) for x in A["people"])
n_orcid = sum(bool(q["orcid"]) for x in A["people"] for q in json.loads(x))
print(
    f"applications {len(A)} in {A['round'].nunique()} division-rounds | abstract of 200 characters or more "
    f"{int((A['abstract'].str.len() >= 200).sum())} | applicants named {n_people}, with an ORCID {n_orcid}"
)
print("abstract language by division:", pd.crosstab(A["committee"], A["lang"]).to_dict("index"))
print(
    f"members {len(K)} (people {K['person'].nunique()}) | with an ORCID {int((K['orcid'] != '').sum())} | "
    f"roster rows {len(R)} | members without an SNSF person record {int(mem['PersonNumber'].isna().sum())}"
)
