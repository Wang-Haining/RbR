"""Institutes of SNSF Research Council members and of the people on project-funding grants.

    uv run python -I src/snsf_units.py

Reads work_snsf/out/rosters.csv (members of divisions I-III named in each annual report 2013-2024, with the
printed term dates, and the election news) and the SNSF open data tables grants.csv and persons.csv. Nothing
outside these SNSF publications is used.

A person's institute at a given date is the Institute of the grant that person held as responsible applicant
closest to that date (at most MAX_GAP years away); failing that, the Institute on the person's record in
persons.csv, which is the most recent workplace. Institute strings are free text in German, French, Italian
and English, so each is reduced to a conservative key: the research institution plus the sorted set of its
words after folding accents, dropping function words and mapping a short list of unit and subject words to
one spelling. Two strings share a unit only when the keys are equal. A looser relation, nested units, holds
when the subject words of one string are all among those of the other at the same research institution.

Writes work_snsf/out/members.csv (one row per member and division: person, term, unit), person_units.parquet
(the institute of every person on a grant at the grant's deadline), unit_merges_sample.csv (40 keys that
join several spellings, drawn with seed 42) and prints coverage.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "work_snsf"
DATA = ROOT / "raw" / "datasets"
OUT = ROOT / "out"
MAX_GAP = 5.0
DIV = {
    "Research Council - Division I (Humanities and Social Sciences)": "I",
    "Research Council - Division II (Mathematics, Natural and Engineering Sciences)": "II",
    "Research Council - Division III (Biology and Medicine)": "III",
}
DISC = {
    "Social Sciences and Humanities": "I",
    "Mathematics, Informatics, Natural Sciences and Technology": "II",
    "Life Sciences": "III",
}
STOP = set(
    [
        "der",
        "die",
        "das",
        "des",
        "dem",
        "den",
        "fur",
        "und",
        "von",
        "zur",
        "zum",
        "am",
        "im",
        "an",
        "in",
        "auf",
        "fuer",
        "of",
        "for",
        "the",
        "and",
        "at",
        "on",
        "de",
        "du",
        "la",
        "le",
        "les",
        "et",
        "des",
        "en",
        "a",
        "au",
        "aux",
        "d",
        "l",
        "di",
        "del",
        "della",
        "delle",
        "dei",
        "e",
        "per",
        "degli",
        "und/oder",
        "sur",
        "pour",
    ]
)
TYPE = {
    "institut": "inst",
    "institute": "inst",
    "instituts": "inst",
    "istituto": "inst",
    "inst": "inst",
    "departement": "dept",
    "department": "dept",
    "dept": "dept",
    "dep": "dept",
    "dipartimento": "dept",
    "departements": "dept",
    "dpt": "dept",
    "fakultat": "fac",
    "faculte": "fac",
    "faculty": "fac",
    "facolta": "fac",
    "klinik": "clin",
    "clinic": "clin",
    "clinique": "clin",
    "kliniken": "clin",
    "clinica": "clin",
    "laboratoire": "lab",
    "laboratory": "lab",
    "labor": "lab",
    "lab": "lab",
    "laboratorium": "lab",
    "laboratorio": "lab",
    "lehrstuhl": "chair",
    "chaire": "chair",
    "chair": "chair",
    "professur": "chair",
    "professorship": "chair",
    "zentrum": "ctr",
    "centre": "ctr",
    "center": "ctr",
    "centro": "ctr",
    "seminar": "sem",
    "seminaire": "sem",
    "abteilung": "div",
    "division": "div",
    "section": "div",
    "sektion": "div",
    "gruppe": "grp",
    "group": "grp",
    "groupe": "grp",
    "unit": "grp",
    "unite": "grp",
    "einheit": "grp",
    "school": "school",
    "ecole": "school",
    "hochschule": "school",
    "schule": "school",
}
SUBJ = {
    "physik": "phys",
    "physique": "phys",
    "physics": "phys",
    "fisica": "phys",
    "chemie": "chem",
    "chimie": "chem",
    "chemistry": "chem",
    "chimica": "chem",
    "biologie": "bio",
    "biology": "bio",
    "biologia": "bio",
    "biochemie": "biochem",
    "biochimie": "biochem",
    "biochemistry": "biochem",
    "mathematik": "math",
    "mathematiques": "math",
    "mathematics": "math",
    "matematica": "math",
    "informatik": "informatics",
    "informatique": "informatics",
    "informatica": "informatics",
    "psychologie": "psych",
    "psychology": "psych",
    "psicologia": "psych",
    "soziologie": "sociol",
    "sociologie": "sociol",
    "sociology": "sociol",
    "geschichte": "hist",
    "histoire": "hist",
    "history": "hist",
    "storia": "hist",
    "historisches": "hist",
    "historique": "hist",
    "philosophie": "philos",
    "philosophy": "philos",
    "filosofia": "philos",
    "philosophisches": "philos",
    "medizin": "med",
    "medecine": "med",
    "medicine": "med",
    "medicina": "med",
    "geographie": "geog",
    "geography": "geog",
    "geographisches": "geog",
    "geografia": "geog",
    "okonomie": "econ",
    "economie": "econ",
    "economics": "econ",
    "economia": "econ",
    "volkswirtschaftslehre": "econ",
    "recht": "law",
    "droit": "law",
    "law": "law",
    "rechtswissenschaft": "law",
    "juristische": "law",
    "rechtswissenschaftliche": "law",
    "rechtswissenschaftliches": "law",
    "diritto": "law",
    "pharmazie": "pharm",
    "pharmacie": "pharm",
    "pharmacy": "pharm",
    "neurologie": "neurol",
    "neurology": "neurol",
    "kardiologie": "cardiol",
    "cardiologie": "cardiol",
    "cardiology": "cardiol",
    "onkologie": "oncol",
    "oncologie": "oncol",
    "oncology": "oncol",
    "pathologie": "pathol",
    "pathology": "pathol",
    "immunologie": "immunol",
    "immunology": "immunol",
    "mikrobiologie": "microbiol",
    "microbiologie": "microbiol",
    "microbiology": "microbiol",
    "politikwissenschaft": "polsci",
    "politique": "polsci",
    "politiques": "polsci",
    "political": "polsci",
    "erziehungswissenschaft": "educ",
    "education": "educ",
    "erziehungswissenschaften": "educ",
    "wissenschaften": "sci",
    "sciences": "sci",
    "science": "sci",
    "wissenschaft": "sci",
    "scienze": "sci",
    "sprachwissenschaft": "ling",
    "linguistique": "ling",
    "linguistics": "ling",
    "linguistik": "ling",
    "molekulare": "molec",
    "moleculaire": "molec",
    "molecular": "molec",
    "molekularbiologie": "molecbio",
    "geowissenschaften": "geosci",
    "erdwissenschaften": "geosci",
    "terre": "geosci",
    "earth": "geosci",
    "umwelt": "environ",
    "environnement": "environ",
    "environmental": "environ",
    "environment": "environ",
}
PLACE = set(
    [
        "universitat",
        "universite",
        "university",
        "universita",
        "universitaire",
        "universitaires",
        "universitatsspital",
        "universitatsklinik",
        "hopital",
        "hopitaux",
        "spital",
        "hospital",
        "inselspital",
        "zurich",
        "zuerich",
        "bern",
        "berne",
        "basel",
        "bale",
        "geneve",
        "genf",
        "geneva",
        "lausanne",
        "fribourg",
        "freiburg",
        "neuchatel",
        "luzern",
        "lucerne",
        "st",
        "gallen",
        "lugano",
        "svizzera",
        "italiana",
        "eth",
        "ethz",
        "epfl",
        "epf",
        "usi",
        "unil",
        "unige",
        "unibe",
        "unibas",
        "uzh",
        "ecole",
        "polytechnique",
        "federale",
        "eidgenossische",
        "technische",
        "swiss",
        "federal",
        "technology",
        "vaud",
        "chuv",
        "hug",
        "usz",
    ]
)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def tokens(s: str) -> list[str]:
    out = []
    for t in fold(s).split():
        if t in STOP or len(t) < 2:
            continue
        out.append(SUBJ.get(t, TYPE.get(t, t)))
    return out


def unit_key(inst_name, institute) -> str:
    """Research institution plus the sorted word set of the institute string; empty when no institute."""
    if not isinstance(institute, str) or not institute.strip():
        return ""
    return (
        fold(inst_name if isinstance(inst_name, str) else "") + "|" + " ".join(sorted(set(tokens(institute))))
    )


def subject_words(key: str) -> frozenset:
    """Words of a unit key that name a subject: not a kind of unit, not a place or institution name."""
    words = key.split("|", 1)[1].split() if "|" in key else []
    kinds = set(TYPE.values())
    return frozenset(w for w in words if w not in kinds and w not in PLACE)


def nested(a: str, b: str) -> bool:
    """Same research institution and the subject words of one unit are all among those of the other."""
    if not a or not b or a.split("|", 1)[0] != b.split("|", 1)[0]:
        return False
    sa, sb = subject_words(a), subject_words(b)
    return bool(sa) and bool(sb) and (sa <= sb or sb <= sa)


def name_tokens(s: str) -> list[str]:
    return [t for t in fold(str(s).replace("-", " ")).split() if len(t) > 1]


def year_frac(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s.astype(str).str[:10], errors="coerce")
    return d.dt.year + (d.dt.dayofyear - 1) / 365.25


def read_tables():
    g = pd.read_csv(DATA / "grants.csv", sep=";", low_memory=False)
    p = pd.read_csv(DATA / "persons.csv", sep=";", low_memory=False)
    g["t"] = year_frac(g["CallEndDate"]).fillna(year_frac(g["EffectiveGrantStartDate"]))
    return g, p


def explode(p: pd.DataFrame, col: str) -> pd.DataFrame:
    s = p.loc[p[col].notna(), ["PersonNumber", col]].copy()
    s["GrantNumber"] = s[col].astype(str).str.split(";")
    s = s.explode("GrantNumber")
    s["GrantNumber"] = pd.to_numeric(s["GrantNumber"], errors="coerce")
    return s.dropna(subset=["GrantNumber"]).astype({"GrantNumber": "int64"})[["PersonNumber", "GrantNumber"]]


def own_grants(g: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Dated institutes: every grant a person held as responsible applicant that states an institute."""
    own = explode(p, "ResponsibleApplicantGrantNumber").merge(
        g[["GrantNumber", "t", "Institute", "ResearchInstitution"]], on="GrantNumber"
    )
    return own.dropna(subset=["t", "Institute"])


def unit_at(person: np.ndarray, when: np.ndarray, own: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Institute and research institution of each person at each date, with where it was read from."""
    q = pd.DataFrame({"PersonNumber": person, "when": when, "row": np.arange(len(person))})
    m = q.merge(own, on="PersonNumber", how="left")
    m["gap"] = (m["t"] - m["when"]).abs()
    m = m[m["gap"] <= MAX_GAP].sort_values(["row", "gap"]).drop_duplicates("row")
    q = q.merge(m[["row", "Institute", "ResearchInstitution", "gap"]], on="row", how="left")
    rec = p.drop_duplicates("PersonNumber").set_index("PersonNumber")
    q["source"] = np.where(q["Institute"].notna(), "own grant near the date", "")
    late = q["Institute"].isna()
    q.loc[late, "Institute"] = q.loc[late, "PersonNumber"].map(rec["Institute"])
    q.loc[late, "ResearchInstitution"] = q.loc[late, "PersonNumber"].map(rec["ResearchInstitution"])
    q.loc[late & q["Institute"].notna(), "source"] = "person record (most recent workplace)"
    no_ri = q["ResearchInstitution"].isna()
    q.loc[no_ri, "ResearchInstitution"] = q.loc[no_ri, "PersonNumber"].map(rec["ResearchInstitution"])
    q.loc[q["source"] == "", "source"] = "none"
    q["unit"] = [unit_key(a, b) for a, b in zip(q["ResearchInstitution"], q["Institute"], strict=True)]
    q["univ"] = q["ResearchInstitution"].fillna("")
    return q.sort_values("row").reset_index(drop=True)


FROM = r"from|dès|des|ab|as of|seit|depuis"
UNTIL = r"until|jusqu’au|jusqu'au|bis"
PRES = re.compile(r"[Pp]r[eéä]sident|ad hoc")


def parse_date(note: str, words: str):
    m = re.search(rf"(?:{words})\s*(?:le\s*|on\s*)?(\d{{1,2}})\.(\d{{1,2}})\.(\d{{4}})", note)
    if not m:
        return np.nan
    d, mo, y = (int(x) for x in m.groups())
    return y + (pd.Timestamp(y, mo, d).dayofyear - 1) / 365.25


MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]


def election_start(note: str):
    m = re.search(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", note.lower())
    if not m:
        return np.nan
    y = int(m.group(3))
    return y + (pd.Timestamp(y, MONTHS.index(m.group(2)) + 1, int(m.group(1))).dayofyear - 1) / 365.25


def first_last(rows: pd.DataFrame) -> pd.Series:
    """Report years a member appears in, and the membership dates printed in the first and last of them."""
    rows = rows.sort_values("Y")
    head, tail = rows.iloc[0], rows.iloc[-1]
    where = rows["institution_at_election"].dropna()
    news = rows["election_news_date"].dropna()
    return pd.Series(
        {
            "name": head["name"],
            "first": head["Y"],
            "last": tail["Y"],
            "years": len(rows),
            "start": np.nan if PRES.search(head["note"]) else parse_date(head["note"], FROM),
            "end": np.nan if PRES.search(tail["note"]) else parse_date(tail["note"], UNTIL),
            "institution_at_election": where.iloc[0] if len(where) else np.nan,
            "news": year_frac(news.iloc[:1]).iloc[0] if len(news) else np.nan,
        }
    )


def member_terms(r: pd.DataFrame, p: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """One row per member and division: SNSF person, report years, printed start and end of the term."""
    c = r[r["body"].isin(DIV) & ~r["role"].str.contains("elected")].copy()
    c["div"] = c["body"].map(DIV)
    c["Y"] = c["list_date_or_year"].str[:4].astype(int)
    c["note"] = c["note"].fillna("")
    c["key"] = [" ".join(name_tokens(n)) for n in c["name"]]
    names = c.sort_values("institution_at_election").drop_duplicates("key")[
        ["key", "institution_at_election"]
    ]
    names["PersonNumber"] = match_persons(names, p, own).to_numpy()
    c["PersonNumber"] = c["key"].map(names.set_index("key")["PersonNumber"])
    c["who"] = c["PersonNumber"].map(lambda x: f"{x:.0f}").where(c["PersonNumber"].notna(), c["key"])
    t = c.groupby(["who", "div"]).apply(first_last, include_groups=False).reset_index()
    t["PersonNumber"] = pd.to_numeric(t["who"], errors="coerce")
    c.drop_duplicates("key")[["key", "who"]].to_csv(OUT / "member_names.csv", index=False)
    e = r[r["role"].str.contains("elected")].copy()
    e["key"] = [" ".join(name_tokens(n)) for n in e["name"]]
    e["who"] = e["key"].map(c.drop_duplicates("key").set_index("key")["who"])
    e["estart"] = [election_start(str(n)) for n in e["note"]]
    e["enews"] = year_frac(e["list_date_or_year"])
    e = e.dropna(subset=["who"]).sort_values("enews").drop_duplicates("who").set_index("who")
    t["estart"], t["election_note"] = t["who"].map(e["estart"]), t["who"].map(e["note"])
    t["news"] = t["news"].fillna(t["who"].map(e["enews"]))
    return t


def match_persons(t: pd.DataFrame, p: pd.DataFrame, own: pd.DataFrame) -> pd.Series:
    """SNSF person number of each member: same first and last name word, the other name words nested."""
    rec = p.drop_duplicates("PersonNumber").copy()
    rec["toks"] = [name_tokens(f"{a} {b}") for a, b in zip(rec["FirstName"], rec["LastName"], strict=True)]
    rec = rec[rec["toks"].str.len() >= 2]
    rec["fl"] = [(x[0], x[-1]) for x in rec["toks"]]
    by = rec.groupby("fl")["PersonNumber"].agg(list)
    toks = rec.set_index("PersonNumber")["toks"]
    home = rec.set_index("PersonNumber")["ResearchInstitution"]
    n_own = own.groupby("PersonNumber").size()
    out = []
    for key, where in zip(t["key"], t["institution_at_election"], strict=True):
        rt = key.split()
        glued = [rt[0] + rt[1]] + rt[2:] if len(rt) > 2 else rt
        cands = []
        for cand in (rt, glued, rt[:-2] + [rt[-2] + rt[-1]] if len(rt) > 2 else rt):
            for pn in by.get((cand[0], cand[-1]), []):
                a, b = set(cand), set(toks[pn])
                if a <= b or b <= a:
                    cands.append(pn)
        cands = list(dict.fromkeys(cands))
        if len(cands) > 1 and isinstance(where, str):
            w = set(fold(where).split()) - PLACE.intersection({"university", "universitat", "universite"})
            keep = [pn for pn in cands if isinstance(home.get(pn), str) and w & set(fold(home[pn]).split())]
            cands = keep or cands
        if len(cands) > 1:
            cands = sorted(cands, key=lambda pn: -n_own.get(pn, 0))[:1]
        out.append(cands[0] if cands else np.nan)
    return pd.Series(out, index=t.index)


def main() -> None:
    g, p = read_tables()
    own = own_grants(g, p)
    r = pd.read_csv(OUT / "rosters.csv")
    t = member_terms(r, p, own)
    mid = (t["start"].fillna(t["first"] + 0.5) + t["end"].fillna(t["last"] + 0.5)) / 2
    u = unit_at(t["PersonNumber"].to_numpy(), mid.to_numpy(), own, p)
    for col in ("Institute", "ResearchInstitution", "source", "unit", "univ", "gap"):
        t[col] = u[col].to_numpy()
    rec = p.drop_duplicates("PersonNumber").set_index("PersonNumber")
    t["record_institute"] = t["PersonNumber"].map(rec["Institute"])
    t["record_unit"] = [
        unit_key(a, b)
        for a, b in zip(t["PersonNumber"].map(rec["ResearchInstitution"]), t["record_institute"], strict=True)
    ]
    t.to_csv(OUT / "members.csv", index=False)

    print(
        f"members of divisions I-III named in the reports: {len(t)} member-division rows, "
        f"{t['who'].nunique()} people; matched to an SNSF person record {t['PersonNumber'].notna().sum()}"
    )
    print("not matched:", ", ".join(t.loc[t["PersonNumber"].isna(), "name"]))
    print("institute read from:", t["source"].value_counts().to_dict())
    c = r[r["body"].isin(DIV) & ~r["role"].str.contains("elected")].copy()
    c["div"], c["Y"] = c["body"].map(DIV), c["list_date_or_year"].str[:4].astype(int)
    c["key"] = [" ".join(name_tokens(n)) for n in c["name"]]
    seen = pd.read_csv(OUT / "member_names.csv")
    c = c.merge(seen, on="key").merge(
        t[["who", "div", "unit", "univ", "source"]], on=["who", "div"], how="left"
    )
    c["has_institute"], c["dated"] = c["unit"].fillna("") != "", c["source"] == "own grant near the date"
    cov = c.groupby(["Y", "div"]).agg(
        n=("key", "size"), inst=("has_institute", "sum"), dated=("dated", "sum")
    )
    print("member-years with an institute (and with a dated one), by report year and division:")
    print(cov.unstack("div").to_string())
    print(
        f"all member-years {len(c)}: with an institute {c['has_institute'].sum()} "
        f"({c['has_institute'].mean():.3f}); dated {c['dated'].sum()} ({c['dated'].mean():.3f})"
    )

    both = t[(t["source"] == "own grant near the date") & (t["record_unit"] != "")]
    same = (both["unit"] == both["record_unit"]).sum()
    near = sum(nested(a, b) for a, b in zip(both["unit"], both["record_unit"], strict=True))
    print(
        f"dated institute against the person record, {len(both)} members with both: same unit {same}, "
        f"same or nested unit {near}, same research institution "
        f"{(both['univ'] == both['PersonNumber'].map(rec['ResearchInstitution']).fillna('')).sum()}"
    )
    el = t[t["institution_at_election"].notna() & (t["univ"] != "")]
    agree = 0
    for where, univ in zip(el["institution_at_election"], el["univ"], strict=True):
        a = set(fold(where).split()) - {"university", "of", "and", "the", "applied", "sciences", "arts"}
        agree += bool(a & set(fold(univ).split()))
    print(
        f"election news against the open data, {len(el)} members with both: same research institution {agree}"
    )
    named = t[
        t["election_note"].fillna("").str.contains(r"Institut|Department|Faculty|Seminar|Laborator|Chair")
    ]
    print(
        f"election news that print an institute, department or faculty: {len(named)} of "
        f"{t['election_note'].notna().sum()} elected members"
    )

    roles = pd.concat(
        [
            explode(p, "CoApplicantGrantNumber").assign(role="co-applicant"),
            explode(p, "ProjectPartnerGrantNumber").assign(role="project partner"),
        ]
    )
    pf = g[(g["FundingInstrumentPublished"] == "Project funding") & g["MainDiscipline_Level1"].isin(DISC)]
    roles = roles.merge(pf[["GrantNumber", "t"]], on="GrantNumber")
    pu = unit_at(roles["PersonNumber"].to_numpy(), roles["t"].to_numpy(), own, p)
    roles = roles.reset_index(drop=True)
    for col in ("Institute", "source", "unit", "univ"):
        roles[col] = pu[col]
    roles.to_parquet(OUT / "person_units.parquet", index=False)
    win = roles[(roles["t"] >= 2015) & (roles["t"] < 2024.85)]
    print("people on project-funding grants, deadlines 2015-01 to 2024-10, institute read from:")
    print(win.groupby("role")["source"].value_counts(normalize=True).round(3).unstack().to_string())

    raw = (
        pd.concat([g[["ResearchInstitution", "Institute"]], p[["ResearchInstitution", "Institute"]]])
        .dropna(subset=["Institute"])
        .drop_duplicates()
    )
    raw["unit"] = [unit_key(a, b) for a, b in zip(raw["ResearchInstitution"], raw["Institute"], strict=True)]
    raw["plain"] = raw["ResearchInstitution"].fillna("") + "|" + raw["Institute"].str.strip()
    n_raw, n_unit = raw["plain"].nunique(), raw["unit"].nunique()
    sizes = raw.groupby("unit")["plain"].nunique()
    print(
        f"institute spellings {n_raw}; units after the key {n_unit}; keys joining several spellings "
        f"{(sizes > 1).sum()}, covering {sizes[sizes > 1].sum()} spellings"
    )
    used = set(t["unit"]) | set(win["unit"])
    multi = sorted(k for k in sizes[sizes > 1].index if k in used and k)
    pick = np.random.default_rng(42).choice(multi, size=min(40, len(multi)), replace=False)
    sample = raw[raw["unit"].isin(pick)].sort_values(["unit", "Institute"])
    sample = sample[["unit", "ResearchInstitution", "Institute"]]
    sample.to_csv(OUT / "unit_merges_sample.csv", index=False)
    print(f"keys in use that join several spellings {len(multi)}; 40 written to unit_merges_sample.csv")


if __name__ == "__main__":
    main()
