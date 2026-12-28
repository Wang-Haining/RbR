"""The test for use at BBSRC and MRC: the comparison of the NIH test (build/strategic_full.py, section B) on
the attendance lists and membership pages of the two councils.

    UKU_PAST=1 UKU_OUT=work/uk_unified/past uv run python -I src/uk_unified/uk_use_unified.py

Reads work/uk_unified/in (bbsrc_pairs.py and mrc_pairs.py), work_bbsrc/in/{rosters.csv, core.csv, apps.parquet},
work_mrc/in/{members.csv, rounds.csv} and the Gateway to Research records (work_bbsrc/gtr_full, work_mrc/gtr).
Writes units.parquet, estimates.csv and summary.txt to UKU_OUT (default work/uk_unified/final). README.md in this
folder sets out the rules.
"""

import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COI = HERE.parents[1]
# UKU_PAST=1: off-roster (and page comparison) members from the meeting's past only. Each member's attendance,
# page runs and lists are cut at the meeting before the rules apply, so a past member who returns later stays
# in, and the organization is read from appearances before the meeting. No future arm. Off by default.
PAST = os.environ.get("UKU_PAST", "") == "1"
OUTDIR = Path(os.environ.get("UKU_OUT", COI / "work" / "uk_unified" / "final"))
IN1 = COI / "work" / "uk_unified" / "in"
BB = COI / "work_bbsrc" / "in"
SEED, DRAWS = 42, 2000
BANDS = ["1-3", "4-10", "11+", "unscored"]
YS = ["coi", "any", "collab"]
DAY = pd.Timedelta(days=1)
YEAR = pd.Timedelta(days=365)
NEG, POS = pd.Timestamp("1900-01-01"), pd.Timestamp("2100-01-01")
log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


# ------------------------------------------------------------------------------------------------ names
def asc(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' -]", " ", asc(s).lower())).strip()


def nk(last: str, first: str) -> str:
    """Name key of the pair tables: surname | first word of the first name, apostrophes dropped."""
    return norm(last).replace("'", "") + "|" + (norm(first).split(" ") or [""])[0].replace("'", "")


# ------------------------------------------------------------------------------------------------ organizations
STOP = set(
    "UNIVERSITY OF THE AT AND FOR IN SCHOOL MEDICINE MEDICAL COLLEGE CENTER CENTRE HOSPITAL INSTITUTE HEALTH "
    "SCIENCE SCIENCES SYSTEM CAMPUS RESEARCH DEPARTMENT DIVISION DE LA INC FOUNDATION CLINIC LTD LIMITED".split()
)


def toks(s: str) -> frozenset:
    s = asc(s).upper().replace("'S", "S")
    return frozenset(t for t in re.sub(r"[^A-Z ]", " ", s).split() if t not in STOP and len(t) > 1)


# Whole-name patterns (regular expressions on the upper-case ASCII name) -> canonical key.
PATTERN = [
    (r"\bUNIVERSITY COLLEGE,? LONDON\b|^UCL( CANCER INSTITUTE)?$|^UNIVERISTY COLLEGE LONDON$", "UCL"),
    (r"^(THE )?INSTITUTE OF CANCER RESEARCH( UK)?$", "ICR"),
    (r"\bROSLIN (INSTITUTE|INSITUTE)\b|\(ROSLIN\)", "EDINBURGH"),
    (r"\bSRUC\b|SCOTLAND.?S RURAL", "RURAL SCOTLANDS"),
    (
        r"\bNIAB\b|NATIONAL INST(ITUTE)? OF AGRICULTUR(AL|E) BOTANY|^EAST MALLING RESEARCH$",
        "AGRICULTURAL BOTANY NATIONAL",
    ),
    (r"EUROPEAN BIOINFORMATICS INSTITUTE|^EMBL-EBI$", "BIOINFORMATICS EUROPEAN"),
    (r"^CENTRO DE INVESTIGACIONES BIOLOGICAS|^CIB-C(SI|IS)C$", "BIOLOGICAS CENTRO CIB CSIC INVESTIGACIONES"),
    (r"^DEFENCE SCIENCE (AND|&) TECH|^DSTL$", "DEFENCE LABORATORY TECHNOLOGY"),
    (r"^SCIENCE AND TECHNOLOGY FACILITIES COUNCIL$|^STFC\b", "COUNCIL FACILITIES TECHNOLOGY"),
    (r"^PUBLIC HEALTH ENGLAND|^PHE$", "ENGLAND PUBLIC"),
    (r"^GENOM(E|ICS) ENGLAND$", "ENGLAND GENOMICS"),
    (r"^JIC$", "INNES JOHN"),
    (r"^AD?HD?B$|AGRICULTURE AND HORTICULTURE DEVELOPMENT BOARD", "AHDB"),
    (r"^TEAGASC\b", "TEAGASC"),
    (r"^PROCTER & GAMBLE", "GAMBLE PROCTER UK"),
    (r"^GLAXOSMITHKLINE", "GLAXOSMITHKLINE GSK"),
    (r"^SIMCYP (LIMITED|LTD)$", "SIMCYP"),
    (r"^BIRKBECK\b", "BIRKBECK LONDON"),
    (r"^ROYAL HOLLOWAY", "HOLLOWAY LONDON ROYAL"),
    (r"^ROYAL VETERINARY COLLEGE", "ROYAL VETERINARY"),
    (r"^QUEEN MARY\b", "LONDON MARY QUEEN"),
    (r"^QUADRAM INSTITUTE( BIOSCIENCE)?$", "BIOSCIENCE QUADRAM"),
    (r"^(MRC[ -])?LABORATORY OF MOLECULAR BIOLOGY$", "BIOLOGY LABORATORY MOLECULAR MRC"),
    (r"^BABRAHAM INSTITUTE \(CAMBRIDGE\)$|^BARBRAHAM INSITUTE$", "BABRAHAM"),
    (r"^UNIVERISTY OF ABERDEEN$", "ABERDEEN"),
    (r"^BRISTISH ANTARCTIC SURVEY$", "ANTARCTIC BRITISH SURVEY"),
    (r"^MEDICINES DISCOVERY CATAPAULT$", "CATAPULT DISCOVERY MEDICINES"),
    (r"^EARLHAM INSTITUE$", "EARLHAM"),
    (r"^KING COLLEGE LONDON$", "KINGS LONDON"),
    (r"^ROTHAMSTEAD RESEARCH$", "ROTHAMSTED"),
    (r"^SWANSAE UNIVERSITY$", "SWANSEA"),
    (r"^TEESIDE UNIVERSITY$", "TEESSIDE"),
    (r"^MRC COGNITION AND BRAIN SCIENCES UNIT$", "CAMBRIDGE"),
    (r"^LIVERPOOL SCHOOL OF TROPICAL MEDICINE & MALAWI", "LIVERPOOL TROPICAL"),
    (r"^UNIVERSITY OF LEEDS AND UNIVERSITY OF$", "LEEDS"),
    (r"^CAMBRIDGE STEM CELL INSTITUTE$", "CAMBRIDGE"),
    (r"^SCHOOL OF COMPUTING NEWCASTLE UNIVERSITY$", "NEWCASTLE"),
    (r"^DIVISION OF WOMAN'S HEALTH KING'S COLLEGE LONDON$", "KINGS LONDON"),
    (r"^NOVARTIS\b", "NOVARTIS"),
    (r"^PFIZER\b", "PFIZER"),
    (r"^ZOETIS\b", "ZOETIS"),
    (r"^NATIONAL UNIVERSITY OF IRELAND,? GALWAY$", "GALWAY"),
    # a board's list of 2017; every later list has the same member at the University of Manchester
    (r"^CANCER RESEARCH UK MANCHESTER INSTITUTE$", "MANCHESTER"),
]
# Lines that name two organizations: the member belongs to both.
DUAL = {
    "KING'S COLLEGE LONDON & THE FRANCIS CRICK INSTITUTE": ("KINGS LONDON", "CRICK FRANCIS"),
    "KING'S COLLEGE LONDON AND THE FRANCIS CRICK INSTITUTE": ("KINGS LONDON", "CRICK FRANCIS"),
    "THE FRANCIS CRICK INSTITUTE AND UCL": ("CRICK FRANCIS", "UCL"),
    "UNIVERSITY OF DUNDEE & JAMES HUTTON INSTITUTE": ("DUNDEE", "HUTTON JAMES"),
    "THE PIRBRIGHT INSTITUTE AND UNIVERSITY OF SURREY": ("PIRBRIGHT", "SURREY"),
    "UNIVERSITY OF LIVERPOOL/UNIVERSITY OF NOTTINGHAM": ("LIVERPOOL", "NOTTINGHAM"),
    "UNIVERSITY OF LEEDS AND UNIVERSITY OF HELSINKI": ("LEEDS", "HELSINKI"),
    "QUADRAM INSTITUTE/EARLHAM INSTITUTE": ("BIOSCIENCE QUADRAM", "EARLHAM"),
    "DURHAM UNIVERSITY/REINNERVATE LTD": ("DURHAM", "REINNERVATE"),
    "SIMCYP/CERTARA AND UNIVERSITY OF SURREY": ("SIMCYP", "SURREY"),
    "NEW ENGLAND BIOLABS, DURHAM UNIVERSITY": ("BIOLABS ENGLAND NEW", "DURHAM"),
    "NANOMERICS, LTD.; UNIVERSITY COLLEGE LONDON; UNIVERSITY OF": ("NANOMERICS", "UCL"),
    "HEPTARES THERAPEUTICS AND UNIVERSITY OF CAMBRIDGE": ("HEPTARES THERAPEUTICS", "CAMBRIDGE"),
    "UNIVERSITY OF CAMBRIDGE/SAINSBURY LABORATORY": ("CAMBRIDGE",),
}
NO_ORG = {"INDEPENDENT", "PRIVATE ADDRESS", ""}
KNOWN: set = set()  # keys of Gateway to Research organization names (filled below)
CANON_LOG: dict = {}


def base_key(name: str) -> tuple:
    u = re.sub(r"\s+", " ", asc(name).upper()).strip()
    if u in NO_ORG:
        return ()
    if u in DUAL:
        return DUAL[u]
    for pat, key in PATTERN:
        if re.search(pat, u):
            return (key,)
    k = " ".join(sorted(toks(u)))
    return (k,) if k else ()


def canon(name: str) -> tuple:
    """Organization keys of a roster or page line. A line that is not a Gateway to Research organization and
    names a unit "at the University of X" takes the key of that university."""
    if name not in CANON_LOG:
        ks = base_key(name)
        if len(ks) == 1 and ks[0] not in KNOWN:
            m = re.search(r"UNIVERSITY OF ([A-Z]+)", asc(name).upper())
            if m and m.group(1) in KNOWN:
                ks = (m.group(1),)
        CANON_LOG[name] = tuple(sorted(set(ks)))
    return CANON_LOG[name]


# ------------------------------------------------------------------------------------------------ Gateway to Research
class Gtr:
    def __init__(self, raw: Path) -> None:
        self.raw = raw
        self.cache: dict = {}
        self.orgname = {}
        for p in (raw / "organisations").glob("*.json"):
            d = json.loads(p.read_text())
            self.orgname[p.stem] = d.get("name") or ""
            self.cache["organisations", p.stem] = d

    def load(self, kind: str, key: str) -> dict:
        if (kind, key) not in self.cache:
            p = self.raw / kind / f"{key}.json"
            self.cache[kind, key] = json.loads(p.read_text()) if p.exists() else {}
        return self.cache[kind, key]

    def org(self, oid: str) -> tuple | None:
        return base_key(self.orgname[oid]) if oid in self.orgname else None

    def employed(self, pid: str) -> tuple | None:
        per = self.load("persons", pid)
        out, ok = set(), bool(per)
        for e in (per or {}).get("links", {}).get("link", []):
            if e["rel"] == "EMPLOYED":
                o = self.org(e["href"].rsplit("/", 1)[-1])
                if o is None:
                    ok = False
                else:
                    out |= set(o)
        return tuple(sorted(out)) if ok else None


G = {"BBSRC": Gtr(COI / "work_bbsrc" / "gtr_full"), "MRC": Gtr(COI / "work_mrc" / "gtr")}
for g in G.values():
    for n in g.orgname.values():
        KNOWN.update(base_key(n))
KNOWN.discard("")


def roles_of(funder: str, refs: list) -> dict | None:
    """Lead organization, applicants (with organization) and role organizations of an application."""
    g = G[funder]
    lead, people, joint = None, {}, set()
    got = {"coi": set(), "rcoi": set(), "pp": set(), "collab": set()}
    miss = 0
    for r_i, ref in enumerate(refs):
        pr = g.load("projects", ref.replace("/", "_"))
        links = pr.get("links", {}).get("link", []) if pr else []
        if not links:
            if r_i == 0:
                return None
            miss += 1
            continue
        lo = None
        for lk in links:
            if lk["rel"] == "LEAD_ORG":
                lo = g.org(lk["href"].rsplit("/", 1)[-1])
        if r_i == 0:
            if not lo:
                return None
            lead = set(lo)
        elif lo:
            joint |= set(lo)
        for lk in links:
            key, rel = lk["href"].rsplit("/", 1)[-1], lk["rel"]
            if rel in ("PI_PER", "COI_PER", "RESEARCH_COI_PER"):
                per = g.load("persons", key)
                emp = g.employed(key)
                if rel == "PI_PER":
                    orgs = set(
                        lo or ()
                    )  # organization at the award: the lead organization of the PI's own award
                else:
                    orgs = set(emp or ())
                    miss += emp is None
                    got["coi" if rel == "COI_PER" else "rcoi"] |= orgs
                if rel != "RESEARCH_COI_PER":
                    p = people.setdefault(
                        "A|" + key,
                        {
                            "nkey": nk(per.get("surname") or "", per.get("firstName") or ""),
                            "orgs": set(),
                            "pi": False,
                        },
                    )
                    p["orgs"] |= orgs
                    p["pi"] |= rel == "PI_PER"
            elif rel in ("PP_ORG", "COLLAB_ORG"):
                o = g.org(key)
                if o is None:
                    miss += 1
                else:
                    got["pp" if rel == "PP_ORG" else "collab"] |= set(o)
    coi = (got["coi"] | joint) - lead
    return {
        "lead": lead,
        "people": people,
        "coi": coi,
        "any": (coi | got["rcoi"] | got["pp"]) - lead,
        "collab": got["collab"] - lead,
        "miss": miss,
        "pis": [(tuple(sorted(lead)), k) for k, p in people.items() if p["pi"]],
    }


# ------------------------------------------------------------------------------------------------ inputs
def pairs(path: Path) -> dict:
    """app -> nkey -> (sim, n_prof, co20 people, coany people, self). Members join on nkey; a member with
    several keys takes the higher score (shared rule), the paper count of that row and the union of lists."""
    P = pd.read_parquet(path, columns=["app", "nkey", "sim", "n_prof", "self", "co20_people", "coany_people"])
    P["nkey"] = P["nkey"].str.replace("'", "")
    P["s"] = P["sim"].fillna(-1.0)
    P = P.sort_values(["app", "nkey", "s", "n_prof"], ascending=[True, True, False, False])
    out: dict = defaultdict(dict)
    for app, k, sim, npf, sf, c20, cany in zip(
        P["app"],
        P["nkey"],
        P["sim"],
        P["n_prof"],
        P["self"],
        P["co20_people"],
        P["coany_people"],
        strict=True,
    ):
        d = out[app]
        if k not in d:
            d[k] = [sim, int(npf), set(c20), set(cany), bool(sf)]
        else:
            d[k][2] |= set(c20)
            d[k][3] |= set(cany)
            d[k][4] |= bool(sf)
    return out


PAIR = {
    "BBSRC": pairs(IN1 / "bbsrc" / "use_pairs_all.parquet"),
    "MRC": pairs(IN1 / "mrc" / "use_pairs_all.parquet"),
}

# BBSRC rosters (attendance lists), core-member page captures, deadlines
ALLR = [f"{y}RM{k}" for y in range(2017, 2026) for k in (1, 2, 3)]
RIDX = {r: i for i, r in enumerate(ALLR)}
DL = {
    "2018RM1": "2018-01-17", "2018RM2": "2018-04-24", "2018RM3": "2018-09-25", "2019RM1": "2019-01-16",
    "2019RM2": "2019-04-30", "2019RM3": "2019-10-02", "2020RM1": "2020-01-15", "2020RM2": "2020-04-29",
    "2020RM3": "2020-09-30", "2021RM1": "2021-01-13", "2021RM2": "2021-04-28", "2021RM3": "2021-09-29",
    "2022RM1": "2022-01-12",
}  # fmt: skip
DL = {k: pd.Timestamp(v) for k, v in DL.items()}


def proxy_meeting(rnd: str) -> pd.Timestamp:
    """Latest plausible meeting day of a BBSRC round (no meeting date is published before 2024RM2; the 2024-25
    lists give late September, mid March and late June). Used only to place page captures and in the checks.
    """
    y, k = int(rnd[:4]), int(rnd[-1])
    return pd.Timestamp({1: f"{y}-06-30", 2: f"{y}-09-30", 3: f"{y + 1}-03-31"}[k])


RO = pd.read_csv(BB / "rosters.csv", dtype=str).fillna("")
RO = RO[RO["round"].isin(ALLR)].copy()
# one line of the 2020RM3 list of committee B has the first name in the place of the organization: the name goes
# back, and the organization is that of the member's other lines
DIRTY = (RO["round"] == "2020RM3") & (RO["committee"] == "B") & (RO["first"] == "")
assert DIRTY.sum() == 1
RO.loc[DIRTY, "first"] = RO.loc[DIRTY, "organisation"]
RO.loc[DIRTY, "organisation"] = "University of Leeds"
RO["nkey"] = [nk(a, b) for a, b in zip(RO["last"], RO["first"], strict=True)]
RO["orgs"] = RO["organisation"].map(canon)
RO["i"] = RO["round"].map(RIDX)
CO = pd.read_csv(BB / "core.csv", dtype=str).fillna("")
CO["nkey"] = [nk(a, b) for a, b in zip(CO["last"], CO["first"], strict=True)]
CO["orgs"] = CO["organisation"].map(canon)
CO["date"] = pd.to_datetime(CO["captured"], format="%Y%m%d")

# MRC membership page captures and rounds
MM = pd.read_csv(COI / "work_mrc" / "in" / "members.csv", dtype=str).fillna("")
MM["nkey"] = [nk(a, b) for a, b in zip(MM["last"], MM["first"], strict=True)]
MM["orgs"] = MM["organisation"].map(canon)
MM["date"] = pd.to_datetime(MM["captured"])
MM["from"] = pd.to_datetime(MM["heading"].str.extract(r"from (\d+ \w+ \d{4})")[0], format="%d %B %Y")
assert MM["from"].notna().all()
MM = MM.rename(columns={"board": "committee"})
Q1 = pd.read_csv(IN1 / "mrc" / "rounds.csv", dtype=str).set_index("round")["closing"]
Q2 = pd.read_csv(COI / "work_mrc" / "in" / "rounds.csv", dtype=str)
Q2["round"] = Q2["meeting"] + Q2["board"]
Q2 = Q2.set_index("round")
assert all(Q1[r] == Q2.at[r, "closing"] for r in Q2.index)


class Page:
    """Captures of a public page of one committee. The page at a date is its last capture on or before it."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.caps = sorted(set(df["date"]))
        self.on: dict = defaultdict(dict)  # nkey -> capture date -> organization keys
        for k, d, o in zip(df["nkey"], df["date"], df["orgs"], strict=True):
            self.on[k][d] = tuple(sorted(set(self.on[k].get(d, ())) | set(o)))
        self.runs = {}  # nkey -> [(first capture, last capture, first later capture without the member)]
        for k, ds in self.on.items():
            out, j = [], 0
            while j < len(self.caps):
                if self.caps[j] in ds:
                    e = j
                    while e + 1 < len(self.caps) and self.caps[e + 1] in ds:
                        e += 1
                    out.append(
                        (self.caps[j], self.caps[e], self.caps[e + 1] if e + 1 < len(self.caps) else POS)
                    )
                    j = e + 1
                else:
                    j += 1
            self.runs[k] = out

    def at(self, t: pd.Timestamp) -> pd.Timestamp | None:
        b = [d for d in self.caps if d <= t]
        return b[-1] if b else None

    def shown(self, k: str, a: pd.Timestamp, b: pd.Timestamp) -> bool:
        """The member is on the page at some date in [a, b] (carried forward from the last capture)."""
        return any(f <= b and h > a for f, _, h in self.runs.get(k, []))

    def kind(self, k: str, due: pd.Timestamp, meet: pd.Timestamp) -> str:
        """past / future / '' by page appearances alone, under the windows of item 4."""
        r = self.runs.get(k, [])
        if not r or self.shown(k, due - YEAR, meet):
            return ""
        if all(h <= due - YEAR for _, _, h in r):
            return "past" if max(la for _, la, _ in r) >= due - 3 * YEAR else ""
        if all(f > meet for f, _, _ in r):
            return "future" if min(f for f, _, _ in r) <= meet + 2 * YEAR else ""
        return ""

    def kind_past(self, k: str, due: pd.Timestamp, meet: pd.Timestamp) -> str:
        """'past' / '' from the runs that began on or before the meeting (UKU_PAST): later runs are not seen."""
        r = [x for x in self.runs.get(k, []) if x[0] <= meet]
        if not r or self.shown(k, due - YEAR, meet):
            return ""
        return "past" if max(la for _, la, _ in r) >= due - 3 * YEAR else ""

    def orgs_in(self, k: str, a: pd.Timestamp, b: pd.Timestamp) -> tuple | None:
        """The single set of organization keys the member carries on captures in [a, b]; None when they differ."""
        s = {o for d, o in self.on.get(k, {}).items() if a <= d <= b}
        return s.pop() if len(s) == 1 else None


CORE = {c: Page(d) for c, d in CO.groupby("committee")}
MPAGE = {c: Page(d) for c, d in MM.groupby("committee")}

# BBSRC attendance: (committee, round index) -> nkey -> organization keys; nkey -> round indices
SAT: dict = defaultdict(dict)
for c, i, k, o in zip(RO["committee"], RO["i"], RO["nkey"], RO["orgs"], strict=True):
    SAT[c, i][k] = tuple(sorted(set(SAT[c, i].get(k, ())) | set(o)))
ATT: dict = defaultdict(set)
for (c, i), d in SAT.items():
    for k in d:
        ATT[c, k].add(i)

# MRC lists: board -> [(from, next from, {capture date -> {nkey -> orgs}})]
MLIST: dict = {}
for c, d in MM.groupby("committee"):
    fr = sorted(set(d["from"]))
    rows = []
    for j, f in enumerate(fr):
        x = d[d["from"] == f]
        caps: dict = defaultdict(dict)
        for k, dt, o in zip(x["nkey"], x["date"], x["orgs"], strict=True):
            caps[dt][k] = tuple(sorted(set(caps[dt].get(k, ())) | set(o)))
        nx = fr[j + 1] if j + 1 < len(fr) else POS
        # a list is in force to the end of its membership year, or to the next list if earlier
        nx = min(nx, pd.Timestamp(year=f.year + (f.month >= 4), month=4, day=1))
        rows.append((f, nx, dict(caps)))
    MLIST[c] = rows


def _my(t: pd.Timestamp) -> int:
    return t.year - (t.month < 4)


# membership years (1 April to 31 March) with no archived list, between the first and the last list of a board
MGAP = {
    c: [
        (pd.Timestamp(year=y, month=4, day=1), pd.Timestamp(year=y + 1, month=4, day=1))
        for y in range(_my(L[0][0]), _my(L[-1][0]))
        if y not in {_my(x[0]) for x in L}
    ]
    for c, L in MLIST.items()
}


def mrc_meeting(com: str, t: pd.Timestamp) -> dict | None:
    """Members on the list in force on the meeting day: the list with the latest heading date on or before it,
    read from its last capture on or before the meeting (its first capture when there is none). None when that
    list starts before the 1 April preceding the meeting (no archived list of that membership year)."""
    L = [x for x in MLIST[com] if x[0] <= t]
    if not L:
        return None
    f, _, caps = L[-1]
    if f < pd.Timestamp(year=t.year - (t.month < 4), month=4, day=1):
        return None
    ds = sorted(caps)
    return caps[max([d for d in ds if d <= t], default=ds[0])]


# ------------------------------------------------------------------------------------------------ applications
APPS = []
drop = Counter()
Ab = pd.read_parquet(COI / "work_bbsrc" / "in" / "apps.parquet")
Am = pd.read_parquet(IN1 / "mrc" / "apps.parquet")
N_ALL = {"BBSRC": len(Ab), "MRC": len(Am)}
for funder, A in (("BBSRC", Ab), ("MRC", Am)):
    for app, rnd, com, refs in zip(A["app"], A["round"], A["committee"], A["references"], strict=True):
        drop[funder, "0 funded applications"] += 1
        if app not in PAIR[funder]:
            drop[funder, "1 no pair table row (no abstract)"] += 1
            continue
        ro = roles_of(funder, list(refs))
        if ro is None:
            drop[funder, "2 no Gateway to Research record or lead organisation"] += 1
            continue
        if any(not G[funder].load("projects", r.replace("/", "_")) for r in refs):
            drop[funder, f"2b a reference has an empty Gateway to Research project file ({app})"] += 1
            continue
        if funder == "BBSRC":
            i = RIDX[rnd]
            due, meet = DL[rnd], proxy_meeting(rnd)
            here = SAT.get((com, i), {})
        else:
            if rnd not in Q2.index:
                drop[funder, "3 no meeting date (2018-05PSMB)"] += 1
                continue
            due, meet = pd.Timestamp(Q2.at[rnd, "closing"]), pd.Timestamp(Q2.at[rnd, "meets"])
            here = mrc_meeting(com, meet)
            if here is None:
                drop[funder, "4 no archived list of the membership year of the meeting"] += 1
                continue
        APPS.append(
            dict(
                funder=funder,
                app=app,
                round=rnd,
                com=com,
                due=due,
                meet=meet,
                here=here,
                year=int(rnd[:4]),
                **ro,
            )
        )

# organization size: distinct principal investigators of the local awards led by the organization in y-1..y+1
PI_AT: dict = defaultdict(set)  # (funder, org key, year) -> PI ids
EV_ALL = {
    f: Counter() for f in N_ALL
}  # organization roles outside the lead organization, all funded applications
for funder, A in (("BBSRC", Ab), ("MRC", Am)):
    for rnd, refs in zip(A["round"], A["references"], strict=True):
        ro = roles_of(funder, list(refs))
        if ro:
            EV_ALL[funder].update(coi=len(ro["coi"]), any=len(ro["any"]), apps=1, apps_coi=bool(ro["coi"]))
            for lead, pid in ro["pis"]:
                for o in lead:
                    PI_AT[funder, o, int(rnd[:4])].add(pid)


def size_of(funder: str, org: str, y: int) -> int:
    return len(
        PI_AT.get((funder, org, y - 1), set())
        | PI_AT.get((funder, org, y), set())
        | PI_AT.get((funder, org, y + 1), set())
    )


LINKS: dict = defaultdict(int)  # all-time project links of the organization records (description only)
for funder, g in G.items():
    for oid, d in g.cache.items():
        if oid[0] == "organisations":
            for o in base_key(d.get("name") or ""):
                LINKS[funder, o] += sum(lk["rel"] == "PROJECT" for lk in d.get("links", {}).get("link", []))


# ------------------------------------------------------------------------------------------------ members of an application
def members_meeting(a: dict) -> tuple[list, Counter]:
    """(nkey, kind, sub, organization keys, evidence) for listed, new and off-roster members."""
    out, cnt = [], Counter()
    com, due, meet, here = a["com"], a["due"], a["meet"], a["here"]
    if a["funder"] == "BBSRC":
        i = RIDX[a["round"]]
        page = CORE[com]
        cap0 = page.at(due)
        for k, o in here.items():
            ev = sorted(set(range(i - 4, i - 1)) & ATT[com, k])
            out.append((k, "listed" if ev else "new", "", o, [ALLR[j] for j in ev]))
        for (c, k), s in ATT.items():
            if c != com or k in here or s & set(range(i - 4, i + 1)):
                continue
            if cap0 is not None and cap0 in page.on.get(k, {}) or page.shown(k, due - YEAR, meet):
                cnt["on the core page at the deadline or within a year of it"] += 1
                continue
            r = page.runs.get(k, [])
            if PAST:
                pre = {j for j in s if j <= i - 5}
                if not pre or max(pre) < i - 10:
                    continue
                sub, win = "past", range(i - 10, i - 4)
            elif max(s) <= i - 5 and max(s) >= i - 10 and all(h <= due - YEAR for _, _, h in r):
                sub, win = "past", range(i - 10, i - 4)
            elif min(s) >= i + 1 and min(s) <= i + 6 and all(f > meet for f, _, _ in r):
                sub, win = "future", range(i + 1, i + 7)
            else:
                continue
            os_ = {SAT[com, j][k] for j in win if k in SAT.get((com, j), {})}
            if len(os_) != 1:
                cnt["off-roster member without a single organisation in the window"] += 1
                continue
            out.append((k, "off", sub, os_.pop(), [ALLR[j] for j in sorted(s)]))
    else:
        page = MPAGE[com]
        cap0 = page.at(due)
        pre = [d for d in page.caps if due - YEAR <= d < due]
        for k, o in here.items():
            ev = [d for d in pre if d in page.on[k]]
            out.append((k, "listed" if ev else "new", "", o, [str(d.date()) for d in ev]))
        lists: dict = defaultdict(list)  # nkey -> lists the member is on
        for f, nx, caps in MLIST[com]:
            for k in set().union(*[set(v) for v in caps.values()]):
                lists[k].append((f, nx, caps))
        for k, L in lists.items():
            if k in here or any(f <= meet and nx > due - YEAR for f, nx, _ in L):
                continue
            if cap0 is not None and cap0 in page.on.get(k, {}):
                cnt["on the board page at the deadline"] += 1
                continue
            if PAST:  # lists that begin after the meeting are not seen
                L = [x for x in L if x[0] <= meet]
                if not L or max(nx for _, nx, _ in L) < due - 3 * YEAR:
                    continue
                if any(g0 <= meet and g1 > due - YEAR for g0, g1 in MGAP[com]):
                    cnt[
                        "past member not confirmable: a membership year with no archived list overlaps the"
                        " dead zone"
                    ] += 1
                    continue
                sub, use = "past", [x for x in L if x[1] >= due - 3 * YEAR]
            elif all(nx <= due - YEAR for _, nx, _ in L):
                if max(nx for _, nx, _ in L) < due - 3 * YEAR:
                    continue
                if any(g0 <= meet and g1 > due - YEAR for g0, g1 in MGAP[com]):
                    cnt[
                        "past member not confirmable: a membership year with no archived list overlaps the"
                        " dead zone"
                    ] += 1
                    continue
                sub, use = "past", [x for x in L if x[1] >= due - 3 * YEAR]
            elif all(f > meet for f, _, _ in L):
                if min(f for f, _, _ in L) > meet + 2 * YEAR:
                    continue
                sub, use = "future", [x for x in L if x[0] <= meet + 2 * YEAR]
            else:
                continue
            os_ = {
                v[k]
                for _, _, caps in use
                for d, v in caps.items()
                if k in v and (d < meet if PAST else d <= meet + 2 * YEAR)
            }
            if len(os_) != 1:
                cnt["off-roster member without a single organisation in the window"] += 1
                continue
            out.append((k, "off", sub, os_.pop(), [str(f.date()) for f, _, _ in L]))
    return out, cnt


def members_page(a: dict) -> tuple[list, Counter] | None:
    """(nkey, kind, sub, organization keys, evidence) for members on the page at the deadline (listed) and
    members on the page at other times only (comparison)."""
    page = (CORE if a["funder"] == "BBSRC" else MPAGE)[a["com"]]
    due, meet = a["due"], a["meet"]
    cap0 = page.at(due)
    if cap0 is None:
        return None
    out, cnt = [], Counter()
    for k, ds in page.on.items():
        if cap0 in ds:
            out.append((k, "listed", "", ds[cap0], [str(cap0.date())]))
            continue
        sub = page.kind_past(k, due, meet) if PAST else page.kind(k, due, meet)
        if not sub:
            continue
        o = (
            page.orgs_in(k, due - 3 * YEAR, due - YEAR)
            if sub == "past"
            else page.orgs_in(k, meet + DAY, meet + 2 * YEAR)
        )
        if o is None:
            cnt["comparison member without a single organisation in the window"] += 1
            continue
        out.append((k, "comparison", sub, o, [str(d.date()) for d in sorted(ds)]))
    return out, cnt


def visible_orgs(a: dict) -> set:
    """Organizations of members who are not at the meeting but appear between deadline - 1 year and the
    meeting, or are on the public page at the deadline (the member-level test of item 4, taken per organization).
    """
    com, due, meet, here = a["com"], a["due"], a["meet"], a["here"]
    out: set = set()
    if a["funder"] == "BBSRC":
        page, i = CORE[com], RIDX[a["round"]]
        for j in range(i - 4, i):
            for k, o in SAT.get((com, j), {}).items():
                if k not in here:
                    out |= set(o)
    else:
        page = MPAGE[com]
        for f, nx, caps in MLIST[com]:
            if f <= meet and nx > due - YEAR:
                for v in caps.values():
                    for k, o in v.items():
                        if k not in here:
                            out |= set(o)
    cap0 = page.at(due)
    for k, ds in page.on.items():
        if k not in here and (cap0 in ds or page.shown(k, due - YEAR, meet)):
            before = [d for d in ds if d <= meet]
            for d in ds:
                if due - YEAR <= d <= meet or (before and d == max(before)):
                    out |= set(ds[d])
    return out


def band_of(rk: float) -> str:
    return "unscored" if rk != rk else "1-3" if rk <= 3 else "4-10" if rk <= 10 else "11+"


def build() -> pd.DataFrame:
    rows, why, notes = [], Counter(), Counter()
    for a in APPS:
        f, app = a["funder"], a["app"]
        sc = PAIR[f][app]
        here = a["here"]
        why[f, "5 applications with a usable meeting"] += 1
        msim = np.array([sc[k][0] for k in here if k in sc and sc[k][0] == sc[k][0]])
        if len(msim) < 5:
            why[f, "6 fewer than 5 scored members at the meeting"] += 1
            continue
        names = {p["nkey"] for p in a["people"].values()}
        if names & set(here) or any(sc[k][4] for k in here if k in sc):
            why[f, "7 an applicant is a member at the meeting"] += 1
            continue
        why[f, "8 eligible applications"] += 1
        vis = visible_orgs(a)
        for comp in ("meeting", "page"):
            if comp == "meeting":
                mem, cnt = members_meeting(a)
            else:
                got = members_page(a)
                if got is None:
                    why[f, "page: no capture on or before the deadline"] += 1
                    continue
                mem, cnt = got
                if names & {k for k, kind, *_ in mem if kind == "listed"}:
                    why[f, "page: an applicant is on the page at the deadline"] += 1
                    continue
            for k_, v_ in cnt.items():
                notes[f, comp, k_] += v_
            by: dict = defaultdict(list)
            for k, kind, sub, orgs, ev in mem:
                for o in orgs:
                    by[o].append((k, kind, sub, ev))
            for org, ms in by.items():
                if org in a["lead"]:
                    continue
                kinds = {m[1] for m in ms}
                arm = (
                    "listed"
                    if "listed" in kinds
                    else "new"
                    if "new" in kinds
                    else ("off" if comp == "meeting" else "comparison")
                )
                ms = [m for m in ms if m[1] == arm]
                # rank of each member among the scored members of the meeting
                rk = {}
                for k, *_ in ms:
                    s = sc.get(k, [np.nan, 0])[0]
                    rk[k] = 1 + int((msim > s).sum()) if s == s else np.nan
                scored = [k for k in rk if rk[k] == rk[k]]
                if scored:
                    best = min(scored, key=lambda k: (rk[k], -sc[k][0], k))
                else:
                    best = min(rk, key=lambda k: (-sc.get(k, [np.nan, 0])[1], k))
                # exclusion: named on the application, or a paper with an applicant placed elsewhere
                away = {key for key, p in a["people"].items() if org not in p["orgs"]}
                away_names = {a["people"][key]["nkey"] for key in away}
                ex_name = ex_any = ex_20 = own_only = False
                for k, *_ in ms:
                    own = {key for key, p in a["people"].items() if p["nkey"] == k}
                    ex_name |= k in away_names
                    own_only |= k in names and k not in away_names
                    if k in sc:
                        ex_20 |= bool((sc[k][2] - own) & away)
                        ex_any |= bool((sc[k][3] - own) & away)
                rows.append(
                    dict(
                        comparison=comp, funder=f, app=app, meeting=f"{f}:{a['round']}{a['com'] if f == 'BBSRC' else ''}",
                        committee=f"{f}:{a['com']}", round=a["round"], year=a["year"], org=org, arm=arm,
                        sub="/".join(sorted({m[2] for m in ms} - {""})), n_members=len(ms), best=best,
                        rank=rk[best], band=band_of(rk[best]), sim=sc.get(best, [np.nan])[0],
                        n_prof=sc.get(best, [np.nan, 0])[1], ex_name=ex_name, ex_any=ex_any, ex_20=ex_20,
                        member_is_coi_here=own_only, coi=org in a["coi"], any=org in a["any"],
                        collab=org in a["collab"], other_visible=org in vis and arm in ("off", "new"), size=size_of(f, org, a["year"]), links=LINKS.get((f, org), 0),
                        due=a["due"], meet=a["meet"], copi_elsewhere=bool(a["coi"]),
                        members=json.dumps([[m[0], m[2], m[3]] for m in ms]),
                    )
                )  # fmt: skip
    U = pd.DataFrame(rows)
    return U, why, notes


def fifths(v: pd.Series) -> pd.Series:
    """Class 0 for the value 0; the positive values in fifths cut on values, so equal values share a class."""
    pos = v[v > 0]
    if not len(pos):
        return pd.Series(0, index=v.index)
    edges = np.unique(np.quantile(pos, [0.2, 0.4, 0.6, 0.8], method="higher"))
    return pd.Series(np.where(v > 0, 1 + np.searchsorted(edges, v, side="left"), 0), index=v.index)


def variant(U: pd.DataFrame, comp: str, excl: str) -> pd.DataFrame:
    """Units of one comparison after one exclusion rule, with the control classes (per funder)."""
    D = U[(U["comparison"] == comp) & ~U["ex_name"] & ~U[excl]].copy()
    D["size5"] = D.groupby("funder")["size"].transform(fifths)
    D["pf5"] = D.groupby("funder")["n_prof"].transform(fifths)
    D["links5"] = D.groupby("funder")["links"].transform(fifths)
    return D


def in_model(D: pd.DataFrame, ref: str) -> pd.DataFrame:
    ok = D.groupby("app")["arm"].transform(lambda s: (s == "listed").any() and (s == ref).any())
    return D[ok].reset_index(drop=True)


EST: list = []


def fit(D: pd.DataFrame, ref: str, tag: dict, size_col: str = "size5") -> None:
    """Linear probability model with application fixed effects; listed x band, new x band, band, controls.
    Intervals: percentiles over 2,000 resamples of meetings (seed 42), as lpm() of strategic_full.py."""
    D = in_model(D, ref)
    top = (D["arm"] == "listed") & (D["band"] == "1-3") if len(D) else pd.Series(dtype=bool)
    rf = (D["arm"] == ref) & (D["band"] == "1-3") if len(D) else pd.Series(dtype=bool)
    base = dict(
        tag,
        n_units=len(D),
        n_apps=D["app"].nunique() if len(D) else 0,
        n_meetings=D["meeting"].nunique() if len(D) else 0,
    )
    if not len(D) or not top.any() or not rf.any():
        for y in YS:
            for c_ in (False, True):
                for o_ in (False, True):
                    EST.append(
                        dict(
                            base,
                            controls=c_,
                            org_fe=o_,
                            outcome=y,
                            note="no listed or no comparison unit in the top band",
                        )
                    )
        return
    g = D["app"].astype("category").cat.codes.values
    oc = (D["org"] + "|" + D["committee"]).astype("category").cat.codes.values
    m = D["meeting"].astype("category").cat.codes.values
    nm = int(m.max()) + 1
    Wt = np.random.default_rng(SEED).multinomial(nm, np.full(nm, 1 / nm), size=DRAWS).astype(float)
    arms = ["listed"] + (["new"] if (D["arm"] == "new").any() else [])
    core = {f"{u}:{b}": ((D["arm"] == u) & (D["band"] == b)).values for b in BANDS for u in arms}
    core.update({f"band:{b}": (D["band"] == b).values for b in BANDS[1:]})
    ctrl = {}
    for fu in sorted(D["funder"].unique()):  # control classes are funder-specific
        for col in (size_col, "pf5"):
            for j in sorted(D.loc[D["funder"] == fu, col].unique())[1:]:
                ctrl[f"{fu}:{col}:{j}"] = ((D["funder"] == fu) & (D[col] == j)).values
    for org in (False, True):

        def sweep(v: np.ndarray, org: bool = org) -> np.ndarray:
            v = v.astype(float).copy()
            for _ in range(300 if org else 1):
                v -= (np.bincount(g, weights=v) / np.bincount(g))[g]
                if org:
                    v -= (np.bincount(oc, weights=v) / np.bincount(oc))[oc]
            return v

        for controls in (False, True):
            cols = dict(core, **(ctrl if controls else {}))
            names = list(cols)
            X = np.column_stack([sweep(c) for c in cols.values()])
            keep = X.std(0) > 1e-9
            X, names = X[:, keep], [n for n, k in zip(names, keep, strict=True) if k]
            XX = np.zeros((nm, X.shape[1], X.shape[1]))
            np.add.at(XX, m, X[:, :, None] * X[:, None, :])
            rc = np.finfo(float).eps * X.shape[1]  # the cut-off of lstsq(rcond=None), as lpm()
            inv0 = np.linalg.pinv(XX.sum(0), rcond=rc, hermitian=True)
            invb = np.linalg.pinv(np.tensordot(Wt, XX, 1), rcond=rc, hermitian=True)
            for y in YS:
                e = dict(
                    base, controls=controls, org_fe=org, outcome=y, events=int(D[y].sum()),
                    top_listed_events=int(D.loc[top, y].sum()), top_listed_n=int(top.sum()),
                    top_ref_events=int(D.loc[rf, y].sum()), top_ref_n=int(rf.sum()),
                    top_new_events=int(D.loc[(D["arm"] == "new") & (D["band"] == "1-3"), y].sum()),
                    top_new_n=int(((D["arm"] == "new") & (D["band"] == "1-3")).sum()),
                    r11_listed_events=int(D.loc[(D["arm"] == "listed") & (D["band"] == "11+"), y].sum()),
                    r11_listed_n=int(((D["arm"] == "listed") & (D["band"] == "11+")).sum()),
                    r11_ref_events=int(D.loc[(D["arm"] == ref) & (D["band"] == "11+"), y].sum()),
                    r11_ref_n=int(((D["arm"] == ref) & (D["band"] == "11+")).sum()), note="",
                )  # fmt: skip
                if "listed:1-3" not in names:
                    EST.append(dict(e, note="listed x top band not identified"))
                    continue
                yd = sweep(D[y].values)
                Xy = np.zeros((nm, X.shape[1]))
                np.add.at(Xy, m, X * yd[:, None])
                b = inv0 @ Xy.sum(0)
                bb = np.einsum("bij,bj->bi", invb, Wt @ Xy)
                i = names.index("listed:1-3")
                e.update(
                    per_1000=1000 * b[i],
                    lo=1000 * np.percentile(bb[:, i], 2.5),
                    hi=1000 * np.percentile(bb[:, i], 97.5),
                )
                if "listed:11+" in names:
                    j = names.index("listed:11+")
                    d = bb[:, i] - bb[:, j]
                    e.update(
                        net11=1000 * (b[i] - b[j]),
                        net11_lo=1000 * np.percentile(d, 2.5),
                        net11_hi=1000 * np.percentile(d, 97.5),
                    )
                else:
                    e["note"] = "listed x rank 11+ not identified"
                if (
                    PAST and "new:1-3" in names
                ):  # members at the meeting that the recent attendance lists did not show
                    k = names.index("new:1-3")
                    d = bb[:, i] - bb[:, k]
                    e.update(
                        new=1000 * b[k], new_lo=1000 * np.percentile(bb[:, k], 2.5), new_hi=1000 * np.percentile(bb[:, k], 97.5),
                        listed_minus_new=1000 * (b[i] - b[k]), lmn_lo=1000 * np.percentile(d, 2.5), lmn_hi=1000 * np.percentile(d, 97.5),
                    )  # fmt: skip
                EST.append(e)


def estimates(V: dict) -> pd.DataFrame:
    """Every fit of the table: by comparison, exclusion rule, council and sample, and three variants of the main
    cell. V holds the units of each comparison and exclusion rule (variant())."""
    FUNDERS = (("BBSRC", ["BBSRC"]), ("MRC", ["MRC"]), ("pooled", ["BBSRC", "MRC"]))
    for comp, ref in (("meeting", "off"), ("page", "comparison")):
        for excl, xl in (("ex_any", "any number of authors (main)"), ("ex_20", "at most 20 authors")):
            D0 = V[comp, excl]
            for fname, fs in FUNDERS:
                for sample in ("all funded", "co-investigator elsewhere"):
                    D = D0[D0["funder"].isin(fs)]
                    if sample != "all funded":
                        D = D[D["copi_elsewhere"]]
                    fit(
                        D,
                        ref,
                        dict(comparison=comp, funder=fname, sample=sample, exclusion=xl, variant="main"),
                    )
    # labeled extra: size from the all-time project links of the organization record (main cell only)
    for comp, ref in (("meeting", "off"), ("page", "comparison")):
        for fname, fs in FUNDERS:
            D = V[comp, "ex_any"]
            fit(
                D[D["funder"].isin(fs)],
                ref,
                dict(
                    comparison=comp,
                    funder=fname,
                    sample="all funded",
                    exclusion="any number of authors (main)",
                    variant="size from all-time project links",
                ),
                size_col="links5",
            )
    # labeled extra: off-roster and new organizations with no other visible member (main cell only)
    for fname, fs in FUNDERS:
        D = V["meeting", "ex_any"]
        D = D[D["funder"].isin(fs) & ~D["other_visible"]]
        fit(
            D,
            "off",
            dict(
                comparison="meeting",
                funder=fname,
                sample="all funded",
                exclusion="any number of authors (main)",
                variant="no other visible member",
            ),
        )
    E = pd.DataFrame(EST)
    first = [
        "comparison",
        "funder",
        "sample",
        "exclusion",
        "variant",
        "controls",
        "org_fe",
        "outcome",
        "n_apps",
        "n_meetings",
        "n_units",
        "events",
        "top_listed_events",
        "top_listed_n",
        "top_ref_events",
        "top_ref_n",
        "per_1000",
        "lo",
        "hi",
        "net11",
        "net11_lo",
        "net11_hi",
    ]
    return E[first + [c for c in E.columns if c not in first]]


# ------------------------------------------------------------------------------------------------ checks on the raw files
def check_raw(U: pd.DataFrame) -> None:
    """Checks (i) and (ii), recomputed from the raw rosters and captures with dates only (separate code)."""
    ro = pd.read_csv(BB / "rosters.csv", dtype=str).fillna("")
    bad = (ro["round"] == "2020RM3") & (ro["committee"] == "B") & (ro["first"] == "")  # as for RO
    ro.loc[bad, "first"] = ro.loc[bad, "organisation"]
    ro["k"] = [nk(a, b) for a, b in zip(ro["last"], ro["first"], strict=True)]
    order = sorted(ro["round"].unique())
    att = ro.groupby(["committee", "k"])["round"].agg(set).to_dict()
    co = pd.read_csv(BB / "core.csv", dtype=str).fillna("")
    co["d"] = pd.to_datetime(co["captured"], format="%Y%m%d")
    mm = pd.read_csv(COI / "work_mrc" / "in" / "members.csv", dtype=str).fillna("")
    mm["d"] = pd.to_datetime(mm["captured"])
    mm["h"] = pd.to_datetime(mm["heading"].str.extract(r"from (\d+ \w+ \d{4})")[0], format="%d %B %Y")
    mm["committee"] = mm["board"]
    seen, heads, capd = {}, {}, {}
    for fu, t in (("BBSRC", co), ("MRC", mm)):
        t["k"] = [nk(a, b) for a, b in zip(t["last"], t["first"], strict=True)]
        for (c, k), x in t.groupby(["committee", "k"]):
            seen[fu, c, k] = np.array(sorted(set(x["d"])), dtype="datetime64[ns]")
            if fu == "MRC":
                heads[c, k] = sorted(set(x["h"]))
        for c, x in t.groupby("committee"):
            capd[fu, c] = {d: set(y["k"]) for d, y in x.groupby("d")}
    none = np.array([], dtype="datetime64[ns]")
    for comp, ref in (("meeting", "off"), ("page", "comparison")):
        bad1 = n1 = bad2 = n2 = 0
        worst = pd.Timedelta(days=10**5)
        X = U[(U["comparison"] == comp) & U["arm"].isin(["listed", ref])]
        for r in X.itertuples():
            fu, com = r.committee.split(":")
            caps = capd[fu, com]
            before = [d for d in caps if d <= r.due]
            last = max(before) if before else None
            for k, _, _ in json.loads(r.members):
                d = seen.get((fu, com, k), none)
                a_ = att.get((com, k), set()) if fu == "BBSRC" else set()
                i = order.index(r.round) if fu == "BBSRC" else -1
                if r.arm == "listed":
                    n1 += 1
                    if comp == "page":  # evidence: the last capture on or before the deadline
                        ok = last is not None and k in caps[last]
                        gap = r.due - last if ok else worst
                    elif (
                        fu == "BBSRC"
                    ):  # evidence: attendance at a round of i-4..i-2, which met before the deadline
                        ev = [x for x in order[max(i - 4, 0) : i - 1] if x in a_]
                        ok = bool(ev) and r.round in a_ and all(proxy_meeting(x) < r.due for x in ev)
                        gap = min([r.due - proxy_meeting(x) for x in ev], default=worst)
                    else:  # evidence: a capture of the board page dated in the year before the closing date
                        ev = d[(d < r.due) & (d >= r.due - YEAR)]
                        ok = len(ev) > 0
                        gap = r.due - pd.Timestamp(ev.max()) if ok else worst
                    bad1 += not ok
                    worst = min(worst, gap)
                else:
                    n2 += 1
                    ok = not ((d >= r.due - YEAR) & (d <= r.meet)).any() and not (
                        last is not None and k in caps[last]
                    )
                    if fu == "BBSRC" and comp == "meeting":
                        ok &= not (set(order[max(i - 4, 0) : i + 1]) & a_)
                    if (
                        fu == "MRC" and comp == "meeting"
                    ):  # on no list whose membership year (to 31 March) touches the zone
                        ok &= not any(
                            h <= r.meet
                            and pd.Timestamp(year=h.year + (h.month >= 4), month=4, day=1) > r.due - YEAR
                            for h in heads.get((com, k), [])
                        )
                    bad2 += not ok
        say(
            f"  {comp}: (i) listed members checked {n1} (member x unit), with no evidence dated before the"
            f" deadline {bad1}; smallest gap from the evidence to the deadline {worst.days} days. (ii) {ref}"
            f" members checked {n2}, appearing between deadline - 1 year and the meeting or on the page at"
            f" the deadline: {bad2}"
        )


# ------------------------------------------------------------------------------------------------ run
say(
    "TEST FOR USE AT BBSRC AND MRC"
    + ("; off-roster members from the meeting's past only (UKU_PAST)" if PAST else "")
)
U, why, notes = build()
U.to_parquet(OUTDIR / "units_raw.parquet", index=False)
say("\n== Sample cascade (applications)")
for (f, k), v in sorted({**drop, **why}.items()):
    say(f"  {f:<6}{k}: {v}")
say("\n== Members set aside while building arms (member x application)")
for (f, comp, k), v in sorted(notes.items()):
    say(f"  {f:<6}{comp:<8}{k}: {v}")
say("\n== Organisation names: non-identity mappings applied to roster and page lines")
for name, keys in sorted(CANON_LOG.items(), key=lambda x: x[1]):
    plain = (" ".join(sorted(toks(name))),)
    if keys != plain:
        say(
            f"  {name!r} ->"
            f" {list(keys)}{'' if all(k in KNOWN for k in keys) else '  [not a Gateway to Research organisation]'}"
        )
odd = sorted({k for ks in CANON_LOG.values() for k in ks if k not in KNOWN})
say(
    f"  organisation keys on rosters or pages that are no Gateway to Research organisation ({len(odd)}; they"
    " can never carry an outcome): " + "; ".join(odd)
)

say("\n== Checks (i) and (ii), from the raw rosters and captures")
check_raw(U)

say(
    "\n== Check (ii), per organisation: off-roster and new units whose organisation has ANOTHER member, not"
    " at the meeting, who"
)
say(
    "   appears between deadline - 1 year and the meeting or is on the public page at the deadline (kept in"
    " the main fit, as"
)
say(
    "   item 4 asks only for no member at the meeting; dropped in the variant 'no other visible member')."
    " Units, coi events:"
)
x_ = U[(U["comparison"] == "meeting") & U["arm"].isin(["off", "new"]) & ~U["ex_name"] & ~U["ex_any"]]
t = (
    x_.groupby(["funder", "arm", "other_visible", "band"])["coi"]
    .agg(["size", "sum"])
    .unstack("band")
    .reindex(columns=BANDS, level=1)
)
say("    " + t.to_string().replace("\n", "\n    "))

say(
    "\n== Check (iii): units by arm and band, per funder (after the main exclusion; all eligible"
    " applications)"
)
V = {(c, x): variant(U, c, x) for c in ("meeting", "page") for x in ("ex_any", "ex_20")}
for comp in ("meeting", "page"):
    D = V[comp, "ex_any"]
    say(f"  {comp} comparison")
    t = D.groupby(["funder", "arm", "band"]).size().unstack(fill_value=0).reindex(columns=BANDS, fill_value=0)
    say("    " + t.to_string().replace("\n", "\n    "))
    ref = "off" if comp == "meeting" else "comparison"
    t = D[D["arm"] == ref].groupby(["funder", "sub"]).size()
    say(f"    {ref} units by kind of member: " + ", ".join(f"{a} {b} {v}" for (a, b), v in t.items()))
    if comp == "meeting":
        t = (
            D[D["arm"] == "off"]
            .groupby(["funder", "round"])["sub"]
            .agg(
                lambda s: (
                    f"past {int(s.str.contains('past').sum())} future {int(s.str.contains('future').sum())}"
                )
            )
        )
        say("    off-roster units by round (past, future):")
        for (a, b), v in t.items():
            say(f"      {a} {b}: {v}")

say("\n== MRC meetings")
ms_ = defaultdict(lambda: [0, 0])
for a in APPS:
    if a["funder"] == "MRC":
        ms_[a["round"]][0] += 1
for r_ in Q1.index:
    n_all = int((Am["round"] == r_).sum())
    if r_ not in Q2.index:
        say(f"  {r_}: {n_all} applications, no meeting date in work_mrc/in/rounds.csv: left out")
    elif r_ not in ms_:
        say(f"  {r_}: {n_all} applications, no archived list of the membership year of the meeting: left out")
    else:
        t_, c_ = pd.Timestamp(Q2.at[r_, "closing"]), Q2.at[r_, "board"]
        pre_ = [d for d in MPAGE[c_].caps if t_ - YEAR <= d < t_]
        if not pre_:
            say(
                f"  {r_}: {n_all} applications, no capture of the board page in the year before the closing"
                f" date {t_.date()}: no listed member, so no application enters the meeting comparison"
            )
say("  every other meeting has a list for the meeting day and a capture in the year before the closing date")

say(
    "\n== Composition of the arms in the top band (main exclusion): share of units with size 0, median size,"
    " mean n_prof"
)
for comp in ("meeting", "page"):
    D = V[comp, "ex_any"]
    t = (
        D[D["band"] == "1-3"]
        .groupby(["funder", "arm"])
        .agg(
            n=("size", "size"),
            size0=("size", lambda v: (v == 0).mean()),
            median_size=("size", "median"),
            no_gtr=("org", lambda v: (~v.isin(KNOWN)).mean()),
            n_prof=("n_prof", "mean"),
            coi=("coi", "sum"),
            collab=("collab", "sum"),
        )
    )
    say(f"  {comp}\n    " + t.round(3).to_string().replace("\n", "\n    "))

x_ = V["page", "ex_any"].merge(
    U.loc[U["comparison"] == "meeting", ["app", "org", "arm"]].rename(columns={"arm": "meeting_arm"}),
    on=["app", "org"],
    how="left",
)
x_["meeting_arm"] = x_["meeting_arm"].fillna("no unit")
t = x_[x_["band"] == "1-3"].groupby(["funder", "arm", "meeting_arm"])["coi"].agg(["size", "sum"])
say(
    "  page units of the top band by their arm in the meeting comparison (units, coi events)\n    "
    + t.to_string().replace("\n", "\n    ")
)

say("\n== Check (iv): units removed by each exclusion rule, by arm (of them with the outcome coi / any)")
for comp in ("meeting", "page"):
    D = U[U["comparison"] == comp]
    for f in ("BBSRC", "MRC"):
        for arm, x in D[D["funder"] == f].groupby("arm"):
            parts = []
            for lab, msk in (
                ("named on the application", x["ex_name"]),
                ("paper with an applicant elsewhere, any number of authors", x["ex_any"]),
                ("paper with an applicant elsewhere, at most 20 authors", x["ex_20"]),
                ("removed, main rule (named or any-size paper)", x["ex_name"] | x["ex_any"]),
                ("removed, sensitivity (named or paper of at most 20 authors)", x["ex_name"] | x["ex_20"]),
            ):
                parts.append(
                    f"{lab} {int(msk.sum())} ({int(x.loc[msk, 'coi'].sum())} /"
                    f" {int(x.loc[msk, 'any'].sum())})"
                )
            say(
                f"  {comp:<8}{f:<6}{arm:<11}units {len(x)} (coi {int(x['coi'].sum())}, any"
                f" {int(x['any'].sum())}): " + "; ".join(parts)
            )
            k_ = x["member_is_coi_here"]
            if k_.any():
                say(
                    f"{'':<27}units whose member is an applicant placed at the unit's own organisation (not"
                    f" removed by name): {int(k_.sum())}, coi {int(x.loc[k_, 'coi'].sum())}, of them removed"
                    f" by a paper {int((k_ & x['ex_any']).sum())}"
                )

say("\n== Check (v): share of applications and of events in the model (main exclusion)")
ELIG = set(U["app"])
EVE = {f: Counter() for f in N_ALL}
for a in APPS:
    if a["app"] in ELIG:
        EVE[a["funder"]].update(coi=len(a["coi"]), any=len(a["any"]))
for f in N_ALL:
    say(
        f"  {f}: funded applications {N_ALL[f]}, with a Gateway to Research record {EV_ALL[f]['apps']}, of"
        f" them with a co-investigator (or joint award) at another organisation {EV_ALL[f]['apps_coi']};"
        f" organisations outside the lead with the role coi {EV_ALL[f]['coi']}, any {EV_ALL[f]['any']}; on"
        f" eligible applications coi {EVE[f]['coi']}, any {EVE[f]['any']}"
    )
for comp, ref in (("meeting", "off"), ("page", "comparison")):
    D = in_model(V[comp, "ex_any"], ref)
    Dall = U[U["comparison"] == comp]
    for f in ("BBSRC", "MRC"):
        x = D[D["funder"] == f]
        xa = Dall[Dall["funder"] == f]
        say(
            f"  {comp:<8}{f:<6}applications in the model {x['app'].nunique()} of {N_ALL[f]} funded "
            f"({x['app'].nunique() / N_ALL[f]:.1%}); meetings {x['meeting'].nunique()}; units {len(x)}; "
            + "; ".join(
                f"{y}: events on units in the model {int(x[y].sum())} ="
                f" {int(x[y].sum()) / max(EV_ALL[f][y], 1):.1%} of the {EV_ALL[f][y]} on all funded"
                f" applications (events on any candidate unit before exclusions {int(xa[y].sum())})"
                for y in ("coi", "any")
            )
        )

say("\n== Check (vi): controls (main exclusion, units of all eligible applications; classes are per funder)")
for comp in ("meeting", "page"):
    D = V[comp, "ex_any"]
    for f in ("BBSRC", "MRC"):
        x = D[D["funder"] == f]
        for col, val in (("size5", "size"), ("pf5", "n_prof")):
            t = x.groupby(col)[val].agg(["size", "min", "max"])
            say(
                f"  {comp:<8}{f:<6}{col}: "
                + "; ".join(
                    f"class {i}: n {int(r['size'])}, {val} {int(r['min'])}-{int(r['max'])}"
                    for i, r in t.iterrows()
                )
            )
        two = int((x.groupby(["org", "year"])["size5"].nunique() > 1).sum())
        cov = x.drop_duplicates(["org", "year"])
        say(
            f"  {comp:<8}{f:<6}organisation-years in two size classes: {two}; organisation-years {len(cov)},"
            f" with size 0: {int((cov['size'] == 0).sum())}; units with size 0: {int((x['size'] == 0).sum())}"
            f" of {len(x)}; Spearman of size with the all-time project links of the organisation record"
            f" {x['size'].corr(x['links'], method='spearman'):.2f}"
        )
say(
    "  size coverage: the local Gateway to Research records hold only the funded awards of the study itself"
    f" (BBSRC {sum(len(r) for r in Ab['references'])} awards of the 13 responsive-mode rounds"
    f" 2018RM1-2022RM1; MRC {len(Am)} board awards of 2018-2022), not all awards of the council; windows are"
    " cut at the edge years (no 2017 and no 2023 awards; BBSRC 2022 holds one round)."
)

say("\n== Estimates (listed minus comparison in the top band, per 1,000 organisations)")
E = estimates(V)
E.round(3).to_csv(OUTDIR / "estimates.csv", index=False)


def show(title: str, q: str) -> None:
    say(f"\n{title}")
    for r in E.query(q).itertuples():
        if r.per_1000 != r.per_1000:
            say(f"  {r.funder:<7}{r.outcome:<7}apps {r.n_apps}, meetings {r.n_meetings}: {r.note}")
            continue
        say(
            f"  {r.funder:<7}{r.outcome:<7}apps {r.n_apps}, meetings {r.n_meetings}, units {r.n_units}; top"
            f" band listed {r.top_listed_events}/{r.top_listed_n}, comparison"
            f" {r.top_ref_events}/{r.top_ref_n}, new {r.top_new_events}/{r.top_new_n}; {r.per_1000:.1f}"
            f" ({r.lo:.1f} to {r.hi:.1f}); net of rank 11+ {r.net11:.1f} ({r.net11_lo:.1f} to"
            f" {r.net11_hi:.1f}) [rank 11+: listed {r.r11_listed_events}/{r.r11_listed_n}, comparison"
            f" {r.r11_ref_events}/{r.r11_ref_n}] {r.note}"
        )
        if PAST and pd.notna(getattr(r, "new", None)):
            say(
                f"{'':<9}new members {r.new:.1f} ({r.new_lo:.1f} to {r.new_hi:.1f}); listed minus new "
                f"{r.listed_minus_new:.1f} ({r.lmn_lo:.1f} to {r.lmn_hi:.1f})"
            )


MAIN = "sample == 'all funded' and exclusion == 'any number of authors (main)' and variant == 'main'"
for comp in ("meeting", "page"):
    show(
        f"MAIN TABLE, {comp} comparison: all funded applications, controls, no organisation fixed effects,"
        " main exclusion",
        f"comparison == '{comp}' and {MAIN} and controls and not org_fe",
    )
    show(
        f"{comp}: without controls",
        f"comparison == '{comp}' and {MAIN} and not controls and not org_fe and outcome != 'collab'",
    )
    show(
        f"{comp}: controls and organisation-by-committee fixed effects",
        f"comparison == '{comp}' and {MAIN} and controls and org_fe and outcome != 'collab'",
    )
    show(
        f"{comp}: applications with a co-investigator at another organisation (controls, no organisation FE)",
        f"comparison == '{comp}' and sample != 'all funded' and exclusion == 'any number of authors (main)'"
        " and controls and not org_fe and outcome != 'collab'",
    )
    show(
        f"{comp}: exclusion on papers of at most 20 authors (controls, no organisation FE)",
        f"comparison == '{comp}' and sample == 'all funded' and exclusion == 'at most 20 authors' and"
        " controls and not org_fe and outcome != 'collab'",
    )
    show(
        f"{comp}: size classes from all-time project links (controls, no organisation FE)",
        f"comparison == '{comp}' and variant == 'size from all-time project links' and controls and not"
        " org_fe and outcome != 'collab'",
    )
show(
    "meeting: off-roster and new organisations with no other visible member (controls, no organisation FE)",
    "variant == 'no other visible member' and controls and not org_fe",
)
show(
    "meeting: the same, without controls",
    "variant == 'no other visible member' and not controls and not org_fe and outcome != 'collab'",
)

# units.parquet: every candidate unit with its flags; control classes and model membership per exclusion rule
K = ["comparison", "app", "org", "arm"]
parts = []
for comp, ref in (("meeting", "off"), ("page", "comparison")):
    X = U[U["comparison"] == comp].copy()
    for excl, sfx in (("ex_any", ""), ("ex_20", "_20")):
        D = V[comp, excl]
        D = D.assign(m_=D["app"].isin(set(in_model(D, ref)["app"])))[K + ["size5", "pf5", "links5", "m_"]]
        D.columns = K + [f"size5{sfx}", f"pf5{sfx}", f"links5{sfx}", f"in_model{sfx}"]
        X = X.merge(D, on=K, how="left")
        X[f"in_model{sfx}"] = X[f"in_model{sfx}"].fillna(False).astype(bool)
    parts.append(X)
pd.concat(parts, ignore_index=True).to_parquet(OUTDIR / "units.parquet", index=False)
(OUTDIR / "units_raw.parquet").unlink()
(OUTDIR / "summary.txt").write_text("\n".join(log) + "\n")
