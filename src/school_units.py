"""Schools of reviewers and PIs, for the institutional tie counted by school.

Shared by school_rule.py and build/strategic_full.py (UNIT=school). A person's unit is the canonical
institution and, inside a multi-school institution, the school. The type of school on an award record
(ExPORTER ED_INST_TYPE) names the school; types that name none are unknown. Schools are bit masks over BASE,
so a combined school (medicine and dentistry) shares a unit with either part. An institution whose award
records carry fewer than two schools is one unit.

status of a lookup: -2 no canonical institution, -1 no NIH PI id, 0 no own award record at the institution,
1 own award records name no school, 2 school from own awards, 3 the institution is one unit, 4 school on the
roster line of the meeting, 5 school on another roster line at the institution, 6 school of the application's
own award. A unit is resolved from status 2 up."""

import re

import numpy as np
import pandas as pd

WIN = 3 * 365 + 1
BASE = [
    "MED", "PH", "A&S", "ENG", "PHARM", "NURS", "DENT", "VET", "EARTH", "ALLIED", "SW", "EDU", "OPT", "OSTEO",
    "HOME", "BUS", "LAW", "NUTR",
]  # fmt: skip
BIT = {b: 1 << i for i, b in enumerate(BASE)}
ALL = (1 << len(BASE)) - 1
AWARD_TYPE = {  # ExPORTER type of school -> schools; a type that names no school is left out
    "SCHOOLS OF MEDICINE": ("MED",),
    "SCHOOL OF MEDICINE & DENTISTRY": ("MED", "DENT"),
    "SCHOOLS OF PUBLIC HEALTH": ("PH",),
    "SCHOOLS OF ARTS AND SCIENCES": ("A&S",),
    "BIOMED ENGR/COL ENGR/ENGR STA": ("ENG",),
    "SCHOOLS OF PHARMACY": ("PHARM",),
    "SCHOOLS OF NURSING": ("NURS",),
    "SCHOOLS OF DENTISTRY/ORAL HYGN": ("DENT",),
    "SCHOOLS OF VETERINARY MEDICINE": ("VET",),
    "EARTH SCIENCES/RESOURCES": ("EARTH",),
    "SCH ALLIED HEALTH PROFESSIONS": ("ALLIED",),
    "SCHOOLS OF SOCIAL WELFARE/WORK": ("SW",),
    "SCHOOLS OF EDUCATION": ("EDU",),
    "SCHOOLS OF OPTOMETRY/OPHT TECH": ("OPT",),
    "SCHOOLS OF OSTEOPATHIC MEDICINE": ("OSTEO",),
    "SCH OF HOME ECON/HUMAN ECOLOGY": ("HOME",),
    "SCH OF BUSINESS/PUBLIC ADMIN": ("BUS",),
    "SCHOOLS OF LAW OR CRIMINOLOGY": ("LAW",),
    "SCHOOLS OF NUTRITION": ("NUTR",),
}
ROSTER_RULES = [  # a school named on a roster line -> schools
    (r"SCHOOL OF MEDICINE AND PUBLIC HEALTH", ("MED", "PH")),
    (r"SCHOOL OF MEDICINE (?:AND|&) DENTISTRY", ("MED", "DENT")),
    (r"(?:SCHOOL|COLLEGE) OF PUBLIC HEALTH AND HEALTH PROFESSIONS", ("PH", "ALLIED")),
    (
        r"(?:SCHOOL|COLLEGE) OF (?:HUMAN )?MEDICINE|SCHOOL OF MED\b|SCHOOL OF MEDCINE"
        r"|MEDICAL (?:SCHOOL|COLLEGE)"
        r"|COLLEGE OF PHYSICI?ANS AND SURGEONS",
        ("MED",),
    ),
    (r"(?:SCHOOL|COLLEGE) OF (?:GLOBAL )?PUBLIC HEALTH|SCHOOL OF HYGIENE", ("PH",)),
    (r"(?:SCHOOL|COLLEGE|FACULTY) OF PHARMACY", ("PHARM",)),
    (r"(?:SCHOOL|COLLEGE) OF NURSING", ("NURS",)),
    (r"(?:SCHOOL|COLLEGE) OF DENT|DENTAL SCHOOL", ("DENT",)),
    (r"(?:SCHOOL|COLLEGE) OF VETERINARY MEDICINE", ("VET",)),
    (r"(?:SCHOOL|COLLEGE) OF (?:[A-Z]+ (?:AND [A-Z]+ )?)?ENGIN", ("ENG",)),
    (
        r"ARTS (?:AND|&) SCIENCES?"
        r"|COLLEGE OF (?:NATURAL |BIOLOGICAL |LIBERAL ARTS AND |HUMANITIES AND )?SCIENCES?\b"
        r"|SCHOOL OF (?:NATURAL |BIOLOGICAL |LIFE |MOLECULAR )?SCIENCES?\b|COLLEGE OF LETTERS"
        r"|COLLEGE OF LIBERAL ARTS",
        ("A&S",),
    ),
    (r"(?:SCHOOL|COLLEGE) OF SOCIAL (?:WORK|WELFARE)", ("SW",)),
    (r"(?:SCHOOL|COLLEGE) OF EDUCATION", ("EDU",)),
    (r"(?:SCHOOL|COLLEGE) OF OPTOMETRY", ("OPT",)),
    (r"COLLEGE OF OSTEOPATHIC MEDICINE", ("OSTEO",)),
]
ROSTER_RX = [(re.compile(p), sum(BIT[x] for x in labs)) for p, labs in ROSTER_RULES]
AWARD_MASK = {k: sum(BIT[x] for x in v) for k, v in AWARD_TYPE.items()}


def roster_mask(text: str) -> int:
    m = 0
    for rx, bits in ROSTER_RX:
        if rx.search(text):
            m |= bits
    return m


def name(m: int) -> str:
    return "+".join(b for b in BASE if m & BIT[b]) if m else ""


STATUS = {
    -2: "no canonical institution",
    -1: "no school: no NIH PI id",
    0: "no school: no own award at the institution",
    1: "no school: own awards name none",
    2: "school from own awards",
    3: "institution is one unit",
    4: "school on the roster line of the meeting",
    5: "school on another roster line at the institution",
    6: "school of the application's own award",
}


class Schools:
    """Lookups of schools. records: award records with pi_id, cid, school (the type of school) and when."""

    def __init__(self, records: pd.DataFrame) -> None:
        D = records[records["cid"] != ""].copy()
        D["m"] = D["school"].map(AWARD_MASK).fillna(0).astype(np.int64)
        D["day"] = D["when"].values.astype("datetime64[D]").astype(np.int64)
        self.records = D
        self.idx = {key: (v["day"].values, v["m"].values) for key, v in D.groupby(["pi_id", "cid"])}
        n = D[D["m"] > 0].groupby("cid")["m"]
        n = n.agg(lambda s: bin(int(np.bitwise_or.reduce(s.values))).count("1"))
        self.n_schools = n.reindex(D["cid"].unique()).fillna(0).astype(int)
        self.multi = set(self.n_schools.index[self.n_schools >= 2])
        self.rev_pis, self.rm, self.rm_any, self.lines = {}, {}, {}, {}
        self._pu, self._ru, self._rb = {}, {}, {}

    def award_school(self, pi: int, cid: str, day: int) -> tuple:
        """(status, schools, within three years): status 0 no award record at the institution, 1 records
        that name no school, 2 school found (the most frequent within three years of day, ties to the
        nearest; else the nearest in time)."""
        v = self.idx.get((pi, cid))
        if v is None:
            return 0, 0, False
        ok = v[1] > 0
        if not ok.any():
            return 1, 0, False
        m, gap = v[1][ok], np.abs(v[0][ok] - day)
        near = gap <= WIN
        if not near.any():
            return 2, int(m[np.argmin(gap)]), False
        m, gap = m[near], gap[near]
        vals, cnt = np.unique(m, return_counts=True)
        top = np.isin(m, vals[cnt == cnt.max()])
        return 2, int(m[top][np.argmin(gap[top])]), True

    def pi_unit(self, pi: int, cid: str, day: int) -> tuple:
        """(status, schools) of a PI at an institution."""
        key = (pi, cid, day)
        if key not in self._pu:
            self._pu[key] = (3, ALL) if cid not in self.multi else self.award_school(pi, cid, day)[:2]
        return self._pu[key]

    def set_rosters(self, r: pd.DataFrame, rev_pis: dict) -> None:
        """r: roster lines with agenda, person, cid, date, middle and institution (gains the column rm, the
        schools named on the line). rev_pis: the NIH PI ids of each roster person."""
        self.rev_pis = rev_pis
        r["rm"] = (r["middle"] + " | " + r["institution"]).str.upper().map(roster_mask)
        self.rm = dict(zip(zip(r["agenda"], r["person"], strict=False), r["rm"], strict=False))
        x = r[(r["rm"] > 0) & (r["cid"] != "")]
        self.rm_any = x.groupby(["person", "cid"])["rm"].agg(lambda s: int(s.mode().iloc[0])).to_dict()
        days = x["date"].values.astype("datetime64[D]").astype(np.int64)
        x = x.assign(day=days)
        self.lines = {k: (v["day"].values, v["rm"].values) for k, v in x.groupby(["person", "cid"])}

    def rev_award(self, person: str, cid: str, day: int) -> tuple:
        if person not in self.rev_pis:
            return -1, 0
        return max((self.award_school(p, cid, day)[:2] for p in self.rev_pis[person]), key=lambda x: x[0])

    def rev_unit(self, agenda: str, person: str, cid: str, day: int) -> tuple:
        """(status, schools) of a reviewer at a meeting: the roster line of the meeting, else another of the
        reviewer's roster lines at the institution, else the reviewer's own awards there."""
        key = (agenda, person, cid)
        if key not in self._ru:
            if not cid:
                res = (-2, 0)
            elif cid not in self.multi:
                res = (3, ALL)
            elif self.rm.get((agenda, person), 0):
                res = (4, self.rm[(agenda, person)])
            elif (person, cid) in self.rm_any:
                res = (5, self.rm_any[(person, cid)])
            else:
                res = self.rev_award(person, cid, day)
            self._ru[key] = res
        return self._ru[key]

    def rev_unit_before(self, person: str, cid: str, day: int) -> tuple:
        """(status, schools) of a roster person at an institution from the same sources for everyone: the
        school most often named on the person's roster lines there up to day (status 5), else the person's
        own awards there. For reviewers who are compared with reviewers absent from the meeting."""
        key = (person, cid, day)
        if key not in self._rb:
            if not cid:
                res = (-2, 0)
            elif cid not in self.multi:
                res = (3, ALL)
            else:
                v = self.lines.get((person, cid))
                m = v[1][v[0] <= day] if v is not None else np.array([], dtype=np.int64)
                if len(m):
                    vals, cnt = np.unique(m, return_counts=True)
                    res = (5, int(vals[np.argmax(cnt)]))
                else:
                    res = self.rev_award(person, cid, day)
            self._rb[key] = res
        return self._rb[key]


def components(masks: set) -> list:
    """Schools that share a part are one unit: the masks merged into disjoint groups."""
    parts = []
    for m in sorted(masks):
        hit = [g for g in parts if g & m]
        parts = [g for g in parts if not g & m] + [int(np.bitwise_or.reduce([m, *hit]))]
    return parts
