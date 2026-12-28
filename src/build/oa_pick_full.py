"""Choose OpenAlex author ids for each reviewer from the name candidates, using the roster's institution text.

    uv run python -I src/build/oa_pick_full.py

Rule: full first name or an initial; an affiliation whose distinctive words all appear in the
roster text, in years that overlap the reviewer's roster years; keep the best id, plus up to two more with the
full first name and at least 10 works.
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT  # noqa: E402

STOP = set(
    [
        "UNIVERSITY",
        "OF",
        "THE",
        "AT",
        "AND",
        "FOR",
        "IN",
        "SCHOOL",
        "MEDICINE",
        "MEDICAL",
        "COLLEGE",
        "CENTER",
        "CENTRE",
        "HOSPITAL",
        "INSTITUTE",
        "HEALTH",
        "SCIENCE",
        "SCIENCES",
        "SYSTEM",
        "CAMPUS",
        "RESEARCH",
        "DEPARTMENT",
        "DIVISION",
        "DE",
        "LA",
        "INC",
        "FOUNDATION",
        "CLINIC",
    ]
)


def toks(s: str) -> frozenset:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().upper()
    return frozenset(t for t in re.sub(r"[^A-Z ]", " ", s).split() if t not in STOP and len(t) > 1)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' -]", " ", s)).strip()


rv = pd.read_csv(f"{IN}/reviewers.csv", dtype=str).fillna("")
rv["rt"] = rv["roster_text"].map(toks)
rv["y0"], rv["y1"] = rv["y0"].astype(int), rv["y1"].astype(int)
info = rv.set_index("person")[["first_norm", "rt", "y0", "y1"]].to_dict("index")
c = pd.read_parquet(f"{OUT}/reviewer_candidates.parquet")
tok_cache: dict = {}
rows = []
for person, aid, dn, orcid, wc, insts, y0s, y1s in zip(
    c["person"],
    c["author_id"],
    c["display_name"],
    c["orcid"],
    c["works_count"],
    c["insts"],
    c["y0s"],
    c["y1s"],
    strict=False,
):
    r = info.get(person)
    if r is None:
        continue
    first = norm(dn).split(" ")[0] if dn else ""
    full = first == r["first_norm"]
    best_tok, hit = 0, False
    for name, a0, a1 in zip(
        insts if insts is not None else [],
        y0s if y0s is not None else [],
        y1s if y1s is not None else [],
        strict=False,
    ):
        if not name:
            continue
        t = tok_cache.get(name)
        if t is None:
            t = tok_cache[name] = toks(name)
        if t and t <= r["rt"] and (a1 or 0) >= r["y0"] - 4 and (a0 or 9999) <= r["y1"] + 1:
            hit = True
            best_tok = max(best_tok, len(t))
    if hit:
        rows.append((person, aid, dn, orcid, int(wc or 0), full, best_tok))
a = pd.DataFrame(
    rows, columns=["person", "author_id", "display_name", "orcid", "works_count", "first_full", "best_tok"]
)
a["score"] = (
    2 * a["first_full"].astype(int) + 0.2 * a["best_tok"] + np.log10(a["works_count"].clip(lower=1)) / 10
)
a = a.sort_values(["person", "score"], ascending=[True, False])
a["rank"] = a.groupby("person").cumcount() + 1
top = a[(a["rank"] == 1) | ((a["rank"] <= 3) & a["first_full"] & (a["works_count"] >= 10))].copy()
top = top.merge(rv[["person", "ever_standing", "n_meet", "codes"]], on="person")
top.to_csv(f"{OUT}/reviewer_match.csv", index=False)
m = top[top["rank"] == 1]
s = [
    f"reviewers {len(rv)} | with a candidate {c['person'].nunique()} | matched {m['person'].nunique()} "
    f"({100 * m['person'].nunique() / len(rv):.1f}%)",
    f"standing matched {int((m['ever_standing'] == '1').sum())} of {int((rv['ever_standing'] == '1').sum())}",
    f"matched with full first name {int(m['first_full'].sum())} | ids kept {len(top)} | median works "
    f"{m['works_count'].median()}",
    f"candidates passing per reviewer: median {a.groupby('person').size().median()} max "
    f"{a.groupby('person').size().max()}",
]
with open(f"{OUT}/oa_pick_summary.txt", "w") as fh:
    fh.write("\n".join(s) + "\n")
