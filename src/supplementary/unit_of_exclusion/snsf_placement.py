"""SNSF: how well people are placed at institutes and universities. Counts only. Writes
results/supplementary/unit_of_exclusion/snsf_placement.csv.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_placement.py

Reads work_snsf/out/{members.csv, person_units.parquet, unit_merges_sample.csv} and the SNSF tables, as src/snsf_units.py leaves them."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "supplementary" / "unit_of_exclusion"
sys.path[:0] = [str(ROOT / "src")]
from snsf_units import DISC, OUT, nested, read_tables, unit_key  # noqa: E402

CLASS = re.compile(r"unassignable|companies|other |non-profit|not assigned|foreign", re.I)
g, p = read_tables()
A = g[(g["FundingInstrumentPublished"] == "Project funding") & g["MainDiscipline_Level1"].isin(DISC)]
A = A[A["CallEndDate"].notna() & (A["t"] >= 2015) & (A["t"] < 2024.85)].copy()
A["unit"] = [unit_key(a, b) for a, b in zip(A["ResearchInstitution"], A["Institute"], strict=True)]
m = pd.read_csv(OUT / "members.csv")
for c in ("unit", "univ", "record_unit"):
    m[c] = m[c].fillna("")
rec = p.drop_duplicates("PersonNumber").set_index("PersonNumber")
m["record_univ"] = m["PersonNumber"].map(rec["ResearchInstitution"]).fillna("")
dated = m[(m["source"] == "own grant near the date") & (m["record_unit"] != "")]
pu = pd.read_parquet(OUT / "person_units.parquet")
pu = pu[(pu["t"] >= 2015) & (pu["t"] < 2024.85)]
co = pu[pu["role"] == "co-applicant"]
raw = (
    pd.concat([g[["ResearchInstitution", "Institute"]], p[["ResearchInstitution", "Institute"]]])
    .dropna(subset=["Institute"])
    .drop_duplicates()
)
raw["unit"] = [unit_key(a, b) for a, b in zip(raw["ResearchInstitution"], raw["Institute"], strict=True)]
raw["plain"] = raw["ResearchInstitution"].fillna("") + "|" + raw["Institute"].str.strip()
s = raw.groupby("unit")["plain"].nunique()
used = m["unit"].replace("", np.nan).dropna()
rows = [
    ("applications with a call deadline 2015-01 to 2024-10", len(A), None),
    ("   institute on the grant record", int((A["unit"] != "").sum()), len(A)),
    ("   research institution on the grant record", int(A["ResearchInstitution"].notna().sum()), len(A)),
    (
        "      a class, not one institution (treated as unknown at the university level)",
        int(A["ResearchInstitution"].fillna("").map(lambda x: bool(CLASS.search(x))).sum()),
        len(A),
    ),
    ("   distinct institutes", A["unit"].nunique(), None),
    ("   distinct research institutions", A["ResearchInstitution"].nunique(), None),
    ("member-division rows", len(m), None),
    ("   with an institute", int((m["unit"] != "").sum()), len(m)),
    ("   with a research institution", int((m["univ"] != "").sum()), len(m)),
    ("      a class, not one institution", int(m["univ"].map(lambda x: bool(CLASS.search(x))).sum()), len(m)),
    (
        "   placed by a grant within five years of the term's midpoint",
        int((m["source"] == "own grant near the date").sum()),
        len(m),
    ),
    (
        "   placed by the most recent workplace",
        int(m["source"].str.startswith("person record").sum()),
        len(m),
    ),
    ("members with a dated placement and a workplace on record", len(dated), None),
    ("   same institute", int((dated["unit"] == dated["record_unit"]).sum()), len(dated)),
    (
        "   same or nested institute",
        int(sum(nested(a, b) for a, b in zip(dated["unit"], dated["record_unit"], strict=True))),
        len(dated),
    ),
    ("   same research institution", int((dated["univ"] == dated["record_univ"]).sum()), len(dated)),
    ("institutes that hold a member", used.nunique(), None),
    ("   members per institute, largest", int(used.value_counts().max()), None),
    ("research institutions that hold a member", m["univ"].replace("", np.nan).nunique(), None),
    (
        "   members per research institution, largest",
        int(m["univ"].replace("", np.nan).value_counts().max()),
        None,
    ),
    ("co-applicants on these applications", len(co), None),
    ("   with an institute", int((co["unit"].fillna("") != "").sum()), len(co)),
    ("institute spellings in the open data", raw["plain"].nunique(), None),
    ("   institutes after matching", raw["unit"].nunique(), None),
    ("   institutes that join several spellings", int((s > 1).sum()), None),
]
R = pd.DataFrame(rows, columns=["what", "n", "of"])
R["%"] = 100 * R["n"] / R["of"]
R.to_csv(RES / "snsf_placement.csv", index=False)
pd.set_option("display.max_colwidth", 110)
print(R.round(1).to_string(index=False))
