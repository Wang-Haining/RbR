"""Departments of contact PIs, from the ExPORTER project files.

    EXPORTER=/path/to/exporter/projects uv run python -I src/dept_base.py

Each ExPORTER project record carries the department of the awardee organization (ORG_DEPT, a standardized
combining name) and the type of school (ED_INST_TYPE). Both describe the contact PI's unit. One row per record
that is not a subproject: contact PI, fiscal year, date, canonical institution (exporter_names.py), department and
school. A blank department or the value NONE is kept as missing. Output: out/dept_rule/pi_dept.parquet."""

import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from exporter_names import institution  # noqa: E402
from paths import OUT  # noqa: E402

SRC = Path(os.environ["EXPORTER"])
OD = OUT / "dept_rule"
OD.mkdir(parents=True, exist_ok=True)
COLS = [
    "FY",
    "ACTIVITY",
    "AWARD_NOTICE_DATE",
    "ED_INST_TYPE",
    "ORG_DEPT",
    "ORG_NAME",
    "ORG_STATE",
    "PI_IDS",
    "SUBPROJECT_ID",
]


def contact(s: str) -> str:
    parts = [p.strip() for p in str(s).split(";") if p.strip()]
    hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
    return hit[0].split()[0] if hit else ""


out = []
for f in sorted(SRC.glob("projects_*.zip")):
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), usecols=COLS, dtype=str, encoding="latin-1")
    d = d[d["SUBPROJECT_ID"].isna()]
    d["pi_id"] = pd.to_numeric(d["PI_IDS"].map(contact), errors="coerce")
    d = d.dropna(subset=["pi_id"])
    key = (d["ORG_NAME"].fillna("") + ", " + d["ORG_STATE"].fillna("")).str.strip(", ")
    d["cid"] = key.map(institution)
    d["fy"] = d["FY"].astype(int)
    d["when"] = pd.to_datetime(d["AWARD_NOTICE_DATE"], errors="coerce").fillna(
        pd.to_datetime((d["fy"] - 1).astype(str) + "-10-01")
    )
    dept = d["ORG_DEPT"].str.strip().str.upper()
    d["dept"] = dept.where(dept.notna() & (dept != "") & (dept != "NONE"))
    d["school"] = d["ED_INST_TYPE"].str.strip().str.upper()
    out.append(d[["pi_id", "fy", "when", "cid", "dept", "school", "ACTIVITY"]])
    print(f.name, len(d), f"department {d['dept'].notna().mean():.3f}", flush=True)
D = pd.concat(out, ignore_index=True).rename(columns={"ACTIVITY": "activity"})
D["pi_id"] = D["pi_id"].astype("int64")
D.to_parquet(OD / "pi_dept.parquet", index=False)
print(
    f"records {len(D)} | on a canonical institution {(D['cid'] != '').mean():.3f} | with a department "
    f"{D['dept'].notna().mean():.3f} | contact PIs {D['pi_id'].nunique()}"
)
