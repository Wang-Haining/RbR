"""Compact table of the ExPORTER project files, fiscal years 2010 to 2024: one row per record with the fields the funding measures need.

EXPORTER=/path/to/exporter uv run python -I src/supplementary/seats_and_sections/cluster/c2_exporter.py"""

# ruff: noqa: E401, I001

import os, zipfile, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from exporter_names import institution
from paths import OUT

SRC = Path(os.environ["EXPORTER"])
WANT = [
    "APPLICATION_ID",
    "ACTIVITY",
    "ADMINISTERING_IC",
    "APPLICATION_TYPE",
    "AWARD_NOTICE_DATE",
    "BUDGET_START",
    "CORE_PROJECT_NUM",
    "ED_INST_TYPE",
    "FUNDING_MECHANISM",
    "FY",
    "ORG_NAME",
    "ORG_STATE",
    "PI_IDS",
    "PROJECT_START",
    "STUDY_SECTION",
    "SUBPROJECT_ID",
    "SUPPORT_YEAR",
    "DIRECT_COST_AMT",
    "INDIRECT_COST_AMT",
    "TOTAL_COST",
    "TOTAL_COST_SUB_PROJECT",
]


def one(f):
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), dtype=str, encoding="latin-1", usecols=lambda c: c in WANT)
    key = (d["ORG_NAME"].fillna("") + ", " + d["ORG_STATE"].fillna("")).str.strip(", ")
    d["cid"] = key.map(institution)
    ids = d["PI_IDS"].fillna("")
    d["pi_ids"] = [
        [int(p.split()[0]) for p in s.split(";") if p.strip() and p.split()[0].isdigit()] for s in ids
    ]

    def contact(s):
        parts = [p.strip() for p in s.split(";") if p.strip()]
        hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
        v = hit[0].split()[0] if hit else ""
        return int(v) if v.isdigit() else -1

    d["pi_id"] = ids.map(contact)
    for c in ("DIRECT_COST_AMT", "INDIRECT_COST_AMT", "TOTAL_COST", "TOTAL_COST_SUB_PROJECT"):
        d[c.lower()] = pd.to_numeric(d[c], errors="coerce") if c in d else float("nan")
    d["fy"] = d["FY"].astype(int)
    d["when"] = pd.to_datetime(d["AWARD_NOTICE_DATE"], errors="coerce")
    o = d[
        ["fy", "cid", "pi_id", "pi_ids", "when", "total_cost", "total_cost_sub_project", "direct_cost_amt"]
    ].copy()
    for a, b in (
        ("ACTIVITY", "activity"),
        ("APPLICATION_TYPE", "type"),
        ("CORE_PROJECT_NUM", "core"),
        ("STUDY_SECTION", "srg"),
        ("SUPPORT_YEAR", "support_year"),
        ("FUNDING_MECHANISM", "mechanism"),
        ("ADMINISTERING_IC", "ic"),
        ("ED_INST_TYPE", "school"),
    ):
        o[b] = d[a].str.strip() if a in d else None
    o["sub"] = d["SUBPROJECT_ID"].notna()
    return (
        o,
        f"{Path(f).name} rows {len(o)} subprojects {int(o['sub'].sum())} | main records with a total cost {o.loc[~o['sub'], 'total_cost'].notna().mean():.3f} | at an institution {(o.loc[~o['sub'], 'cid'] != '').mean():.3f} | with a section {o.loc[~o['sub'], 'srg'].notna().mean():.3f}",
    )


if __name__ == "__main__":
    fs = sorted(SRC.glob("projects_*.zip"))
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(one, fs))
    for _, s in R:
        print(s, flush=True)
    D = pd.concat([x for x, _ in R], ignore_index=True)
    D.to_parquet(OUT / "supplementary" / "seats_and_sections" / "tables" / "exporter.parquet", index=False)
    print(len(D))
