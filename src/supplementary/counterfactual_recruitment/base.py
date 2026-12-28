"""Folders and input files of the paired counterfactual recruitment comparison, named once.

The scripts of this folder use the default work folder (work/ under the repository root): COI_WORK is not read.

EXPORTER        folder with the 15 ExPORTER project files of fiscal years 2010 to 2024 (data/sources.csv) and no other projects_*.zip
EXPORTER_ADDED  folder with the two ExPORTER project files of fiscal years 2009 and 2025 (README.md of this folder)
OPENALEX        root of the OpenAlex snapshot, as in src/paths.py"""

import hashlib
import os
from pathlib import Path

import pandas as pd

HERE = str(Path(__file__).resolve().parent)
F = str(Path(__file__).resolve().parents[3])  # the repository: F/src holds the scripts, F/work the tables
W = f"{F}/work"
T = f"{W}/out/supplementary/counterfactual_recruitment"  # everything this folder writes; application-level tables stay here
E = f"{W}/out/dept_rule/pi_dept.parquet"  # the school table of src/dept_base.py
E_ROWS = "c0fef2a15b7e7006d69ddf01884b720fad8e1ce1e3c0f444242da08a56e5e185"  # SHA-256 of its rows as text (school_rows): the table behind the comparable sets of the paper
OPENALEX = os.environ.get("OPENALEX", "")
EXPORTER = os.environ.get("EXPORTER", "")
EXPORTER_ADDED = os.environ.get("EXPORTER_ADDED", "")


def school_rows(path=E):
    """SHA-256 of the rows of a school table. The bytes of a parquet file depend on the version of the library that writes it, the rows do not."""
    return hashlib.sha256(pd.read_parquet(path)[["pi_id", "fy", "cid", "when", "school"]].to_csv(index=False).encode()).hexdigest()
