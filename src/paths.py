"""Directories and external locations used by the scripts. This is the only module that knows where files
live.

COI_WORK and COI_WORK_BBSRC move the person-level working tables; OPENALEX is the root of a local OpenAlex
snapshot (the folder that holds data/parquet/works and data/parquet/authors); REPORTER_AWARDS is the RePORTER
awards table (a parquet file) that assemble.py, committee_list.py, sep_share.py, multi_pi_extract.py,
pi_org_extract.py and rcdc_fetch.py read; REPORTER_PI_LINKS is the parquet file that links RePORTER PI profile
ids to OpenAlex author ids (columns pi_id, oa_id), read by assemble.py and multi_pi_extract.py.
REVIEW_PUBLIC is the folder with the three public review files that src/exclusion reads:
gallo2016/gallo2016_S1.csv, erosheva_nih/NIH-public-data_Erosheva-et-al.csv and
norway/grant_peer_review_241026.csv.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("COI_WORK", ROOT / "work"))
IN = WORK / "in"
OUT = WORK / "out"
OUT_PAST = OUT / "open"  # runs with USE_PAST=1: the test for use with former members as the comparison
EMB = WORK / "emb"
TMP = WORK / "tmp"
WORK_BBSRC = Path(os.environ.get("COI_WORK_BBSRC", ROOT / "work_bbsrc"))
IN_BBSRC = WORK_BBSRC / "in"
OUT_BBSRC = WORK_BBSRC / "out"
TMP_BBSRC = WORK_BBSRC / "tmp"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
OPENALEX = os.environ.get("OPENALEX", "")
REPORTER_AWARDS = os.environ.get("REPORTER_AWARDS", "")
REPORTER_PI_LINKS = os.environ.get("REPORTER_PI_LINKS", "")
REVIEW_PUBLIC = os.environ.get("REVIEW_PUBLIC", "")
