"""Where each NIH PI works, by fiscal year, from every RePORTER award where the PI is the contact PI.

    uv run python -I src/build/pi_org_extract.py

Input: the RePORTER awards table (REPORTER_AWARDS). Writes in/pi_org.parquet, one row per award with a contact PI
and an organization (pi_id, fy, org, org_state, activity, srg, project_num and the PIs named on the award).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, REPORTER_AWARDS  # noqa: E402

aw = pd.read_parquet(
    REPORTER_AWARDS,
    columns=[
        "project_num",
        "activity",
        "award_type",
        "fy",
        "notice",
        "org",
        "org_state",
        "pi_id",
        "pi_first",
        "pi_last",
        "srg",
        "n_pis",
        "all_pi_ids",
    ],
)
aw = aw.drop_duplicates("project_num")
print("awards", len(aw), "| fy", aw["fy"].min(), "to", aw["fy"].max())
print(aw["activity"].value_counts().head(15).to_dict())
print(aw["award_type"].value_counts().head(8).to_dict())
po = aw[
    [
        "pi_id",
        "pi_first",
        "pi_last",
        "fy",
        "notice",
        "org",
        "org_state",
        "activity",
        "award_type",
        "srg",
        "project_num",
        "n_pis",
        "all_pi_ids",
    ]
].dropna(subset=["pi_id", "org"])
po.to_parquet(IN / "pi_org.parquet", index=False)
keys = set((po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", "))
print("pi rows", len(po), "| pis", po["pi_id"].nunique(), "| org keys", len(keys))
