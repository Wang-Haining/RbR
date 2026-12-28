"""How the funded competing R01/R37 awards of FY2014-2026 split by review group type (standing section in the
rosters, special emphasis panel, other).

    uv run python -I src/build/sep_share.py

Inputs: the RePORTER awards table (REPORTER_AWARDS) and in/meetings.csv (assemble.py).
Output: in/sep_share.txt, also printed.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, REPORTER_AWARDS  # noqa: E402

a = pd.read_parquet(REPORTER_AWARDS, columns=["project_num", "activity", "award_type", "fy", "srg"])
a = a[
    a["activity"].isin(["R01", "R37"])
    & a["award_type"].astype(str).isin(["1", "2"])
    & a["fy"].between(2014, 2026)
].drop_duplicates("project_num")
a["srg_key"] = a["srg"].fillna("").str.replace(r"\s+", "", regex=True)
codes = set(pd.read_csv(IN / "meetings.csv", usecols=["code"])["code"])
a["kind"] = "other"
a.loc[a["srg_key"].str.startswith("Z"), "kind"] = "special emphasis panel (Z code)"
a.loc[a["srg_key"].isin(codes), "kind"] = "standing section in rosters"
a.loc[a["srg_key"] == "", "kind"] = "missing"
c = a["kind"].value_counts()
out = [f"awards {len(a)}"] + [f"{k}: {v} ({100 * v / len(a):.1f}%)" for k, v in c.items()]
top_other = a.loc[a["kind"] == "other", "srg_key"].value_counts().head(15)
out.append("largest other codes: " + ", ".join(f"{k} {v}" for k, v in top_other.items()))
(IN / "sep_share.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
