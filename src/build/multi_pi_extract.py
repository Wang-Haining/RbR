"""Slim tables for co-PI ties at full scale (multi-PI NIH awards and the full PI-to-OpenAlex links).

    uv run python -I src/build/multi_pi_extract.py

Each award record keeps its own PI list and the start of its own budget period, so a PI added at a renewal or
in a later year counts only from that record's budget start, not from the original project start.

Inputs: the RePORTER awards table (REPORTER_AWARDS) and the PI-to-OpenAlex links (REPORTER_PI_LINKS).
Outputs in in/: multi_pi.parquet and pi_links_all.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, REPORTER_AWARDS, REPORTER_PI_LINKS  # noqa: E402

aw = pd.read_parquet(
    REPORTER_AWARDS, columns=["project_num", "core", "start", "budget_start", "end", "all_pi_ids", "n_pis"]
)
m = aw[aw["n_pis"].fillna(1) > 1].copy()
m["all_pi_ids"] = m["all_pi_ids"].map(lambda v: [int(x) for x in v if x is not None and not pd.isna(x)])
m = m.drop_duplicates("project_num")[["project_num", "core", "start", "budget_start", "end", "all_pi_ids"]]
m.to_parquet(IN / "multi_pi.parquet", index=False)
lk = pd.read_parquet(REPORTER_PI_LINKS)
lk["oa_id"] = lk["oa_id"].astype(str).str.replace("https://openalex.org/", "", regex=False)
lk[["pi_id", "oa_id"]].drop_duplicates().to_csv(IN / "pi_links_all.csv", index=False)
print(
    "multi-PI awards",
    len(m),
    "| budget start missing",
    int(m["budget_start"].isna().sum()),
    "| links",
    len(lk),
)
