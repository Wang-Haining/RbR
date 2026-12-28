"""List the review committees that reviewed funded competing R01/R37 awards, FY2014-2026, and match them to
committee numbers.

    uv run python -I src/build/committee_list.py

Inputs: the RePORTER awards table (REPORTER_AWARDS) and committees_*.csv in tmp/ (columns cid, code, name).
Outputs in tmp/: committee_list.csv (cid, code, key, name, r01) and committee_list_summary.txt.
"""

import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPORTER_AWARDS, TMP  # noqa: E402

TMP.mkdir(parents=True, exist_ok=True)
a = pd.read_parquet(REPORTER_AWARDS, columns=["core", "activity", "award_type", "fy", "srg"])
a = a[
    a["activity"].isin(["R01", "R37"])
    & a["award_type"].astype(str).isin(["1", "2"])
    & a["fy"].between(2014, 2026)
]
cnt = a.drop_duplicates("core")["srg"].fillna("").str.replace(r"\s+", "", regex=True).value_counts()
c = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(str(TMP / "committees_*.csv")))])
c["key"] = c["code"].fillna("").str.replace(r"\s+", "", regex=True)
c = c[c["key"] != ""]
sep = cnt.index.str.match(
    r"^Z[A-Z]{2}\d"
)  # special emphasis panels (e.g. ZRG1): RePORTER gives no meeting-level id
m = c[c["key"].isin(cnt.index[~sep])].copy()
m["r01"] = m["key"].map(cnt)
m = m.sort_values("r01", ascending=False)
m[["cid", "code", "key", "name", "r01"]].to_csv(TMP / "committee_list.csv", index=False)
covered = cnt[cnt.index.isin(m["key"])].sum()
with open(TMP / "committee_list_summary.txt", "w") as f:
    f.write(
        f"funded competing R01/R37 FY2014-2026: {int(cnt.sum())} | "
        f"in special emphasis panels: {int(cnt[sep].sum())} | "
        f"in matched standing committees: {int(covered)}\n"
    )
    f.write(
        f"standing codes with awards: {int((~sep).sum())} | matched codes: {m['key'].nunique()} | "
        f"committee numbers: {len(m)}\n"
    )
    un = cnt[~sep & ~cnt.index.isin(m["key"])]
    f.write("largest unmatched codes: " + ", ".join(f"{k}:{v}" for k, v in un.head(25).items()) + "\n")
    f.write(
        "codes with several committee numbers: "
        + ", ".join(f"{k}:{v}" for k, v in m["key"].value_counts()[lambda s: s > 1].head(20).items())
        + "\n"
    )
