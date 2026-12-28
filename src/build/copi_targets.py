"""One row per co-PI appearance to look up in OpenAlex works (unknown appearances plus the 300-case known
check).

    uv run python -I src/build/copi_targets.py [known]

award_key is the institute code and serial number of the application's own grant (e.g. AB123456); contact_aids
are the contact PI's linked OpenAlex authors (any link: they were matched on the contact PI's own
organization). Writes in/copi_targets.parquet."""

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT  # noqa: E402


def norm(s: str) -> list:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s).split()


gap = pd.read_parquet(OUT / "copi_gap.parquet")
KNOWN = sys.argv[1:] == ["known"]  # every appearance that already has an institution, for the re-check
unk = gap[gap["cat"] != "known"]
known = gap[gap["cat"] == "known"].sample(300, random_state=7)
T = (
    gap[gap["cat"] == "known"].assign(check=True)
    if KNOWN
    else pd.concat([unk.assign(check=False), known.assign(check=True)])
)
links = pd.read_csv(IN / "pi_oa.csv", dtype={"oa_id": str}).groupby("pi_id")["oa_id"].agg(list)
rows = []
for t in T.itertuples():
    first, last = (str(t.copi_name).split("|") + [""])[:2]
    f, ln = norm(first), norm(last)
    m = re.search(r"([A-Z]{2}\d{6})", t.project_num[4:] if t.project_num[0].isdigit() else t.project_num)
    if not f or not ln or not m:
        continue
    rows.append(
        {
            "tkey": f"{t.copi_id}|{pd.Timestamp(t.due):%Y-%m-%d}",
            "project_num": t.project_num,
            "copi_id": int(t.copi_id),
            "award_key": m.group(1),
            "l1": ln[-1],
            "l2": ln[0],
            "fi": f[0][0],
            "y_due": pd.Timestamp(t.due).year,
            "contact_aids": ["https://openalex.org/" + a for a in links.get(t.contact_pi, [])],
            "check": t.check,
        }
    )
R = pd.DataFrame(rows)
R.to_parquet(IN / ("copi_targets_known.parquet" if KNOWN else "copi_targets.parquet"), index=False)
print(
    len(R),
    "targets |",
    R["tkey"].nunique(),
    "cases | with contact OA author",
    (R["contact_aids"].str.len() > 0).mean().round(3),
    "| award keys",
    R["award_key"].nunique(),
)
print(R.head(3).to_string())
