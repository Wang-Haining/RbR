"""Organization names that the ExPORTER project files spell differently from in/canon.json.

    EXPORTER=/path/to/exporter uv run python -I src/build/exporter_alias.py

in/canon.json takes its organization names from the RePORTER award table (in/pi_org.parquet). An ExPORTER name
that is not in it is read as a listed institution when the awards recorded under that name in both sources
(same contact PI, notice date and activity code) carry that one institution in the RePORTER table: at least 20
such awards, and at least 90% of the awards of that name found in both sources. Subprojects are left out, and an
award without a notice date is dated at the start of its fiscal year in both sources. A name with fewer than
20 awards in both sources is not judged.

Writes in/exporter_alias.json (name to institution; read by exporter_names.py) and
out/exporter_alias/names.csv, one row per name with an award in both sources at a listed institution."""

import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, OUT  # noqa: E402

SRC = Path(os.environ["EXPORTER"])
MIN_AWARDS, MIN_SHARE = 20, 0.9
COLS = ["FY", "ACTIVITY", "AWARD_NOTICE_DATE", "ORG_NAME", "ORG_STATE", "PI_IDS", "SUBPROJECT_ID"]
CANON = json.loads((IN / "canon.json").read_text())


def contact(s: str) -> int:
    parts = [p.strip() for p in s.split(";") if p.strip()]
    hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
    v = hit[0].split()[0] if hit else ""
    return int(v) if v.isdigit() else -1


def fiscal_year_start(fy: pd.Series) -> pd.Series:
    return pd.to_datetime((fy.astype(int) - 1).astype(str) + "-10-01")


out, counts = [], []
for f in sorted(SRC.glob("projects_*.zip")):
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), usecols=COLS, dtype=str, encoding="latin-1")
    d = d[d["SUBPROJECT_ID"].isna()]
    key = (d["ORG_NAME"].fillna("") + ", " + d["ORG_STATE"].fillna("")).str.strip(", ")
    d = d.assign(key=key, pi_id=d["PI_IDS"].fillna("").map(contact))
    d = d[~d["key"].map(lambda k: "A:" + k in CANON)]
    counts.append(d["key"].value_counts())
    d = d[d["pi_id"] >= 0]
    when = pd.to_datetime(d["AWARD_NOTICE_DATE"], errors="coerce").fillna(fiscal_year_start(d["FY"]))
    out.append(
        pd.DataFrame(
            {
                "pi_id": d["pi_id"].astype("int64").to_numpy(),
                "when": when.to_numpy().astype("datetime64[ns]"),
                "activity": d["ACTIVITY"].str.strip().fillna("").astype(str).to_numpy(),
                "key": d["key"].to_numpy(),
            }
        )
    )
    print(f.name, len(d), flush=True)
X = pd.concat(out, ignore_index=True).drop_duplicates()
records = pd.concat(counts).groupby(level=0).sum()

po = pd.read_parquet(IN / "pi_org.parquet", columns=["pi_id", "fy", "notice", "activity", "org", "org_state"])
name = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
P = pd.DataFrame(
    {
        "pi_id": po["pi_id"].astype("int64").to_numpy(),
        "when": pd.to_datetime(po["notice"], errors="coerce")
        .fillna(fiscal_year_start(po["fy"]))
        .to_numpy()
        .astype("datetime64[ns]"),
        "activity": po["activity"].astype(str).to_numpy(),
        "reporter_name": name.to_numpy(),
    }
)
P["cid"] = P["reporter_name"].map(lambda k: CANON.get("A:" + k, ""))
both = X.merge(P.drop_duplicates(), on=["pi_id", "when", "activity"])

listed_as = {}
for k, c in CANON.items():
    if k.startswith("A:"):
        listed_as.setdefault(c, []).append(k[2:])
alias, rows = {}, []
for key, g in both.groupby("key", sort=True):
    at = g.loc[g["cid"] != "", "cid"].value_counts()
    if not len(at):
        continue
    cid, n = str(at.index[0]), int(at.iloc[0])
    ok = n >= MIN_AWARDS and n / len(g) >= MIN_SHARE
    if ok:
        alias[key] = cid
    rows.append(
        {
            "exporter_name": key,
            "reporter_name": "; ".join(sorted(listed_as[cid])),
            "awards_in_both": len(g),
            "at_that_institution": n,
            "share": round(n / len(g), 4),
            "read_as_listed": ok,
            "records_without_subprojects": int(records.get(key, 0)),
        }
    )
T = pd.DataFrame(rows).sort_values(["read_as_listed", "awards_in_both"], ascending=[False, False])
(OUT / "exporter_alias").mkdir(parents=True, exist_ok=True)
T.to_csv(OUT / "exporter_alias" / "names.csv", index=False)
(IN / "exporter_alias.json").write_text(json.dumps(alias, indent=1, sort_keys=True) + "\n")
print(T.to_string(index=False))
print(f"names read as a listed institution: {len(alias)} of {len(T)} with an award in both sources")
