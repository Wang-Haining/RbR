"""Assemble the full roster table, the meeting table, the reviewer list, and the award and PI extracts.

    uv run python -I src/build/assemble.py

Inputs: tmp/rosters_shard*.csv (fetch_shard.py), the RePORTER awards table (REPORTER_AWARDS) and the
PI-to-OpenAlex links (REPORTER_PI_LINKS).
Outputs in in/: rosters.csv, meetings.csv, reviewers.csv, inst_strings.txt, awards.parquet, pi_oa.csv,
org_strings.txt and assemble_summary.txt.
"""

import glob
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, REPORTER_AWARDS, REPORTER_PI_LINKS, TMP  # noqa: E402

IN.mkdir(parents=True, exist_ok=True)

log = []


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' -]", " ", s)).strip()


r = pd.concat(
    [pd.read_csv(f, dtype=str) for f in sorted(glob.glob(str(TMP / "rosters_shard*.csv")))], ignore_index=True
).fillna("")
log.append(
    f"roster rows {len(r)} | committees {r['cid'].nunique()} | codes {r['code'].nunique()} | "
    f"meeting pages {r['agenda'].nunique()}"
)
r = r[r["section"].isin(["CHAIRPERSON", "MEMBERS", "MAIL REVIEWER"])].copy()
r["date"] = pd.to_datetime(r["start"], format="%m/%d/%y", errors="coerce")
r = r.dropna(subset=["date"])
r["temp"] = r["mark"] != ""
r["first_full"] = r["first"].str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
r["person"] = r["last"].str.upper().str.strip() + "|" + r["first_full"]

# one meeting = one agenda; the same meeting can be listed under several committee numbers of one code
sig = r.groupby("agenda").agg(
    code=("code", "first"),
    date=("date", "first"),
    n=("person", "size"),
    people=("person", lambda s: "|".join(sorted(set(s)))),
)
sig = sig.reset_index().sort_values(["code", "date", "n"], ascending=[True, True, False])
dup_same = sig.duplicated(["code", "date", "people"])
sig = sig[~dup_same]
mo, yr = sig["date"].dt.month, sig["date"].dt.year
sig["cyc"] = np.select([mo.between(5, 8), mo.between(9, 12)], [2, 6], default=10)
sig["cyc_year"] = np.where(mo.between(1, 4), yr - 1, yr)
per_cycle = sig.groupby(["code", "cyc", "cyc_year"])["agenda"].transform("size")
sig["ambiguous"] = per_cycle > 1
sig[["agenda", "code", "date", "n", "cyc", "cyc_year", "ambiguous"]].to_csv(IN / "meetings.csv", index=False)
log.append(
    f"distinct meetings {len(sig)} (duplicate listings removed {int(dup_same.sum())}) | "
    "cycles with more than one distinct meeting: "
    f"{int(sig['ambiguous'].sum())} meetings in "
    f"{sig[sig['ambiguous']][['code', 'cyc', 'cyc_year']].drop_duplicates().shape[0]} code-cycles"
)
r = r[r["agenda"].isin(sig["agenda"])]
r.drop(columns=["first_full"]).to_csv(IN / "rosters.csv", index=False)

inst = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
u = sorted(set(inst))
(IN / "inst_strings.txt").write_text("\n".join(u) + "\n")
r["text"] = (r["middle"] + " | " + r["institution"]).str.upper()
g = (
    r.groupby("person")
    .agg(
        last=("last", "first"),
        first=("first", "first"),
        roster_text=("text", lambda s: " || ".join(sorted(set(s)))),
        y0=("date", lambda s: s.min().year),
        y1=("date", lambda s: s.max().year),
        n_meet=("agenda", "nunique"),
        ever_standing=("mark", lambda s: int((s == "").any())),
        codes=("code", lambda s: "+".join(sorted(set(s)))),
    )
    .reset_index()
)
g["first_tok"] = g["first"].str.split().str[0].fillna("")
g["last_norm"], g["first_norm"] = g["last"].map(norm), g["first_tok"].map(norm)
g["last_word"], g["first_initial"] = g["last_norm"].str.split().str[-1], g["first_norm"].str[:1]
g = g[(g["last_norm"] != "") & (g["first_initial"] != "")]
g.to_csv(IN / "reviewers.csv", index=False)
log.append(
    f"reviewer keys {len(g)} | ever standing {int(g['ever_standing'].sum())} | institution strings {len(u)}"
)

a = pd.read_parquet(REPORTER_AWARDS)
a["srg_key"] = a["srg"].fillna("").str.replace(r"\s+", "", regex=True)
a = a[
    a["activity"].isin(["R01", "R37"])
    & a["award_type"].astype(str).isin(["1", "2"])
    & a["fy"].between(2014, 2026)
]
a = a[a["srg_key"].isin(set(r["code"]))]
a.to_parquet(IN / "awards.parquet", index=False)
ids = set()
for v in a["all_pi_ids"]:
    ids.update(int(x) for x in v if x is not None and not pd.isna(x))
lk = pd.read_parquet(REPORTER_PI_LINKS)
lk = lk[lk["pi_id"].astype("int64").isin(ids)].copy()
lk["oa_id"] = lk["oa_id"].astype(str).str.replace("https://openalex.org/", "", regex=False)
lk.to_csv(IN / "pi_oa.csv", index=False)
orgs = sorted(set((a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")))
(IN / "org_strings.txt").write_text("\n".join(orgs) + "\n")
log.append(
    f"awards {len(a)} in {a['srg_key'].nunique()} codes | "
    f"PIs {len(ids)} linked to OpenAlex {lk['pi_id'].nunique()} | org strings {len(orgs)}"
)
(IN / "assemble_summary.txt").write_text("\n".join(log) + "\n")
