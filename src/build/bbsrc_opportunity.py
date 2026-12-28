"""BBSRC opportunity: does the target member's organization hold a candidate to add?

    uv run python -I src/build/bbsrc_opportunity.py

A candidate is a principal investigator of another application that the same committee funded at least two
rounds earlier in the study period (awarded-grants workbooks, 2018RM1 to 2022RM1; the round just before is
assessed after the next deadline), held at the target member's organization, who is neither named on the
application nor a member of the meeting. The comparison is the mean share over the members with no tie, the
target included. The pool starts in 2018, so shares are reported by how many earlier rounds an application
has. The two-year pool is the six rounds assessed before the deadline (the eighth to the third before the
application's own), for the applications that have all six (from 2020RM2).
Reads work_bbsrc/out_pub/pairs.parquet and work_bbsrc/in/{apps.parquet,awards.csv}; writes
work_bbsrc/out_pub/opportunity_summary.txt and opportunity_by_application.parquet."""

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbsrc_dates import OUT  # noqa: E402
from paths import IN_BBSRC as IN  # noqa: E402

ALIAS = {
    "SRUC": "Scotland's Rural College",
    "NIAB": "National Institute of Agricultural Botany",
    "UCL": "University College London",
    "ROSLIN INSTITUTE": "University of Edinburgh",
    "EMBL": "European Bioinformatics Institute European Molecular Biology Laboratory",
    "NOTTINGHAM UNIVERSITY": "University of Nottingham",
    "QUEEN'S UNIVERSITY OF BELFAST": "Queen's University Belfast",
}


def asc(s):
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()


def name_key(last, first):
    f = lambda x: re.sub(r"[^a-z]", "", asc(x).lower())  # noqa: E731
    return f(last) + "|" + f(first)[:1]


pairs = pd.read_parquet(OUT / "pairs.parquet")
# ranked applications
pairs = pairs[pairs["app"].isin(pd.read_parquet(OUT / "price_by_application.parquet")["app"])]
apps = pd.read_parquet(IN / "apps.parquet").set_index("app")
aw = pd.read_csv(IN / "awards.csv", dtype=str).fillna("")
okeys = sorted(set(pairs["okey"]) - {""})


def org_key(s, stop):
    s = asc(s).upper()
    for k, v in ALIAS.items():
        if k in s and k != "EMBL":
            s = v.upper()
    s = s.replace("'S", "S")
    return " ".join(sorted(t for t in re.sub(r"[^A-Z ]", " ", s).split() if t not in stop and len(t) > 1))


# organization keys are built with the stop list of bbsrc_fit.py, so that they agree with its keys
src = (Path(__file__).parent / "bbsrc_fit.py").read_text()
stop = frozenset(re.findall(r'"([A-Z]+)"', src[src.index("STOP") : src.index("ALIAS")]))
aw["okey"] = aw["institution"].map(lambda s: org_key(s, stop))
aw["nk"] = aw["pi"].map(lambda s: name_key(*(s.split(",") + [""])[:2]))
LAG = 2  # a round is assessed after the next round's deadline, so its awards are not yet known
TWO_YEARS = 6  # rounds
rounds = sorted(aw["round"].unique())
ridx = {r: i for i, r in enumerate(rounds)}
aw["ri"] = aw["round"].map(ridx)
ref2app = {r: a for a, refs in apps["references"].items() for r in refs}
aw["app"] = aw["reference"].map(ref2app)

names = {a: {name_key(p["last"], p["first"]) for p in json.loads(s)} for a, s in apps["people"].items()}
pool = {k: g for k, g in aw.groupby("committee")}


# members of each meeting: as at NIH, a member of the meeting is not a candidate
_pp = pairs.drop_duplicates(["round", "committee", "person"])
_nk = _pp["person"].str.split("|", expand=True)
_pp = _pp.assign(nk=[name_key(x, y) for x, y in zip(_nk[1], _nk[2], strict=False)])
members = {k: set(g["nk"]) for k, g in _pp.groupby(["round", "committee"])}


def has(app, com, ri, okey, earlier, first=0):
    if not okey:
        return False
    g = pool[com]
    g = g[(g["okey"] == okey) & (g["app"] != app) & ((g["ri"] <= ri - LAG) if earlier else (g["ri"] != ri))]
    g = g[g["ri"] >= first]
    out = names.get(app, set()) | members[(rounds[ri], com)]
    return bool((~g["nk"].isin(out)).any())


rec = []
for app, X in pairs.groupby("app"):
    X = X[X["sim"].notna()].sort_values("sim", ascending=False)
    el = X[~(X["inst"] | X["co"] | X["self"])]
    if not len(el):
        continue
    com, ri = X["committee"].iat[0], ridx[X["round"].iat[0]]
    t, rest = el["okey"].iat[0], el["okey"]  # the random draw includes the target, as at NIH
    row = {"app": app, "round": X["round"].iat[0], "committee": com, "ri": ri, "target_okey": t}
    for lab, e in (("earlier", True), ("other", False)):
        row["t_" + lab] = has(app, com, ri, t, e)
        row["r_" + lab] = float(np.mean([has(app, com, ri, o, e) for o in rest])) if len(rest) else np.nan
    first = ri - LAG - TWO_YEARS + 1
    row["t_two"] = float(has(app, com, ri, t, True, first)) if first >= 0 else np.nan
    row["r_two"] = float(np.mean([has(app, com, ri, o, True, first) for o in rest])) if first >= 0 else np.nan
    rec.append(row)
D = pd.DataFrame(rec)
D.to_parquet(OUT / "opportunity_by_application.parquet", index=False)
L = [
    f"applications with a target member: {len(D)} | "
    f"target organisation missing: {(D['target_okey'] == '').sum()}"
]
for lab, cut in (
    ("all rounds", 0),
    ("at least 3 earlier rounds (from 2019RM1)", 3),
    ("at least 6 (from 2020RM1)", 6),
    ("at least 9 (from 2021RM1)", 9),
):
    d = D[D["ri"] >= cut]
    L.append(
        f"earlier-round pool, {lab}: n {len(d)} | target {d['t_earlier'].mean():.1%} | "
        f"random no-tie member {d['r_earlier'].mean():.1%}"
    )
L.append(
    f"pool of every other round: n {len(D)} | target {D['t_other'].mean():.1%} | "
    f"random no-tie member {D['r_other'].mean():.1%}"
)
d = D[D["t_two"].notna()]
L.append(
    f"two-year pool (six rounds assessed before the deadline), from {d['round'].min()}: n {len(d)} | "
    f"target {d['t_two'].mean():.1%} | random no-tie member {d['r_two'].mean():.1%}"
)
(OUT / "opportunity_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
