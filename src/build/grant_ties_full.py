"""Co-PI ties on NIH awards between reviewers and application PIs, for every (application, roster seat) pair.

    uv run python -I src/build/grant_ties_full.py

A pair is tied when the reviewer and one of the application's PIs are both PIs on another multi-PI NIH award
record whose period, from the start of that record's budget period to the project end, overlaps the three
years before the meeting. A PI list counts from its own record's budget start, so a PI added at a renewal is
not tied back to the original project start. Reviewers reach RePORTER profile ids through their OpenAlex
author ids."""

import itertools
import os
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT  # noqa: E402

DRY = os.environ.get("COI_DRY", "0") != "0"
P = pd.read_parquet(
    OUT / ("pairs_dry.parquet" if DRY else "pairs_full.parquet"), columns=["project_num", "person", "mdate"]
)
rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk = pd.read_csv(IN / "pi_links_all.csv", dtype=str)
mp = pd.read_parquet(IN / "multi_pi.parquet")
aw = pd.read_parquet(IN / "awards.parquet", columns=["project_num", "all_pi_ids"]).drop_duplicates(
    "project_num"
)

rev = rm.merge(lk, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rev["pi_id"] = rev["pi_id"].astype(float).astype("int64")
app = aw.explode("all_pi_ids").dropna(subset=["all_pi_ids"]).rename(columns={"all_pi_ids": "b"})
app["b"] = app["b"].astype(float).astype("int64")
rows = []
mp["s0"] = pd.to_datetime(mp["budget_start"], errors="coerce").fillna(
    pd.to_datetime(mp["start"], errors="coerce")
)
for pn, ids, s, e in zip(
    mp["project_num"], mp["all_pi_ids"], mp["s0"], pd.to_datetime(mp["end"], errors="coerce"), strict=False
):
    for a, b in itertools.permutations(sorted(set(ids)), 2):
        rows.append((a, b, s, e, pn))
cp = pd.DataFrame(rows, columns=["a", "b", "s", "e", "pn"])
cp = cp[cp["a"].isin(set(rev["pi_id"]))]

X = (
    P.merge(rev, on="person")
    .merge(app, on="project_num")
    .merge(cp, left_on=["pi_id", "b"], right_on=["a", "b"])
)
X["mdate"] = pd.to_datetime(X["mdate"])
X = X[
    (X["pn"] != X["project_num"])
    & (X["s"] < X["mdate"])
    & (X["e"].isna() | (X["e"] > X["mdate"] - pd.DateOffset(years=3)))
]
hit = X.groupby(["project_num", "person"]).size().rename("n_grant").reset_index()
out = P[["project_num", "person"]].drop_duplicates().merge(hit, how="left", on=["project_num", "person"])
out["n_grant"] = out["n_grant"].fillna(0).astype(int)
out["c_grant"] = out["n_grant"] > 0
out["rev_has_pi_id"] = out["person"].isin(set(rev["person"]))
out.to_parquet(OUT / "grant_ties_dry.parquet" if DRY else IN / "grant_ties_full.parquet", index=False)
s = (
    f"pairs {len(out)} | reviewers with a RePORTER profile id {rev['person'].nunique()} | share of pairs "
    f"{out['rev_has_pi_id'].mean():.3f} | "
    f"tied pairs {int(out['c_grant'].sum())} in {out.loc[out['c_grant'], 'project_num'].nunique()} "
    f"applications | multi-PI awards {len(mp)}"
)
(OUT / ("grant_ties_summary_dry.txt" if DRY else "grant_ties_summary.txt")).write_text(s + "\n")
print(s)
