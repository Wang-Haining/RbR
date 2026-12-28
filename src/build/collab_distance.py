"""Collaboration distance between an application's PIs and the candidate co-PIs at a reviewer's institution.

    COPI=B uv run python -I src/build/collab_distance.py

Edges are coauthored articles and preprints of at most 20 authors (OpenAlex), published before the
application's due date. Distance 1: a PI of the application has coauthored with the candidate. Distance 2:
they share a coauthor who is not a PI of the application, the candidate or the reviewer. Reads
out/collab{SFX}/ (collab_candidates.py) and out/pi_works_authors.parquet (collab_works.py); writes
out/collab{SFX}/distance_*.csv."""

import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT, TMP  # noqa: E402

SFX = {"B": "_B", "A": "_A"}.get(os.environ.get("COPI", ""), "")
OC = OUT / ("collab" + SFX)
t0 = time.time()
log = []


def say(s):
    print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    log.append(s)


con = duckdb.connect()
con.execute(f"SET threads TO 16; SET memory_limit='120GB'; SET temp_directory='{TMP}'")
con.execute(
    "CREATE TABLE pl AS SELECT DISTINCT CAST(pi_id AS BIGINT) pi, CAST(substr(oa_id, 2) AS BIGINT) aid FROM "
    f"read_csv('{IN}/pi_oa.csv', all_varchar=true)"
)
E = con.execute(f"""
WITH f AS (SELECT work_id, CAST(publication_date AS DATE) d, unnest(author_ids) a FROM
  read_parquet('{OUT}/pi_works_authors.parquet')),
     g AS (SELECT work_id, d, CAST(substr(a, 2) AS BIGINT) aid FROM f WHERE a IS NOT NULL AND d IS NOT NULL)
SELECT p.pi, y.aid co, min(x.d) d
FROM g x JOIN pl p ON x.aid = p.aid JOIN g y ON x.work_id = y.work_id
WHERE y.aid NOT IN (SELECT aid FROM pl q WHERE q.pi = p.pi)
GROUP BY 1, 2 ORDER BY 1, 2
""").df()
say(f"edges (PI, coauthor) {len(E)} | PIs with an edge {E['pi'].nunique()}")
E["d"] = E["d"].values.astype("datetime64[D]")
keys, starts = np.unique(E["pi"].values, return_index=True)
ends = np.r_[starts[1:], len(E)]
co_all, d_all = E["co"].values, E["d"].values
nb = {int(k): (co_all[s:e], d_all[s:e]) for k, s, e in zip(keys, starts, ends, strict=False)}
pl = con.execute("SELECT * FROM pl").df()
aids_of = {int(k): np.array(sorted(v)) for k, v in pl.groupby("pi")["aid"]}
linked = set(aids_of)
hub = E.groupby("co")["pi"].nunique()
HUBS = np.array(sorted(hub[hub > hub.quantile(0.999)].index))
say(
    f"coauthor ids {len(hub)} | hubs dropped in the sensitivity run (top 0.1% by number of linked PIs, more "
    f"than {hub.quantile(0.999):.0f}) {len(HUBS)}"
)
rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)
rev_aids = {k: np.array(sorted({int(x[1:]) for x in v})) for k, v in rm.groupby("person")["author_id"]}
EMPTY = np.array([], dtype=np.int64)


def before(pi, due):
    v = nb.get(pi)
    if v is None:
        return EMPTY
    return v[0][v[1] < due]


def own_side(own, due):
    """Coauthors of any PI of the application before the due date, and the PIs' own author ids."""
    ids = np.concatenate([aids_of.get(p, EMPTY) for p in own] + [EMPTY])
    n = np.unique(np.concatenate([before(p, due) for p in own] + [EMPTY]))
    return ids, n


def dist(own_ids, own_nb, cand, due, block):
    """(d1, d2, d2 without hubs) for one candidate; d2 means distance of at most 2."""
    ca = aids_of.get(cand, EMPTY)
    d1 = bool(np.isin(ca, own_nb).any())
    if d1:
        return True, True, True
    mid = np.intersect1d(own_nb, before(cand, due), assume_unique=True)
    mid = mid[~np.isin(mid, block)]
    mid = mid[~np.isin(mid, own_ids) & ~np.isin(mid, ca)]
    return False, bool(len(mid)), bool(len(mid[~np.isin(mid, HUBS)]))


A = pd.read_parquet(OC / "apps.parquet").set_index("project_num")
C = pd.read_parquet(OC / "candidates.parquet")
own_cache, out = (
    {},
    np.zeros((len(C), 6), dtype=bool),
)  # any cand, any linked cand, app linked, d1, d2, d2 no hubs
mids = {}
for i, (pn, person, cand) in enumerate(
    zip(C["project_num"].values, C["person"].values, C["cand"].values, strict=False)
):
    if pn not in own_cache:
        ap = A.loc[pn]
        due = np.datetime64(ap["due"], "D")
        own = [int(p) for p in ap["own"]]
        own_cache[pn] = (due, any(p in linked for p in own), *own_side(own, due))
    due, app_l, own_ids, own_nb = own_cache[pn]
    lc = [int(c) for c in cand if int(c) in linked]
    out[i, :3] = len(cand) > 0, len(lc) > 0, app_l
    if app_l and lc:
        block = rev_aids.get(person, EMPTY)
        r = np.array([dist(own_ids, own_nb, c, due, block) for c in lc])
        out[i, 3:] = r.any(0)
    if i % 100000 == 0:
        say(f"rows {i}")
for j, k in enumerate(["cand", "cand_linked", "app_linked", "d1", "d2", "d2_nohub"]):
    C[k] = out[:, j]
C.drop(columns=["cand"]).to_parquet(OC / "distance_rows.parquet", index=False)
cols = ["cand", "cand_linked", "d1", "d2", "d2_nohub"]
T = C[C["target"]]
R = C[~C["target"]].groupby("project_num")[cols].mean()
res = pd.DataFrame({"target_%": 100 * T[cols].mean(), "random_%": 100 * R.mean()})
res.loc["n_applications"] = [len(T), len(R)]
res.loc["app_linked_%"] = [100 * T["app_linked"].mean()] * 2
res.to_csv(OC / "distance_opportunity.csv")
say(
    "share of ranked applications with a candidate co-PI at the reviewer's institution\n"
    + res.round(2).to_string()
)
by = T.merge(A[["fy"]], left_on="project_num", right_index=True).groupby("fy")[cols].mean() * 100
by.to_csv(OC / "distance_by_fy.csv")
say("target, by fiscal year\n" + by.round(1).to_string())

# calibration: the outside co-PIs funded applications actually have
X = pd.read_parquet(OC / "outside_copis.parquet")
cal = []
for pn, g in X.groupby("project_num"):
    if pn not in A.index:
        continue
    ap = A.loc[pn]
    due = np.datetime64(ap["due"], "D")
    for c in g["copi"]:
        own = [int(p) for p in ap["own"] if int(p) != int(c)]
        ok = int(c) in linked and any(p in linked for p in own)
        d = dist(*own_side(own, due), int(c), due, EMPTY) if ok else (False, False, False)
        cal.append(
            {"project_num": pn, "copi": int(c), "linked": ok, "d1": d[0], "d2": d[1], "d2_nohub": d[2]}
        )
cal = pd.DataFrame(cal)
cal.to_parquet(OC / "distance_calibration.parquet", index=False)
L = cal[cal["linked"]]
cr = pd.Series(
    {
        "outside_copis": len(cal),
        "linked": len(L),
        "d1_%": 100 * L["d1"].mean(),
        "d2_%": 100 * L["d2"].mean(),
        "d2_nohub_%": 100 * L["d2_nohub"].mean(),
        "d1_%_of_all": 100 * cal["d1"].mean(),
        "d2_%_of_all": 100 * cal["d2"].mean(),
    }
)
cr.to_csv(OC / "distance_calibration.csv")
say(
    "calibration: outside co-PIs of funded applications, distance from the application's other PIs before "
    "the due date\n" + cr.round(2).to_string()
)
(OC / "distance_summary.txt").write_text("\n".join(log) + "\n")
