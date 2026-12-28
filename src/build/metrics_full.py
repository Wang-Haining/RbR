"""One row per (funded application, reviewer on its meeting roster).

    uv run python -I src/build/metrics_full.py

Flags (public information, NIH rule as written): same institution as the applicant organization (ROR), with
school types; a research paper shared with any PI in the three years before the meeting (smallest author count
kept for the threshold curve). Closeness: for each of TF-IDF, SPECTER2 and MedCPT, the mean of the three
highest per-paper similarities between the application and the reviewer's research papers of the five years
before the meeting (at most 50 authors), leaving out every paper shared with any PI of the application; scored
only with at least three such papers."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import EMB as EMB_DIR  # noqa: E402
from paths import OUT  # noqa: E402

t0 = time.time()
DRY = int(
    os.environ.get("COI_DRY", "0")
)  # dry run: first DRY meetings, only the measures whose vectors exist
ror = cc.load_ror()
meetings = cc.load_meetings()
r = cc.load_rosters(ror)
a = cc.load_awards(ror, meetings)
rev_ids = cc.load_people(a)
pi_ids = set().union(*a["pi_oa"].values)
w, by_person, by_aid = cc.load_works(rev_ids, pi_ids)
print(
    f"loaded: applications {len(a)}, roster rows {len(r)}, works {len(w)}, {time.time() - t0:.0f}s",
    flush=True,
)
wdate, wres, wprof, wn = (
    w["date"].values,
    w["research"].values,
    w["prof_ok"].values,
    w["authors_count"].fillna(0).values,
)
rows_needed = np.flatnonzero(wprof)
Wt, At = cc.tfidf(w, a, rows_needed)
tf_pos = np.full(len(w), -1)
tf_pos[rows_needed] = np.arange(len(rows_needed))
print(f"tfidf done {Wt.shape}, {time.time() - t0:.0f}s", flush=True)
EMB = {}
for m in ("specter2", "medcpt"):
    if DRY and not (EMB_DIR / m / "apps.parquet").exists():
        continue
    EMB[m] = cc.load_embeddings(m, w, a)
    print(f"{m} loaded, papers with a vector {EMB[m][1].mean():.3f}, {time.time() - t0:.0f}s", flush=True)

out = []
roster_by = {k: g for k, g in r.groupby("agenda")}
empty = np.array([], dtype=int)
MEAS = ("tfidf",) + tuple(EMB)
for k, (agenda, idx) in enumerate(a.groupby("agenda").indices.items()):
    if DRY and k >= DRY:
        break
    ros = roster_by.get(agenda)
    if ros is None:
        continue
    apps = a.iloc[idx]
    md = np.datetime64(apps["mdate"].iloc[0], "D")
    lo5, lo3 = md - np.timedelta64(5 * 365 + 1, "D"), md - np.timedelta64(3 * 365 + 1, "D")
    win = {}
    for p in ros["person"]:
        rows = by_person.get(p, empty)
        win[p] = rows[(wdate[rows] >= lo5) & (wdate[rows] < md)] if len(rows) else empty
    U = np.unique(np.concatenate([v[wprof[v]] for v in win.values()] + [empty]))
    col = {u: i for i, u in enumerate(U)}
    S = {"tfidf": (At[idx] @ Wt[tf_pos[U]].T).toarray() if len(U) else np.zeros((len(idx), 0))}
    for m, (W, have, A) in EMB.items():
        S[m] = (A[idx].astype(np.float32) @ W[U].astype(np.float32).T) if len(U) else np.zeros((len(idx), 0))
        S[m][:, ~have[U]] = np.nan
    for i, (_, ap) in enumerate(apps.iterrows()):
        shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
        for _, rv in ros.iterrows():
            p = rv["person"]
            v = win[p]
            sh = v[np.isin(v, shared_app)] if len(v) else empty
            co = sh[wres[sh] & (wdate[sh] >= lo3)]
            prof = v[wprof[v] & ~np.isin(v, sh)] if len(v) else empty
            cols = np.array([col[x] for x in prof], dtype=int)
            row = {
                "agenda": agenda,
                "project_num": ap["project_num"],
                "srg": ap["srg_key"],
                "mdate": ap["mdate"],
                "n_pis": ap["n_pis"],
                "person": p,
                "temp": bool(rv["temp"]),
                "matched": p in rev_ids,
                "n_win5": int(len(v)),
                "n_prof": int(len(prof)),
                "c_inst_org": bool(rv["ror"]) and rv["ror"] == ap["org_ror"],
                "rev_ror_rule": rv["ror_rule"],
                "app_ror_rule": ap["org_ror_rule"],
                "rev_school": rv["school"],
                "app_school": ap["school"],
                "c_co": bool(len(co)),
                "n_co": int(len(co)),
                "co_min_auth": float(wn[co][wn[co] > 0].min()) if (wn[co] > 0).any() else np.nan,
                "pi_is_reviewer": rv["last_first"] in ap["pi_names"],
            }
            for m in MEAS:
                vals = S[m][i, cols] if len(cols) else np.array([])
                vals = vals[~np.isnan(vals)]
                row[f"n_{m}"] = int(len(vals))
                row[f"sim_{m}"] = float(np.sort(vals)[-3:].mean()) if len(vals) >= 3 else np.nan
            out.append(row)
    if k % 500 == 0:
        print(f"meeting {k}, rows {len(out)}, {time.time() - t0:.0f}s", flush=True)
P = pd.DataFrame(out)
P.to_parquet(OUT / ("pairs_dry.parquet" if DRY else "pairs_full.parquet"), index=False)
print(
    f"done rows {len(P)} applications {P['project_num'].nunique()} meetings {P['agenda'].nunique()} "
    f"{time.time() - t0:.0f}s",
    flush=True,
)
