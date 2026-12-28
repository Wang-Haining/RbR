"""Two checks that a closeness measure tracks expertise, using public data only.

    uv run python -I src/build/validate_full.py

V1, recover the study section: for a sample of funded applications in each review cycle, score every standing
study section that met in that cycle (mean of the five highest reviewer scores among standing reviewers with
no visible tie to the application) and record where the true section ranks, among all sections and among
sections of the same review group (IRG). V2, recover the reviewer: treat a standing reviewer's own funded
application as the query, score the standing reviewers of a meeting the reviewer attended, using papers of the
five years before that application's start, and record the reviewer's rank. Reviewer score: mean of the three
highest per-paper similarities (research papers with at most 50 authors), at least three papers."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import EMB as EMB_DIR  # noqa: E402
from paths import IN, OUT  # noqa: E402

rng = np.random.default_rng(42)
t0 = time.time()
DRY = int(
    os.environ.get("COI_DRY", "0")
)  # dry run: one cycle for V1, a few reviewers for V2, only measures whose vectors exist
ror = cc.load_ror()
meetings = cc.load_meetings()
r = cc.load_rosters(ror)
a = cc.load_awards(ror, meetings)
rev_ids = cc.load_people(a)
pi_ids = set().union(*a["pi_oa"].values)
w, by_person, by_aid = cc.load_works(rev_ids, pi_ids)
wdate, wprof = w["date"].values, w["prof_ok"].values
rows_needed = np.flatnonzero(wprof)
Wt, At = cc.tfidf(w, a, rows_needed)
tf_pos = np.full(len(w), -1)
tf_pos[rows_needed] = np.arange(len(rows_needed))
EMB = {
    m: cc.load_embeddings(m, w, a)
    for m in ("specter2", "medcpt")
    if not DRY or (EMB_DIR / m / "apps.parquet").exists()
}
MEAS = ("tfidf",) + tuple(EMB)
SUF = "_dry" if DRY else ""
irg = pd.read_csv(IN / "section_irg.csv").set_index("code")["irg"].to_dict()
print(f"loaded {time.time() - t0:.0f}s", flush=True)
empty = np.array([], dtype=int)
std = r[~r["temp"]]
mt = meetings[~meetings["ambiguous"]].copy()
mt["date"] = pd.to_datetime(mt["date"])


def window(p, end):
    rows = by_person.get(p, empty)
    end = np.datetime64(end, "D")
    return (
        rows[(wdate[rows] >= end - np.timedelta64(5 * 365 + 1, "D")) & (wdate[rows] < end)]
        if len(rows)
        else empty
    )


def scores(app_idx, U, prof_by_reviewer):
    """Per measure: matrix (apps x reviewers) of top-3 mean similarity, NaN where fewer than three papers."""
    col = {u: i for i, u in enumerate(U)}
    out = {}
    S = {"tfidf": (At[app_idx] @ Wt[tf_pos[U]].T).toarray() if len(U) else np.zeros((len(app_idx), 0))}
    for m, (W, have, A) in EMB.items():
        S[m] = (
            A[app_idx].astype(np.float32) @ W[U].astype(np.float32).T
            if len(U)
            else np.zeros((len(app_idx), 0))
        )
        S[m][:, ~have[U]] = np.nan
    for m in MEAS:
        M = np.full((len(app_idx), len(prof_by_reviewer)), np.nan)
        for j, prof in enumerate(prof_by_reviewer):
            if len(prof) < 3:
                continue
            X = S[m][:, [col[x] for x in prof]]
            X = np.where(np.isnan(X), -np.inf, X)
            top = -np.sort(-X, axis=1)[:, :3]
            ok = np.isfinite(top).all(axis=1)
            M[ok, j] = top[ok].mean(axis=1)
        out[m] = M
    return out


# ---------------- V1
rows1 = []
for c_i, ((cyc, cy), mg) in enumerate(mt.groupby(["cyc", "cyc_year"])):
    if DRY and c_i != 15:
        continue
    codes = mg.set_index("agenda")["code"].to_dict()
    apps = a[(a["cyc"] == cyc) & (a["cyc_year"] == cy) & a["agenda"].isin(codes)]
    if len(apps) < 20 or len(mg) < 5:
        continue
    apps = apps.sample(min(100, len(apps)), random_state=int(rng.integers(1e9)))
    app_idx = apps.index.values
    revs = std[std["agenda"].isin(codes)][["agenda", "person", "ror", "last_first"]].reset_index(drop=True)
    wins = [
        window(p, mg.set_index("agenda").loc[ag, "date"])
        for ag, p in zip(revs["agenda"], revs["person"], strict=False)
    ]
    profs = [v[wprof[v]] for v in wins]
    U = np.unique(np.concatenate(profs + [empty]))
    sc = scores(app_idx, U, profs)
    shared = [np.unique(np.concatenate([by_aid.get(x, empty) for x in ap] + [empty])) for ap in apps["pi_oa"]]
    tie = np.zeros((len(apps), len(revs)), dtype=bool)
    for i, (sh, org, names) in enumerate(zip(shared, apps["org_ror"], apps["pi_names"], strict=False)):
        tie[i] = (revs["ror"].values == org) & (org != "")
        tie[i] |= revs["last_first"].isin(names).values
        if len(sh):
            tie[i] |= np.array([bool(len(v)) and np.isin(v, sh).any() for v in wins])
    ag_of = revs["agenda"].values
    for m in MEAS:
        M = np.where(tie, np.nan, sc[m])
        for i, (_, ap) in enumerate(apps.iterrows()):
            sec = {}
            for ag in codes:
                v = M[i, ag_of == ag]
                v = np.sort(v[~np.isnan(v)])[::-1]
                if len(v) >= 3:
                    sec[codes[ag]] = v[:5].mean()
            if ap["srg_key"] not in sec:
                continue
            order = sorted(sec, key=lambda c: -sec[c])
            rk = order.index(ap["srg_key"]) + 1
            g = irg.get(ap["srg_key"])
            same = [c for c in order if irg.get(c) == g] if g else []
            rk_irg = same.index(ap["srg_key"]) + 1 if len(same) >= 2 else np.nan
            rows1.append(
                {
                    "measure": m,
                    "cyc": cyc,
                    "cyc_year": cy,
                    "project_num": ap["project_num"],
                    "n_sections": len(order),
                    "rank": rk,
                    "n_irg": len(same) if len(same) >= 2 else np.nan,
                    "rank_irg": rk_irg,
                }
            )
    print(
        f"V1 cycle {cy}-{cyc}: apps {len(apps)}, sections {len(codes)}, {time.time() - t0:.0f}s", flush=True
    )
V1 = pd.DataFrame(rows1)
V1.to_csv(OUT / f"validate_v1{SUF}.csv", index=False)

# ---------------- V2
pl = pd.read_csv(IN / "pi_oa.csv", dtype=str)
oa_to_pi = pl.groupby("oa_id")["pi_id"].agg(set).to_dict()
rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)
person_pi = {
    p: set().union(*[oa_to_pi.get(x, set()) for x in g["author_id"]]) for p, g in rm.groupby("person")
}
own = []
new = a[a["award_type"].astype(str) == "1"]
pi_to_apps = {}
for j, ids in zip(new.index, new["all_pi_ids"], strict=False):
    for x in ids:
        if x is not None and not pd.isna(x):
            pi_to_apps.setdefault(str(int(x)), []).append(j)
sat = std.groupby("person")
for p, g in sat:
    for pid in person_pi.get(p, ()):
        for j in pi_to_apps.get(pid, []):
            start = pd.Timestamp(a.loc[j, "start"])
            cand = g[(g["date"] > start) & (g["date"] < start + pd.Timedelta(days=3 * 365))]
            if len(cand):
                own.append((p, j, cand.sort_values("date")["agenda"].iloc[0], start))
own = pd.DataFrame(own, columns=["person", "app", "agenda", "start"]).drop_duplicates(["person", "app"])
own = own.sample(min(30 if DRY else 3000, len(own)), random_state=1) if len(own) else own
rows2 = []
for (ag, j), g in own.groupby(["agenda", "app"]):
    ros = std[std["agenda"] == ag]
    start = g["start"].iloc[0]
    wins = [window(p, start) for p in ros["person"]]
    profs = [v[wprof[v]] for v in wins]
    U = np.unique(np.concatenate(profs + [empty]))
    sc = scores(np.array([j]), U, profs)
    for p in g["person"]:
        k = list(ros["person"]).index(p)
        for m in MEAS:
            v = sc[m][0]
            if np.isnan(v[k]) or np.isnan(v).sum() > len(v) - 5:
                continue
            ok = ~np.isnan(v)
            rk = int((v[ok] > v[k]).sum()) + 1
            rows2.append(
                {
                    "measure": m,
                    "person": p,
                    "project_num": a.loc[j, "project_num"],
                    "rank": rk,
                    "n": int(ok.sum()),
                }
            )
V2 = pd.DataFrame(rows2)
V2.to_csv(OUT / f"validate_v2{SUF}.csv", index=False)

lines = []
for m in MEAS:
    x = V1[V1["measure"] == m]
    y = x.dropna(subset=["rank_irg"])
    z = V2[V2["measure"] == m] if len(V2) else V2
    lines.append(
        f"{m}: V1 all sections n={len(x)} median sections {x['n_sections'].median():.0f} top1 "
        f"{100 * (x['rank'] == 1).mean():.1f}% MRR {(1 / x['rank']).mean():.3f} | "
        f"within IRG n={len(y)} top1 {100 * (y['rank_irg'] == 1).mean():.1f}% MRR "
        f"{(1 / y['rank_irg']).mean():.3f} | "
        f"V2 n={len(z)} self first {100 * (z['rank'] == 1).mean() if len(z) else float('nan'):.1f}% mean "
        "percentile "
        f"{100 * ((z['rank'] - 1) / (z['n'] - 1)).mean() if len(z) else float('nan'):.1f}"
    )
(OUT / f"validate_summary{SUF}.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
