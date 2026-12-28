"""Fit measured with NIH's RCDC project terms, a sensitivity check on the SPECTER2 fit score.

    [UNIT=school] uv run python -I src/build/rcdc_fit.py

Application: its RCDC preferred project terms (RePORTER, in/rcdc_terms.parquet). Reviewer: the RCDC preferred
terms of the reviewer's competing NIH awards as contact PI (in/pi_org.parquet, matched by surname, first name
and canonical institution) with a notice date in the five years before the meeting, leaving out awards that
share a PI with the application. Each term is weighted by its inverse document frequency over all awards in
the terms table; the RCDC fit score is the highest cosine similarity between the application and one of the
reviewer's awards. Chance is stratified by the number of the reviewer's awards (1, 2, 3, 4 or more).

Reports, among standing reviewers with an RCDC fit score on applications with at least five of them:
  enrichment at the best-fitting position and among the three best-fitting, and mean position, for coauthors
  (<= 20 authors), reviewers whose only visible tie is a shared institution, and any visible tie; the same
  under SPECTER2 on the same pairs;
  panel fit (mean of the three best-fitting reviewers with no fixed tie) and the fit loss from gaming and from
  the rule as written, as in panel_fit.py;
  study-section recovery within the integrated review group on the applications sampled for validate_v1.csv.
Writes out/rcdc/. With UNIT=school (school_rule.py) a reviewer at an institution of the applicant team whom
the school rule does not tie (out/school_rule/ties.parquet) has no institutional tie, a reviewer at the
applicant institution whom it does not tie is eligible, and the reviewers who leave with the target are those
of its unit (out/school_rule/units.parquet); writes out/rcdc{SFX}_school/.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402
from copi_inst import SFX  # noqa: E402  ("" for the baseline rule, _B or _A for the label sets)

from paths import IN  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

OUT = WORK_OUT / f"rcdc{SFX}"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = []


def say(s: str) -> None:
    print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    log.append(s)


def lf_of(last: str, first: str) -> str:
    return f"{str(last).upper().strip()}|{(str(first).upper().split() or [''])[0]}"


def pis(v) -> frozenset:
    return frozenset(int(i) for i in (v if v is not None else []) if i is not None and not pd.isna(i))


# ---------------------------------------------------------------- term vectors
T = pd.read_parquet(IN / "rcdc_terms.parquet").dropna(subset=["project_num"]).drop_duplicates("project_num")
terms = (
    T["pref_terms"].fillna("").map(lambda s: sorted({x.strip().lower() for x in s.split(";") if x.strip()}))
)
T = T[terms.str.len() > 0].copy()
terms = terms[T.index]
vocab = {}
rows, cols = [], []
for i, ts in enumerate(terms):
    for t in ts:
        cols.append(vocab.setdefault(t, len(vocab)))
        rows.append(i)
M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(T), len(vocab)))
df = np.asarray((M > 0).sum(0)).ravel()
idf = np.log(len(T) / df).astype(np.float32)
M = M @ sp.diags(idf)
norm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
M = sp.diags(1 / np.where(norm > 0, norm, 1)) @ M
M = M.tocsr()
row_of = dict(zip(T["project_num"].values, range(len(T)), strict=False))
say(
    f"awards with RCDC terms {len(T)} | distinct terms {len(vocab)} | median terms per award "
    f"{int(terms.str.len().median())}"
)

# ---------------------------------------------------------------- pairs and flags (as in panel_fit.py)
P = pd.read_parquet(WORK_OUT / "pairs_full.parquet")
g = pd.read_parquet(IN / "grant_ties_full.parquet")[["project_num", "person", "c_grant"]].drop_duplicates(
    ["project_num", "person"]
)
P = P.merge(g, on=["project_num", "person"], how="left")
P["c_grant"] = P["c_grant"].fillna(False).astype(bool)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
aw = pd.read_parquet(IN / "awards.parquet").drop_duplicates("project_num").set_index("project_num")
late = set(
    P.loc[
        pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(aw["budget_start"])), "project_num"
    ]
)
P = P[~P["project_num"].isin(drop | late) & ~P["temp"]].copy()
P["co20"] = P["c_co"] & (P["co_min_auth"] <= 20)
canon = json.loads((IN / "canon.json").read_text())
ror = cc.load_ror()
r = cc.load_rosters(ror)
r["rkey"] = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
r["cid"] = r["rkey"].map(lambda k: canon.get("R:" + k, ""))
ri = r.set_index(["agenda", "person"])
pix = pd.MultiIndex.from_arrays([P["agenda"], P["person"]])
P["rev_cid"] = ri["cid"].reindex(pix).fillna("").values
P["rev_state"] = ri["state"].reindex(pix).fillna("").values
P["lf"] = ri["last_first"].reindex(pix).fillna("").values
P["app_state"] = P["project_num"].map(aw["org_state"]).fillna("")
ai = pd.read_parquet(IN / f"app_inst{SFX}.parquet")
P["app_cid"] = P["project_num"].map(ai.set_index("project_num")["cid"]).fillna("")
pc = ai[["project_num", "pi_cids"]].explode("pi_cids").dropna()
pcs = pd.MultiIndex.from_arrays([pc["project_num"].values, pc["pi_cids"].values])
ror_both = P["c_inst_org"] & (P["rev_ror_rule"] == "ror") & (P["app_ror_rule"] == "ror")
L1 = (P["rev_cid"] != "") & (P["rev_cid"] == P["app_cid"])
L2 = L1 | (ror_both & (P["rev_state"] == P["app_state"]))
L3 = L2 | (
    (P["rev_cid"] != "") & pd.MultiIndex.from_arrays([P["project_num"].values, P["rev_cid"].values]).isin(pcs)
)
P["inst"] = L3
P["collab"] = P["co20"] | P["c_grant"]
P["inst_only"] = P["inst"] & ~P["collab"]
P["visible"] = P["inst"] | P["collab"]
P["eligible_g"] = ~(L1 | P["c_inst_org"] | P["co20"] | P["c_grant"] | P["pi_is_reviewer"])
P["unit"] = P["rev_cid"]
UNIT = os.environ.get("UNIT", "")
if UNIT == "school":
    _k = pd.read_parquet(WORK_OUT / "school_rule" / "ties.parquet", columns=["project_num", "person", "hi"])
    _key = pd.MultiIndex.from_arrays([P["project_num"].values, P["person"].values])
    _free = _key.isin(pd.MultiIndex.from_frame(_k.loc[~_k["hi"], ["project_num", "person"]]))
    say(
        f"school rule: standing pairs with a team institution {int(P['inst'].sum())}, not tied by school "
        f"{int((P['inst'] & _free).sum())}"
    )
    P["inst"] = P["inst"] & ~_free
    P["inst_only"] = P["inst"] & ~P["collab"]
    P["visible"] = P["inst"] | P["collab"]
    _u = pd.read_parquet(WORK_OUT / "school_rule" / "units.parquet")
    _u = (
        _u[_u["kind"] == "meet"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    _uid = _u["uid"].reindex(_key).to_numpy(dtype=object)
    _na = pd.isna(_uid)
    _uid[_na] = P["rev_cid"].to_numpy(dtype=object)[_na]
    _tie = _u["tie"].reindex(_key).fillna(True).astype(bool).to_numpy()
    _other = (P["co20"] | P["c_grant"] | P["pi_is_reviewer"]).to_numpy(dtype=bool)
    P["eligible_g"] = P["eligible_g"].to_numpy(dtype=bool) | (L1.to_numpy(dtype=bool) & ~_tie & ~_other)
    P["unit"] = _uid
    OUT = WORK_OUT / f"rcdc{SFX}_school"
    OUT.mkdir(parents=True, exist_ok=True)
    del _k, _key, _free, _u, _uid, _na, _tie, _other
say(f"standing pairs {len(P)} on {P['project_num'].nunique()} applications")

# ---------------------------------------------------------------- reviewers' awards
po = pd.read_parquet(IN / "pi_org.parquet")
po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
po["cid"] = po["akey"].map(lambda k: canon.get("A:" + k, ""))
po["when"] = pd.to_datetime(po["notice"], errors="coerce").fillna(
    pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")
)
po["lf"] = [lf_of(x, y) for x, y in zip(po["pi_last"], po["pi_first"], strict=False)]
po["row"] = po["project_num"].map(row_of)
po = po[(po["cid"] != "") & po["row"].notna()].copy()
po["row"] = po["row"].astype(int)
po["pis"] = [pis(v) | {int(p)} for v, p in zip(po["all_pi_ids"], po["pi_id"], strict=False)]
by_key = {k: (v["when"].values, v["row"].values, v["pis"].values) for k, v in po.groupby(["lf", "cid"])}


def awards_of(lf: str, cid: str, end) -> tuple:
    v = by_key.get((lf, cid))
    if v is None or not cid:
        return np.array([], dtype=int), []
    e = np.datetime64(end)
    m = (v[0] < e) & (v[0] >= e - np.timedelta64(5 * 365, "D"))
    return v[1][m], list(v[2][m])


app_row = {pn: row_of.get(pn) for pn in P["project_num"].unique()}
app_pis = {pn: pis(v) for pn, v in aw["all_pi_ids"].items()}


def score_block(apps: list, revs: list) -> tuple:
    """apps: project_nums; revs: (rows, pi sets) per reviewer. Returns (sim, n) arrays apps x reviewers."""
    sim = np.full((len(apps), len(revs)), np.nan, dtype=np.float32)
    nn = np.zeros((len(apps), len(revs)), dtype=np.int16)
    ar = [app_row.get(a) for a in apps]
    ok = [i for i, x in enumerate(ar) if x is not None]
    U = np.unique(np.concatenate([rw for rw, _ in revs] + [np.array([], dtype=int)])).astype(int)
    if not ok or not len(U):
        return sim, nn
    pos = {u: k for k, u in enumerate(U)}
    S = (M[[ar[i] for i in ok]] @ M[U].T).toarray()
    for jj, (rw, ps) in enumerate(revs):
        if not len(rw):
            continue
        cols_ = [pos[x] for x in rw]
        for ii, i in enumerate(ok):
            ap = app_pis.get(apps[i], frozenset())
            keep = [c for c, s_ in zip(cols_, ps, strict=False) if not (s_ & ap)]
            if keep:
                sim[i, jj] = S[ii, keep].max()
                nn[i, jj] = len(keep)
    return sim, nn


parts = []
for _ag, X in P.groupby("agenda", sort=False):
    rv = X.drop_duplicates("person")[["person", "lf", "rev_cid", "mdate"]]
    revs = [awards_of(lf, c, m) for lf, c, m in zip(rv["lf"], rv["rev_cid"], rv["mdate"], strict=False)]
    apps = list(X["project_num"].unique())
    sim, nn = score_block(apps, revs)
    ia, ir = {a: i for i, a in enumerate(apps)}, {p: j for j, p in enumerate(rv["person"])}
    i_ = X["project_num"].map(ia).values
    j_ = X["person"].map(ir).values
    parts.append(pd.DataFrame({"idx": X.index.values, "sim_rcdc": sim[i_, j_], "n_rcdc": nn[i_, j_]}))
R = pd.concat(parts).set_index("idx")
P["sim_rcdc"] = R["sim_rcdc"].reindex(P.index).values
P["n_rcdc"] = R["n_rcdc"].reindex(P.index).values
P[["agenda", "project_num", "person", "sim_rcdc", "n_rcdc"]].to_parquet(
    OUT / "pairs_rcdc.parquet", index=False
)
say(
    f"standing pairs with an RCDC fit score {P['sim_rcdc'].notna().mean():.3f} | applications with RCDC "
    f"terms {np.mean([v is not None for v in app_row.values()]):.3f}"
)


# ---------------------------------------------------------------- enrichment
def boot_counts(n: int, B: int = 2000) -> np.ndarray:
    return np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)


def ranked(df: pd.DataFrame, m: str, band: str) -> pd.DataFrame:
    X = df.copy()
    X["n"] = X.groupby("project_num")[m].transform("size")
    X = X[X["n"] >= 5].copy()
    X["rank"] = X.groupby("project_num")[m].rank(ascending=False, method="first")
    X["pct"] = 100 * (X["rank"] - 1) / (X["n"] - 1)
    X["band"] = (
        X["n_rcdc"].clip(1, 4).astype(int)
        if band == "awards"
        else pd.qcut(X["n_prof"].rank(method="first"), 5, labels=False)
    )
    return X


def enrichment(X: pd.DataFrame, flag: str, ks=(1, 3)) -> pd.DataFrame:
    X = X[X.groupby("project_num")[flag].transform("any")]
    code = X["project_num"].astype("category").cat.codes.values.astype(np.int64)
    f = X[flag].values.astype(float)
    key = code * 10 + X["band"].values
    f_band = pd.Series(f).groupby(key).transform("sum").values
    n_band = pd.Series(np.ones(len(X))).groupby(key).transform("sum").values
    mcode = X["agenda"].astype("category").cat.codes.values
    nm = int(mcode.max()) + 1
    obs, exp = np.zeros((nm, len(ks))), np.zeros((nm, len(ks)))
    for j, k in enumerate(ks):
        top = (X["rank"].values <= k).astype(float)
        obs[:, j] = np.bincount(mcode, weights=f * top, minlength=nm)
        exp[:, j] = np.bincount(mcode, weights=top * f_band / n_band, minlength=nm)
    W = boot_counts(nm)
    boot = (W @ obs) / (W @ exp)
    return pd.DataFrame(
        {
            "k": list(ks),
            "observed": obs.sum(0),
            "expected": exp.sum(0),
            "ratio": obs.sum(0) / exp.sum(0),
            "lo": np.nanpercentile(boot, 2.5, axis=0),
            "hi": np.nanpercentile(boot, 97.5, axis=0),
            "applications": X["project_num"].nunique(),
            "pairs": int(f.sum()),
        }
    )


def mean_position(X: pd.DataFrame, flag: str) -> dict:
    bm = X.groupby(["project_num", "band"])["pct"].transform("mean")
    F = X[X[flag]]
    d = (F["pct"] - bm[F.index]).groupby(F["agenda"]).agg(["sum", "size"])
    W = boot_counts(len(d))
    boot = (W @ d["sum"].values) / (W @ d["size"].values)
    return {
        "mean_position": F["pct"].mean(),
        "expected_position": bm[F.index].mean(),
        "diff_lo": np.nanpercentile(boot, 2.5),
        "diff_hi": np.nanpercentile(boot, 97.5),
    }


both = P[P["sim_rcdc"].notna() & P["sim_specter2"].notna()]
rob = []
for m, band, lab in (("sim_rcdc", "awards", "rcdc"), ("sim_specter2", "papers", "specter2_same_pairs")):
    X = ranked(both, m, band)
    for flag in ("co20", "inst_only", "visible"):
        e = enrichment(X, flag)
        mp = mean_position(X, flag)
        row = {
            "measure": lab,
            "flag": flag,
            **{
                f"top{k}_{c}": e.loc[e["k"] == k, c].iloc[0]
                for k in (1, 3)
                for c in ("ratio", "lo", "hi", "observed", "expected")
            },
            "applications": int(e["applications"].iloc[0]),
            "pairs": int(e["pairs"].iloc[0]),
            **mp,
        }
        rob.append(row)
        say(
            f"{lab} {flag}: top1 {row['top1_ratio']:.2f} ({row['top1_lo']:.2f}-{row['top1_hi']:.2f}) | top3 "
            f"{row['top3_ratio']:.2f} | position {mp['mean_position']:.1f} vs {mp['expected_position']:.1f} "
            f"| pairs {row['pairs']} on {row['applications']} applications"
        )
pd.DataFrame(rob).to_csv(OUT / "robustness.csv", index=False)
say(
    f"ranked applications (>= 5 standing reviewers with both scores) {X['project_num'].nunique()} | median "
    f"reviewers per application {X.groupby('project_num').size().median():.0f}"
)
sp_corr = (
    both.groupby("project_num")
    .apply(lambda d: d["sim_rcdc"].corr(d["sim_specter2"], method="spearman") if len(d) >= 5 else np.nan)
    .dropna()
)
say(
    f"within-application Spearman correlation of RCDC and SPECTER2 fit scores: median {sp_corr.median():.2f} "
    f"(IQR {sp_corr.quantile(0.25):.2f}-{sp_corr.quantile(0.75):.2f})"
)


# ---------------------------------------------------------------- panel fit under RCDC
def top3(x: np.ndarray) -> float:
    return float(x[:3].mean()) if len(x) >= 3 else np.nan


Q = P[P["sim_rcdc"].notna()].copy()
Q["n"] = Q.groupby("project_num")["sim_rcdc"].transform("size")
Q = Q[Q["n"] >= 5].sort_values(["project_num", "sim_rcdc"], ascending=[True, False])
rows = []
for pn, X in Q.groupby("project_num", sort=False):
    s_ = X["sim_rcdc"].to_numpy()
    el, cid, vis = X["eligible_g"].to_numpy(), X["unit"].to_numpy(), X["visible"].to_numpy()
    before = top3(s_[el])
    after = np.nan
    if el.any():
        t = int(np.flatnonzero(el)[0])
        gone = (cid == cid[t]) if cid[t] else (np.arange(len(s_)) == t)
        after = top3(s_[el & ~gone])
    rows.append(
        {
            "project_num": pn,
            "sd": s_.std(ddof=1),
            "med": np.median(s_),
            "before": before,
            "after": after,
            "all": top3(s_),
            "rule": top3(s_[~vis]),
            "flags_top3": bool(vis[:3].any()),
        }
    )
F = pd.DataFrame(rows)
F["gaming_loss"] = (F["before"] - F["after"]) / F["sd"]
F["margin"] = (F["before"] - F["med"]) / F["sd"]
F["share"] = (F["before"] - F["after"]) / (F["before"] - F["med"])
F["rule_loss"] = (F["all"] - F["rule"]) / F["sd"]
F.to_parquet(OUT / "panel_fit_rcdc.parquet", index=False)


def dist(s: pd.Series) -> str:
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    q = s.quantile([0.25, 0.5, 0.75, 0.9])
    return f"n {len(s)} | median {q[0.5]:.2f} | p25 {q[0.25]:.2f} | p75 {q[0.75]:.2f} | p90 {q[0.9]:.2f}"


say("RCDC gaming fit loss (roster SD): " + dist(F["gaming_loss"]))
say("RCDC panel fit above the roster median (roster SD): " + dist(F["margin"]))
say(
    "RCDC gaming loss as a share of that margin: "
    + dist(F["share"])
    + f" | more than half {100 * (F['share'].dropna() > 0.5).mean():.1f}%"
)
say(
    f"RCDC rule as written flags one of the three best-fitting: {100 * F['flags_top3'].mean():.1f}% | fit "
    "loss there: " + dist(F.loc[F["flags_top3"], "rule_loss"])
)

# ---------------------------------------------------------------- study-section recovery within the IRG
V = pd.read_csv(WORK_OUT / "validate_v1.csv")
V = V[V["measure"] == "specter2"]
meetings = cc.load_meetings()
a = cc.load_awards(ror, meetings).set_index("project_num")
irg = pd.read_csv(IN / "section_irg.csv").set_index("code")["irg"].to_dict()
mt = meetings[~meetings["ambiguous"]].copy()
mt["date"] = pd.to_datetime(mt["date"])
std = r[~r["temp"]]
vrows = []
for (cyc, cy), vg in V.groupby(["cyc", "cyc_year"]):
    mg = mt[(mt["cyc"] == cyc) & (mt["cyc_year"] == cy)]
    codes = mg.set_index("agenda")["code"].to_dict()
    mdate = mg.set_index("agenda")["date"].to_dict()
    rv = std[std["agenda"].isin(codes)][["agenda", "person", "ror", "last_first", "cid"]].reset_index(
        drop=True
    )
    revs = [
        awards_of(lf, c, mdate[ag])
        for lf, c, ag in zip(rv["last_first"], rv["cid"], rv["agenda"], strict=False)
    ]
    apps = [p for p in vg["project_num"] if p in a.index]
    sim, _ = score_block(apps, revs)
    ag_of = rv["agenda"].values
    for i, pn in enumerate(apps):
        ap = a.loc[pn]
        tie = ((rv["ror"].values == ap["org_ror"]) & (ap["org_ror"] != "")) | rv["last_first"].isin(
            ap["pi_names"]
        ).values
        v_ = np.where(tie, np.nan, sim[i])
        sec = {}
        for ag in codes:
            x = v_[ag_of == ag]
            x = np.sort(x[~np.isnan(x)])[::-1]
            if len(x) >= 3:
                sec[codes[ag]] = x[:5].mean()
        if ap["srg_key"] not in sec:
            continue
        order = sorted(sec, key=lambda c: -sec[c])
        gg = irg.get(ap["srg_key"])
        same = [c for c in order if irg.get(c) == gg] if gg else []
        vrows.append(
            {
                "project_num": pn,
                "rank": order.index(ap["srg_key"]) + 1,
                "n_sections": len(order),
                "rank_irg": same.index(ap["srg_key"]) + 1 if len(same) >= 2 else np.nan,
                "n_irg": len(same) if len(same) >= 2 else np.nan,
            }
        )
VR = pd.DataFrame(vrows)
VR.to_csv(OUT / "validate_v1_rcdc.csv", index=False)
y = VR.dropna(subset=["rank_irg"])
vs = V.set_index("project_num").loc[y["project_num"]].dropna(subset=["rank_irg"])
say(
    f"section recovery within IRG, RCDC: applications {len(y)} | first "
    f"{100 * (y['rank_irg'] == 1).mean():.1f}% | MRR {(1 / y['rank_irg']).mean():.3f} | "
    f"chance first {100 * (1 / y['n_irg']).mean():.1f}% | SPECTER2 on the same applications: first "
    f"{100 * (vs['rank_irg'] == 1).mean():.1f}%, MRR {(1 / vs['rank_irg']).mean():.3f} (n {len(vs)})"
)
say(
    f"section recovery over all sections, RCDC: applications {len(VR)} | first "
    f"{100 * (VR['rank'] == 1).mean():.1f}% | median sections {VR['n_sections'].median():.0f}"
)
(OUT / "summary.txt").write_text("\n".join(log) + "\n")
