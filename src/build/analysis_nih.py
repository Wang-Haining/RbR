"""Who the rule excludes at NIH: enrichment of conflicts among the highest-fit reviewers, and the summary tables.

    [COPI=B|A] [UNIT=school] uv run python -I src/build/analysis_nih.py tfidf | specter2 | medcpt | auto

The argument is the main measure of fit; auto takes the measure with the highest mean reciprocal rank in
recovering the true study section among sections of the same review group (out/validate_v1.csv), the main
validation check.

Reads out/pairs_full.parquet (and in/grant_ties_full.parquet if present). Writes out/analysis/*.csv and
summary.txt. Random baseline: inside each application's scored standing roster, the flagged reviewers are
spread at random among reviewers of the same paper-count band (fifths of the number of profile papers over all
scored application-reviewer pairs); expectations are exact, intervals come from resampling meetings (2,000
draws), since applications at one meeting share a roster.

UNIT=school counts the institutional tie by school: a reviewer at an institution of the applicant team is
not tied when the reviewer's school and those of the team members there are known and differ
(out/school_rule/ties.parquet from school_rule.py). Outputs go to out/analysis_nih{SFX}_school."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from copi_inst import SFX  # noqa: E402  ("" for the baseline rule, _B or _A for the label sets)

from paths import IN  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

UNIT = os.environ.get("UNIT", "")
OUT = WORK_OUT / (f"analysis_nih{SFX}" + ("_" + UNIT if UNIT else ""))
OUT.mkdir(parents=True, exist_ok=True)
PRIMARY = sys.argv[1] if len(sys.argv) > 1 else "auto"
rng = np.random.default_rng(42)
log = []
if PRIMARY == "auto":
    V1 = pd.read_csv(WORK_OUT / "validate_v1.csv").dropna(subset=["rank_irg"])
    mrr = (1 / V1["rank_irg"]).groupby(V1["measure"]).mean()
    PRIMARY = mrr.idxmax()
    log.append(
        "primary measure by within-group section recovery (MRR): "
        + ", ".join(f"{k} {v:.3f}" for k, v in mrr.items())
        + f" -> {PRIMARY}"
    )


def boot_counts(n: int, B: int = 2000) -> np.ndarray:
    """Resampling weights: row b counts how often each unit is drawn in bootstrap sample b.

    A fixed seed per call, so the same units always get the same interval wherever a table repeats a
    number."""
    return np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)


P = pd.read_parquet(WORK_OUT / "pairs_full.parquet")
gt = IN / "grant_ties_full.parquet"
if gt.exists():
    g = pd.read_parquet(gt)[["project_num", "person", "c_grant"]].drop_duplicates(["project_num", "person"])
    P = P.merge(g, on=["project_num", "person"], how="left")
P["c_grant"] = P.get("c_grant", pd.Series(False, index=P.index)).fillna(False).astype(bool)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
# an award cannot be reviewed after its budget period began: such placements are wrong and leave the study
bs = (
    pd.read_parquet(IN / "awards.parquet", columns=["project_num", "budget_start"])
    .drop_duplicates("project_num")
    .set_index("project_num")["budget_start"]
)
late = set(P.loc[pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(bs)), "project_num"])
P = P[~P["project_num"].isin(drop | late)].copy()
P["year"] = pd.to_datetime(P["mdate"]).dt.year
P["co20"] = P["c_co"] & (P["co_min_auth"] <= 20)
P["collab"] = P["co20"] | P["c_grant"]
P["inst_any"] = P["c_inst_org"]  # any institution match, including city/state-based ones (sensitivity)
P["inst"] = (
    P["c_inst_org"] & (P["rev_ror_rule"] == "ror") & (P["app_ror_rule"] == "ror")
)  # both sides matched by ROR itself
P["inst_ror"] = P["inst"]
# NIH's institution clause: the reviewer is from the same institution (or institutional component) as the PI
# or another person with a major role. Institutions: roster strings and RePORTER organizations joined through
# people listed in both (in/canon.json), plus matches the ROR affiliation service chose on both sides within
# one state; separate campuses in different states stay separate. PIs: the applicant organization and every
# co-PI's institution (in/app_inst.parquet).
import json  # noqa: E402

_canon = json.loads((IN / "canon.json").read_text())
_ros = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("").drop_duplicates(["agenda", "person"])
_rk = (_ros["institution"] + ", " + _ros["city"] + ", " + _ros["state"]).str.replace(
    r"(, )+$", "", regex=True
)
_ix = pd.MultiIndex.from_arrays([_ros["agenda"].values, _ros["person"].values])
_rc = pd.Series(_rk.map(lambda k: _canon.get("R:" + k, "")).values, index=_ix)
_rs = pd.Series(_ros["state"].values, index=_ix)
_pix = pd.MultiIndex.from_arrays([P["agenda"].astype(str).values, P["person"].values])
P["rev_cid"] = _rc.reindex(_pix).fillna("").values
P["rev_state"] = _rs.reindex(_pix).fillna("").values
_aw = (
    pd.read_parquet(IN / "awards.parquet", columns=["project_num", "org_state"])
    .drop_duplicates("project_num")
    .set_index("project_num")["org_state"]
)
P["app_state"] = P["project_num"].map(_aw).fillna("")
_ai = pd.read_parquet(IN / f"app_inst{SFX}.parquet")
P["app_cid"] = P["project_num"].map(_ai.set_index("project_num")["cid"]).fillna("")
_pc = _ai[["project_num", "pi_cids"]].explode("pi_cids").dropna()
_pcs = pd.MultiIndex.from_arrays([_pc["project_num"].values, _pc["pi_cids"].values])
L1 = (P["rev_cid"] != "") & (P["rev_cid"] == P["app_cid"])
L2 = L1 | (P["inst_ror"] & (P["rev_state"] == P["app_state"]))
L3 = L2 | (
    (P["rev_cid"] != "")
    & pd.MultiIndex.from_arrays([P["project_num"].values, P["rev_cid"].values]).isin(_pcs)
)
P["inst"] = L3
P["inst_any"] = P["inst"] | P["c_inst_org"]  # wider: adds ROR matches by city and state and across states
if UNIT == "school":
    _k = pd.read_parquet(WORK_OUT / "school_rule" / "ties.parquet", columns=["project_num", "person", "hi"])
    _free = pd.MultiIndex.from_frame(_k.loc[~_k["hi"], ["project_num", "person"]])
    _free = pd.MultiIndex.from_arrays([P["project_num"].values, P["person"].values]).isin(_free)
    log.append(
        f"school rule: same-institution seats {int(P['inst'].sum())}, of them not tied by school "
        f"{int((P['inst'] & _free).sum())} (standing {int((P['inst'] & _free & ~P['temp']).sum())})"
    )
    P["inst"], P["inst_any"] = P["inst"] & ~_free, P["inst_any"] & ~_free
_st = ~P["temp"]
_layers = {
    "ROR both sides (v5)": P["inst_ror"],
    "L1 applicant organization, people-linked": L1,
    "L2 + ROR same state": L2,
    "L3 + co-PI institutions (NIH)": L3,
}
_lay = []
for _k, _v in _layers.items():
    _lay.append(
        f"{_k}: standing seats {int((_v & _st).sum())}, applications "
        f"{100 * _v[_st].groupby(P.loc[_st, 'project_num']).any().mean():.1f}%"
    )
log.append("institution flag layers | " + " | ".join(_lay))
P["inst_only"] = P["inst"] & ~P["collab"]
P["strict"] = P["inst"] | P["collab"]
P["strict_any"] = (
    P["inst_any"] | P["collab"]
)  # any visible tie, used wherever a reviewer must be free of ties
P["same_school"] = (
    P["inst"] & (P["rev_school"] != "") & (P["app_school"] != "") & (P["rev_school"] == P["app_school"])
)
P["diff_school"] = (
    P["inst"] & (P["rev_school"] != "") & (P["app_school"] != "") & (P["rev_school"] != P["app_school"])
)
P["unk_school"] = P["inst"] & ~P["same_school"] & ~P["diff_school"]
S = P[~P["temp"]].copy()
log.append(
    f"applications {P['project_num'].nunique()} (dropped, PI is a standing member: {len(drop)}; meeting on "
    f"or after budget start: {len(late - drop)}) | meetings {P['agenda'].nunique()} | sections "
    f"{P['srg'].nunique()} | "
    f"standing seats {len(S)} | temporary seats {int(P['temp'].sum())}"
)
log.append(
    f"standing seats matched to OpenAlex {S['matched'].mean():.3f} | scored: "
    + ", ".join(f"{m} {S[f'sim_{m}'].notna().mean():.3f}" for m in ("tfidf", "specter2", "medcpt"))
)


def ranked(df: pd.DataFrame, m: str) -> pd.DataFrame:
    X = df[df[f"sim_{m}"].notna()].copy()
    X["n"] = X.groupby("project_num")[f"sim_{m}"].transform("size")
    X = X[X["n"] >= 5]
    X["rank"] = X.groupby("project_num")[f"sim_{m}"].rank(ascending=False, method="first")
    X["pct"] = 100 * (X["rank"] - 1) / (X["n"] - 1)
    X["band"] = pd.qcut(X["n_prof"].rank(method="first"), 5, labels=False)
    return X


def enrichment(X: pd.DataFrame, flag: str, ks=range(1, 11), B=2000):
    """Observed and expected flagged seats in the top k, expected under random placement within paper-count
    bands."""
    X = X[X.groupby("project_num")[flag].transform("any")]
    if X.empty:
        return pd.DataFrame()
    apps = X["project_num"].astype("category")
    code = apps.cat.codes.values.astype(np.int64)
    n_app = len(apps.cat.categories)
    obs = np.zeros((n_app, len(ks)))
    exp = np.zeros((n_app, len(ks)))
    exp_plain = np.zeros((n_app, len(ks)))
    f = X[flag].values.astype(float)
    band_key = code * 10 + X["band"].values
    f_band = pd.Series(f).groupby(band_key).transform("sum").values
    n_band = pd.Series(np.ones(len(X))).groupby(band_key).transform("sum").values
    f_app = pd.Series(f).groupby(code).transform("sum").values
    n_app_v = X.groupby("project_num", observed=True)["n"].transform("first").values
    mcode = X["agenda"].astype("category").cat.codes.values
    n_meet = int(mcode.max()) + 1
    obs, exp, exp_plain = (
        np.zeros((n_meet, len(ks))),
        np.zeros((n_meet, len(ks))),
        np.zeros((n_meet, len(ks))),
    )
    for j, k in enumerate(ks):
        top = (X["rank"].values <= k).astype(float)
        obs[:, j] = np.bincount(mcode, weights=f * top, minlength=n_meet)
        exp[:, j] = np.bincount(mcode, weights=top * f_band / n_band, minlength=n_meet)
        exp_plain[:, j] = np.bincount(mcode, weights=top * f_app / n_app_v, minlength=n_meet)
    W = boot_counts(n_meet, B)
    ratio = obs.sum(0) / exp.sum(0)
    boot = (W @ obs) / (W @ exp)
    return pd.DataFrame(
        {
            "k": list(ks),
            "observed": obs.sum(0),
            "expected": exp.sum(0),
            "ratio": ratio,
            "lo": np.nanpercentile(boot, 2.5, axis=0),
            "hi": np.nanpercentile(boot, 97.5, axis=0),
            "expected_unstratified": exp_plain.sum(0),
            "ratio_unstratified": obs.sum(0) / exp_plain.sum(0),
            "applications": n_app,
        }
    )


def mean_position(X: pd.DataFrame, flag: str, B=2000):
    """Observed mean position of flagged seats, and the expected mean position under random placement within
    paper-count bands."""
    band_mean = X.groupby(["project_num", "band"])["pct"].transform("mean")
    F = X[X[flag]]
    if F.empty:
        return {}
    d = (F["pct"] - band_mean[F.index]).groupby(F["agenda"]).agg(["sum", "size"])
    W = boot_counts(len(d), B)
    boot = (W @ d["sum"].values) / (W @ d["size"].values)
    return {
        "seats": len(F),
        "applications": F["project_num"].nunique(),
        "mean_position": F["pct"].mean(),
        "expected_position": band_mean[F.index].mean(),
        "difference": F["pct"].mean() - band_mean[F.index].mean(),
        "diff_lo": np.nanpercentile(boot, 2.5),
        "diff_hi": np.nanpercentile(boot, 97.5),
    }


rob = []
for m in ("tfidf", "specter2", "medcpt"):
    X = ranked(S, m)
    for flag in (
        "co20",
        "collab",
        "inst",
        "inst_any",
        "inst_only",
        "strict",
        "same_school",
        "diff_school",
        "unk_school",
    ):
        e = enrichment(X, flag, ks=(1, 3, 5))
        mp = mean_position(X, flag)
        if e.empty or not mp:
            continue
        rob.append(
            {
                "measure": m,
                "flag": flag,
                **mp,
                **{f"top{k}_ratio": e.loc[e["k"] == k, "ratio"].iloc[0] for k in (1, 3, 5)},
                **{f"top{k}_lo": e.loc[e["k"] == k, "lo"].iloc[0] for k in (1, 3, 5)},
                **{f"top{k}_hi": e.loc[e["k"] == k, "hi"].iloc[0] for k in (1, 3, 5)},
                "top1_ratio_unstratified": e.loc[e["k"] == 1, "ratio_unstratified"].iloc[0],
            }
        )
pd.DataFrame(rob).to_csv(OUT / "robustness_by_measure.csv", index=False)

X = ranked(S, PRIMARY)
pd.concat(
    [
        enrichment(X, "co20").assign(series="coauthor <= 20 authors"),
        enrichment(X, "inst_only").assign(series="same institution only"),
    ]
).to_csv(OUT / "fig_enrichment.csv", index=False)

# layers: closest-position ratio for reviewers whose only visible tie is the institution, and for all
# same-institution reviewers
for _k, _v in _layers.items():
    _f = _v.reindex(X.index).fillna(False).astype(bool)
    _e = enrichment(X.assign(_f=_f & ~X["collab"]), "_f", ks=(1,))
    _a = enrichment(X.assign(_f=_f), "_f", ks=(1,))
    log.append(
        f"layer {_k}: institution only top1 {_e['ratio'].iloc[0]:.3f} "
        f"({_e['lo'].iloc[0]:.3f}-{_e['hi'].iloc[0]:.3f}), applications {int(_e['applications'].iloc[0])}; "
        f"all same-institution top1 {_a['ratio'].iloc[0]:.3f} ({_a['lo'].iloc[0]:.3f}-{_a['hi'].iloc[0]:.3f})"
    )

# H2: the same reviewer, collaborator's application vs other applications at the meeting with no visible tie
none = (
    X[~X["c_co"] & ~X["inst_any"] & ~X["c_grant"]].groupby(["agenda", "person"])["pct"].mean().rename("other")
)
H = X[X["co20"]].join(none, on=["agenda", "person"]).dropna(subset=["other"])
d = (H["other"] - H["pct"]).groupby(H["person"]).agg(["sum", "size"])
W = boot_counts(len(d))
boot = (W @ d["sum"].values) / (W @ d["size"].values)
h2 = {
    "seats": len(H),
    "reviewers": H["person"].nunique(),
    "own": H["pct"].mean(),
    "other": H["other"].mean(),
    "difference": (H["other"] - H["pct"]).mean(),
    "lo": np.nanpercentile(boot, 2.5),
    "hi": np.nanpercentile(boot, 97.5),
}
pd.DataFrame([h2]).to_csv(OUT / "h2.csv", index=False)

# scale
g = S.groupby("project_num")
scale = {
    f: 100 * g[f].any().mean()
    for f in ("strict", "strict_any", "inst", "inst_any", "collab", "co20", "c_co", "c_grant")
}
scale_year = (
    S.groupby(["year", "project_num"])[["strict", "inst", "co20", "c_co"]].any().groupby("year").mean() * 100
)
scale_year.to_csv(OUT / "scale_by_year.csv")
top = X[X["rank"] == 1].set_index("project_num")["strict"]
e1 = enrichment(X, "strict", ks=(1,))
closest = {
    "closest_flagged_%": 100 * top.mean(),
    "expected_%": 100 * e1["expected"].iloc[0] / X["project_num"].nunique(),
    "applications_ranked": X["project_num"].nunique(),
}

# replacement: when the closest standing reviewer is flagged, is a temporary reviewer with no visible tie at
# least as close
A = P[P[f"sim_{PRIMARY}"].notna() & P["temp"] & ~P["strict_any"] & ~P["pi_is_reviewer"]]
best_free_temp = A.groupby("project_num")[f"sim_{PRIMARY}"].max()
lost = X[(X["rank"] == 1) & X["strict"]].set_index("project_num")[f"sim_{PRIMARY}"]
bt = best_free_temp.reindex(lost.index)
kept = X[(X["rank"] == 1) & ~X["strict"]].set_index("project_num")[
    f"sim_{PRIMARY}"
]  # comparator: closest standing reviewer not flagged
bk = best_free_temp.reindex(kept.index)
repl = {
    "closest_flagged": len(lost),
    "temporary_as_close": int((bt >= lost).sum()),
    "temporary_as_close_%": 100 * (bt >= lost).mean(),
    "no_scored_free_temporary": int(bt.isna().sum()),
    "free_temporary_less_close": int((bt < lost).sum()),
    "closest_coauthor": int(X.loc[(X["rank"] == 1) & X["co20"], "project_num"].nunique()),
    "closest_not_flagged": len(kept),
    "temporary_as_close_unflagged_%": 100 * (bk >= kept).mean(),
}

# threshold curve
rows = []
for T in (5, 10, 20, 50, 100, None):
    fl = S["c_co"] & (S["co_min_auth"] <= T) if T else S["c_co"]
    Xi = X.assign(f=(X["c_co"] & (X["co_min_auth"] <= T)) if T else X["c_co"])
    e = enrichment(Xi, "f", ks=(1,))
    mp = mean_position(Xi, "f")
    rows.append(
        {
            "threshold": T if T else "none",
            "applications_%": 100 * fl.groupby(S["project_num"]).any().mean(),
            "seats": int(fl.sum()),
            "mean_position": mp.get("mean_position"),
            "expected_position": mp.get("expected_position"),
            "top1_ratio": e["ratio"].iloc[0] if len(e) else np.nan,
        }
    )
pd.DataFrame(rows).to_csv(OUT / "threshold_curve.csv", index=False)

# author-count bands: coauthors whose smallest shared paper falls in (lo, hi] authors, each band on its own
rows = []
for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, np.inf)):
    Xi = X.assign(f=X["c_co"] & (X["co_min_auth"] > lo) & (X["co_min_auth"] <= hi))
    e = enrichment(Xi, "f", ks=(1,))
    mp = mean_position(Xi, "f")
    rows.append(
        {
            "band": f"{lo}-{hi}",
            **mp,
            "top1_ratio": e["ratio"].iloc[0],
            "top1_lo": e["lo"].iloc[0],
            "top1_hi": e["hi"].iloc[0],
        }
    )
tb = pd.DataFrame(rows)
tb.to_csv(OUT / "threshold_bands.csv", index=False)
log.append(
    "coauthor pairs whose smallest shared paper has one author: "
    f"{int((S['c_co'] & (S['co_min_auth'] <= 1)).sum())}"
)
log.append(
    "author-count bands (smallest shared paper): "
    + "; ".join(
        f"{r.band} seats {r.seats} position {r.mean_position:.1f} vs {r.expected_position:.1f} top1 "
        f"{r.top1_ratio:.2f}"
        for r in tb.itertuples()
    )
)

# by section: top-3 enrichment of coauthors, sections with at least 20 flagged seats
sec = []
for s, Xs in X.groupby("srg"):
    if Xs["co20"].sum() >= 20:
        e = enrichment(Xs, "co20", ks=(3,))
        sec.append(
            {
                "section": s,
                "seats": int(Xs["co20"].sum()),
                "top3_ratio": e["ratio"].iloc[0],
                "lo": e["lo"].iloc[0],
                "hi": e["hi"].iloc[0],
            }
        )
pd.DataFrame(sec).to_csv(OUT / "by_section.csv", index=False)

n_any = {f"{f}_n": int(g[f].any().sum()) for f in ("strict",)}
pd.DataFrame(
    [
        {
            **scale,
            **n_any,
            "applications": int(S["project_num"].nunique()),
            **closest,
            **repl,
            "primary": PRIMARY,
        }
    ]
).to_csv(OUT / "headline.csv", index=False)
log.append("scale (% of applications, standing): " + ", ".join(f"{k} {v:.1f}" for k, v in scale.items()))
log.append(
    f"closest flagged {closest['closest_flagged_%']:.1f}% (expected {closest['expected_%']:.1f}%) | "
    "replacement: " + ", ".join(f"{k} {float(v):.1f}" for k, v in repl.items())
)
log.append("H2: " + ", ".join(f"{k} {float(v):.2f}" for k, v in h2.items()))
log.append(
    f"sections with >=20 coauthor seats {len(sec)}; top-3 ratio above 1 in "
    f"{sum(r['top3_ratio'] > 1 for r in sec)}, lower bound above 1 in {sum(r['lo'] > 1 for r in sec)}"
)
(OUT / "summary.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
