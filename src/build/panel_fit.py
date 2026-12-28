"""Panel fit, and the fit loss from gaming against the fit loss from the rule as written.

    COPI=B uv run python -I src/build/panel_fit.py

An application's panel fit is the mean SPECTER2 fit score of the three best-fitting scored standing reviewers
who are eligible to review it. Fit losses are in standard deviations of fit score among the application's
scored standing reviewers (the roster SD), over ranked applications (at least five scored standing reviewers).

Gaming. Eligible reviewers have no fixed tie and no wider institution match: no shared institution with the
applicant organization (people-linked canonical match or any ROR match), no coauthored paper with at most 20
authors, no shared grant, no name match with a PI (as untied_A in strategic_full.py). The target is the
best-fitting eligible reviewer. Gaming forces the recusal of every standing reviewer at the target's canonical
institution, or of the target alone when its institution is not linked. Fit loss = panel fit before minus
panel fit after.

Rule as written. Panel fit over all scored standing reviewers minus panel fit over those without a visible tie
(any PI's institution, coauthored paper with at most 20 authors, shared grant), as in analysis_nih.py.

Writes out/panel_fit/summary.txt and panel_fit_by_application.parquet. With UNIT=school (school_rule.py,
out/school_rule/units.parquet) a reviewer at the applicant institution whom the school rule does not tie is
eligible and the reviewers who leave with the target are those of its unit; writes out/panel_fit_school/.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from copi_inst import SFX  # noqa: E402  ("" for the baseline rule, _B or _A for the label sets)

from paths import IN  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

OUT = WORK_OUT / f"panel_fit{SFX}"
OUT.mkdir(parents=True, exist_ok=True)
log = []

P = pd.read_parquet(WORK_OUT / "pairs_full.parquet")
g = pd.read_parquet(IN / "grant_ties_full.parquet")[["project_num", "person", "c_grant"]].drop_duplicates(
    ["project_num", "person"]
)
P = P.merge(g, on=["project_num", "person"], how="left")
P["c_grant"] = P["c_grant"].fillna(False).astype(bool)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
bs = (
    pd.read_parquet(IN / "awards.parquet", columns=["project_num", "budget_start"])
    .drop_duplicates("project_num")
    .set_index("project_num")["budget_start"]
)
late = set(P.loc[pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(bs)), "project_num"])
P = P[~P["project_num"].isin(drop | late)].copy()
P["co20"] = P["c_co"] & (P["co_min_auth"] <= 20)

# institution flags, as in analysis_nih.py
canon = json.loads((IN / "canon.json").read_text())
ros = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("").drop_duplicates(["agenda", "person"])
rk = (ros["institution"] + ", " + ros["city"] + ", " + ros["state"]).str.replace(r"(, )+$", "", regex=True)
ix = pd.MultiIndex.from_arrays([ros["agenda"].values, ros["person"].values])
rc = pd.Series(rk.map(lambda k: canon.get("R:" + k, "")).values, index=ix)
rs = pd.Series(ros["state"].values, index=ix)
pix = pd.MultiIndex.from_arrays([P["agenda"].astype(str).values, P["person"].values])
P["rev_cid"] = rc.reindex(pix).fillna("").values
P["rev_state"] = rs.reindex(pix).fillna("").values
aw = (
    pd.read_parquet(IN / "awards.parquet", columns=["project_num", "org_state"])
    .drop_duplicates("project_num")
    .set_index("project_num")["org_state"]
)
P["app_state"] = P["project_num"].map(aw).fillna("")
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
P["visible"] = L3 | P["co20"] | P["c_grant"]
P["eligible_g"] = ~(L1 | P["c_inst_org"] | P["co20"] | P["c_grant"] | P["pi_is_reviewer"])
UNIT = os.environ.get("UNIT", "")
if UNIT == "school":
    # school_rule.py (out/school_rule/units.parquet): a reviewer at the applicant institution whom the school
    # rule does not tie is eligible, and the reviewers who leave with the target are those of its unit
    _u = pd.read_parquet(WORK_OUT / "school_rule" / "units.parquet")
    _u = (
        _u[_u["kind"] == "meet"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    _k = pd.MultiIndex.from_frame(P[["project_num", "person"]])
    _uid = _u["uid"].reindex(_k).to_numpy(dtype=object)
    _na = pd.isna(_uid)
    _uid[_na] = P["rev_cid"].to_numpy(dtype=object)[_na]
    _tie = _u["tie"].reindex(_k).fillna(True).astype(bool).to_numpy()
    _other = (P["co20"] | P["c_grant"] | P["pi_is_reviewer"]).to_numpy(dtype=bool)
    P["eligible_g"] = P["eligible_g"].to_numpy(dtype=bool) | (L1.to_numpy(dtype=bool) & ~_tie & ~_other)
    P["rev_cid"] = _uid
    OUT = WORK_OUT / f"panel_fit{SFX}_school"
    OUT.mkdir(parents=True, exist_ok=True)
    del _u, _k, _uid, _na, _tie, _other

S = P[~P["temp"] & P["sim_specter2"].notna()].copy()
S["n"] = S.groupby("project_num")["sim_specter2"].transform("size")
S = S[S["n"] >= 5].sort_values(["project_num", "sim_specter2"], ascending=[True, False])
log.append(f"ranked applications {S['project_num'].nunique()} | scored standing seats {len(S)}")


def top3(x: np.ndarray) -> float:
    return float(x[:3].mean()) if len(x) >= 3 else np.nan


rows = []
for pn, X in S.groupby("project_num", sort=False):
    sim = X["sim_specter2"].to_numpy()
    sd, med = sim.std(ddof=1), np.median(sim)
    el = X["eligible_g"].to_numpy()
    cid = X["rev_cid"].to_numpy()
    vis = X["visible"].to_numpy()
    e_sim = sim[el]
    before = top3(e_sim)
    if el.any():
        t = int(np.flatnonzero(el)[0])
        gone = (cid == cid[t]) if cid[t] else (np.arange(len(sim)) == t)
        after = top3(sim[el & ~gone])
        n_gone = int(gone.sum())
        best_before, best_after = e_sim[0], (sim[el & ~gone][0] if (el & ~gone).any() else np.nan)
    else:
        after, n_gone, best_before, best_after = np.nan, 0, np.nan, np.nan
    rows.append(
        {
            "project_num": pn,
            "n": len(sim),
            "roster_sd": sd,
            "roster_median": med,
            "panel_before": before,
            "panel_after": after,
            "n_recused": n_gone,
            "best_before": best_before,
            "best_after": best_after,
            "panel_all": top3(sim),
            "panel_rule": top3(sim[~vis]),
            "rule_flags_top3": bool(vis[:3].any()),
        }
    )
A = pd.DataFrame(rows)
A["gaming_loss"] = (A["panel_before"] - A["panel_after"]) / A["roster_sd"]
A["gaming_margin"] = (A["panel_before"] - A["roster_median"]) / A["roster_sd"]
A["gaming_share"] = (A["panel_before"] - A["panel_after"]) / (A["panel_before"] - A["roster_median"])
A["gaming_loss_best"] = (A["best_before"] - A["best_after"]) / A["roster_sd"]
A["rule_loss"] = (A["panel_all"] - A["panel_rule"]) / A["roster_sd"]
A["rule_margin"] = (A["panel_all"] - A["roster_median"]) / A["roster_sd"]

lp = WORK_OUT / f"strategic{SFX}" / "loophole_by_application.parquet"
A = A.merge(pd.read_parquet(lp, columns=["project_num", "reachable"]), on="project_num", how="left")
A.to_parquet(OUT / "panel_fit_by_application.parquet", index=False)


def dist(s: pd.Series) -> str:
    s = s.dropna()
    q = s.quantile([0.25, 0.5, 0.75, 0.9])
    return (
        f"n {len(s)} | median {q[0.5]:.2f} | p25 {q[0.25]:.2f} | p75 {q[0.75]:.2f} | p90 {q[0.9]:.2f} | mean "
        f"{s.mean():.2f}"
    )


ok = A["gaming_loss"].notna()
log.append(
    f"gaming: applications with a target and three eligible reviewers left {int(ok.sum())} (dropped "
    f"{int((~ok).sum())})"
)
log.append("gaming fit loss (roster SD): " + dist(A["gaming_loss"]))
log.append("panel fit before, above the roster median (roster SD): " + dist(A["gaming_margin"]))
log.append(
    "gaming fit loss as a share of that margin: "
    + dist(A["gaming_share"])
    + f" | share of applications losing more than half {100 * (A.loc[ok, 'gaming_share'] > 0.5).mean():.1f}%"
)
for thr in (0.25, 0.5, 1.0):
    log.append(f"gaming fit loss above {thr} SD: {100 * (A.loc[ok, 'gaming_loss'] > thr).mean():.1f}%")
log.append("reviewers recused per gaming (target included): " + dist(A.loc[ok, "n_recused"].astype(float)))
log.append("best-fitting reviewer only, fit loss (roster SD): " + dist(A["gaming_loss_best"]))
log.append(
    "gaming fit loss, applications with an opportunity: "
    + dist(A.loc[A["reachable"].eq(True), "gaming_loss"])
)
okr = A["rule_loss"].notna()
log.append(
    f"rule as written: applications with three reviewers without a visible tie {int(okr.sum())} (dropped "
    f"{int((~okr).sum())})"
)
log.append("rule-as-written fit loss, all ranked applications (roster SD): " + dist(A["rule_loss"]))
log.append(
    f"rule flags a reviewer among the three best-fitting: {100 * A['rule_flags_top3'].mean():.1f}% of ranked "
    "applications"
)
log.append(
    "rule-as-written fit loss where it flags one of the three best-fitting: "
    + dist(A.loc[A["rule_flags_top3"], "rule_loss"])
)
log.append("panel fit over all, above the roster median (roster SD): " + dist(A["rule_margin"]))
(OUT / "summary.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
sys.exit(0)
