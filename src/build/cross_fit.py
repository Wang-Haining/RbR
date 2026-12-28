"""Fit loss from gaming, with one fit score choosing the reviewers and the other measuring them.

    [UNIT=school] uv run python -I src/build/cross_fit.py

Pairs with both a SPECTER2 and an RCDC fit score, applications with at least five such standing reviewers.
Score A ranks the eligible reviewers: its best is the target, its best three are the panel before, and its
best three after the target's institution leaves are the panel after. Score B measures both panels. The loss
is the difference in mean B, in SD of B among the application's scored standing reviewers. A = B gives the
usual fit loss on the same pairs.

Writes out/panel_fit/cross_fit.csv. With UNIT=school (school_rule.py, out/school_rule/units.parquet) a
reviewer at the applicant institution whom the school rule does not tie is eligible and the reviewers who
leave with the target are those of its unit; writes out/panel_fit_school/cross_fit.csv.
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

R = pd.read_parquet(WORK_OUT / f"rcdc{SFX}" / "pairs_rcdc.parquet")[
    ["agenda", "project_num", "person", "sim_rcdc"]
].drop_duplicates(["agenda", "project_num", "person"])
P = P.merge(R, on=["agenda", "project_num", "person"], how="left")
S = P[~P["temp"] & P["sim_specter2"].notna() & P["sim_rcdc"].notna()].copy()
S["n"] = S.groupby("project_num")["sim_specter2"].transform("size")
S = S[S["n"] >= 5]
M = {"specter2": "sim_specter2", "rcdc": "sim_rcdc"}
rows = []
for pn, X in S.groupby("project_num", sort=False):
    el = X["eligible_g"].to_numpy()
    cid = X["rev_cid"].to_numpy()
    v = {k: X[c].to_numpy() for k, c in M.items()}
    sd = {k: v[k].std(ddof=1) for k in M}
    r = {"project_num": pn}
    for a in M:
        o = np.argsort(-v[a], kind="stable")
        oe = o[el[o]]
        if len(oe) == 0:
            continue
        t = oe[0]
        gone = (cid == cid[t]) if cid[t] else (np.arange(len(el)) == t)
        left = oe[~gone[oe]]
        if len(oe) < 3 or len(left) < 3:
            continue
        for b in M:
            r[f"{a}>{b}"] = (v[b][oe[:3]].mean() - v[b][left[:3]].mean()) / sd[b] if sd[b] > 0 else np.nan
    rows.append(r)
A = pd.DataFrame(rows)
out = []
for c in [c for c in A.columns if ">" in c]:
    x = A[c].dropna()
    q = x.quantile([0.25, 0.5, 0.75])
    out.append(
        {
            "select": c.split(">")[0],
            "measure": c.split(">")[1],
            "n": len(x),
            "median": q[0.5],
            "p25": q[0.25],
            "p75": q[0.75],
            "mean": x.mean(),
            "pct_positive": 100 * (x > 0).mean(),
        }
    )
OX = pd.DataFrame(out)
OX.to_csv(OUT / "cross_fit.csv", index=False)
print(OX.round(4).to_string(index=False))
