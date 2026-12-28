"""Can an applicant remove a standing reviewer through NIH's institution clause, and do funded applications
show it?

    [UNIT=school] [USE_PAST=1] [USE_ALL=1|USE_SYM=1] [COPI=B|A] uv run python -I src/build/strategic_full.py

Institutions are the canonical institutions of in/canon.json, which join roster strings to RePORTER
organization strings through people listed in both. Co-PI institutions come from copi_inst.py: by default the
latest contact-PI competing award (in/pi_org.parquet, FY2008-2026) dated before the application's due date
within five years; with COPI=B the reviewed labels (main analysis), with COPI=A high-confidence labels only.
Outputs go to out/strategic{SFX}, and with USE_PAST=1 to out/open/strategic{SFX}_past.

A (loophole size). For each ranked application, the target is the closest standing reviewer with no visible
tie. The target is reachable when its institution has an NIH PI, other than the application's PIs and the
meeting's standing members, with an award reviewed by the same study section and issued in the five years
before the due date. Reported with the same share for a randomly chosen untied standing member, how far the
closest remaining untied standing reviewer sits once every standing member at the target's institution leaves,
how many others leave with the target, and how often an actual co-PI already sits at the target's institution.

B (use). Units are institutions within an application with a co-PI at another known institution. Treated
institutions host an untied standing member of the reviewing meeting who also held a standing seat on the
section in the year before the due date. Comparison institutions host only untied members of the same section
who are absent from the reviewing meeting in any role: future members (first listing after the meeting, first
standing seat within two years) and past members (last listing more than a year before the due date, last
standing seat within three years of it). Only comparison members whose canonical institution is the same at
every listing within the window are used. An institution's closeness is that of its closest eligible member,
ranked against the reviewing meeting's scored standing members. The estimate is an application fixed-effects
linear probability model of a co-PI at the institution, with study-section bootstrap intervals.

UNIT=school (B only; outputs go to out/strategic{SFX}..._school). The unit is the school inside a multi-school
institution (school_units.py), at the same institutions. A reviewer's school is the one most often
named on the reviewer's roster lines at the institution up to the meeting, else that of the reviewer's own
awards there, for listed and comparison reviewers alike; reviewers of unknown school at an institution form
one unit. A co-PI at the institution counts for a unit unless both schools are known and differ (hit); hit_lo
counts only co-PIs whose school is known and is the unit's, and use_test_lo.csv is the model on units of known
school with hit_lo. Sizes are the PIs with an award record in the unit's school (the institution for a unit
of unknown school) over the same three fiscal years, from out/dept_rule/pi_dept.parquet."""

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402
import copi_inst as ci  # noqa: E402

from paths import IN, OUT_PAST  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

DRY = int(os.environ.get("COI_DRY", "0"))  # dry run: a few hundred targets, a few meetings, short bootstrap
SYM = (
    os.environ.get("USE_SYM", "") == "1"
)  # listed reviewers excluded by the same three ties as off-roster reviewers
ALL = (
    os.environ.get("USE_ALL", "") == "1"
)  # units for every funded application, with or without an outside co-PI
FY_ONLY = int(os.environ.get("USE_FY", "0"))  # with USE_ALL: one fiscal year
# USE_LEFT: also units for members listed 2 to 4 meetings before the reviewing meeting and never from it on
LEFT = os.environ.get("USE_LEFT", "") == "1"
# USE_PAST: off-roster members from the meeting's past only. Each member's listings are cut at the meeting
# before the rules apply, so a past member who returns later stays in, and the institution is read from
# listings before the meeting. No future arm. The meetings then run to the last one of the study.
PAST = os.environ.get("USE_PAST", "") == "1"
UNIT = os.environ.get("UNIT", "")  # "school": the use test with units and team members placed by school
A0_FAR, A0_NEAR = np.timedelta64(500, "D"), np.timedelta64(225, "D")
OUT = (OUT_PAST if PAST else WORK_OUT) / (
    ("strategic_dry" if DRY else "strategic")
    + ci.SFX
    + ("_sym" if SYM else "")
    + ("_all" if ALL else "")
    + ("_left" if LEFT else "")
    + ("_past" if PAST else "")
    + ("_" + UNIT if UNIT else "")
)
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = []
YEAR = pd.DateOffset(years=1)


def say(s: str) -> None:
    print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    log.append(s)


def lf_of(last: str, first: str) -> str:
    return f"{str(last).upper().strip()}|{(str(first).upper().split() or [''])[0]}"


CANON = json.loads((IN / "canon.json").read_text())
ror = cc.load_ror()
meetings = cc.load_meetings()
r = cc.load_rosters(ror)
r["rkey"] = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
r["cid"] = r["rkey"].map(lambda k: CANON.get("R:" + k, ""))
a = cc.load_awards(ror, meetings)
a["akey"] = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
a["cid"] = a["akey"].map(lambda k: CANON.get("A:" + k, ""))

# analytic sample, as in analysis_nih.py
P = pd.read_parquet(WORK_OUT / "pairs_full.parquet")
g = pd.read_parquet(IN / "grant_ties_full.parquet")[["project_num", "person", "c_grant"]].drop_duplicates(
    ["project_num", "person"]
)
P = P.merge(g, on=["project_num", "person"], how="left")
P["c_grant"] = P["c_grant"].fillna(False).astype(bool)
drop = set(P.loc[P["pi_is_reviewer"] & ~P["temp"], "project_num"])
bs = a.set_index("project_num")["budget_start"]
late = set(P.loc[pd.to_datetime(P["mdate"]) >= pd.to_datetime(P["project_num"].map(bs)), "project_num"])
P = P[~P["project_num"].isin(drop | late)].copy()
a = a[a["project_num"].isin(set(P["project_num"]))].copy()
rc = r.set_index(["agenda", "person"])["cid"]
P["cid"] = rc.reindex(pd.MultiIndex.from_arrays([P["agenda"], P["person"]])).fillna("").values
rk = r.set_index(["agenda", "person"])["rkey"]
P["rkey"] = rk.reindex(pd.MultiIndex.from_arrays([P["agenda"], P["person"]])).fillna("").values
P["app_cid"] = P["project_num"].map(a.set_index("project_num")["cid"])
P["c_inst_canon"] = (P["cid"] != "") & (P["cid"] == P["app_cid"])
P["co20"] = P["c_co"] & (P["co_min_auth"] <= 20)
P["untied_A"] = ~(P["c_inst_org"] | P["c_inst_canon"] | P["co20"] | P["c_grant"] | P["pi_is_reviewer"])
P["tied_B"] = P["c_inst_org"] | P["c_inst_canon"] | P["c_co"] | P["c_grant"] | P["pi_is_reviewer"]
P["tied_S"] = P["c_inst_canon"] | P["c_co"] | P["pi_is_reviewer"]
# section A with UNIT=school (school_rule.py, out/school_rule/units.parquet): a reviewer at the applicant
# institution whom the school rule does not tie is eligible, the reviewers who leave with the target are
# those of its unit, and the candidate is one of that unit
P["untied_u"], P["uid"] = P["untied_A"], P["cid"]
if UNIT == "school":
    _u = pd.read_parquet(WORK_OUT / "school_rule" / "units.parquet")
    _u = (
        _u[_u["kind"] == "meet"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    _k = pd.MultiIndex.from_frame(P[["project_num", "person"]])
    _uid = _u["uid"].reindex(_k).to_numpy(dtype=object)
    _na = pd.isna(_uid)
    _uid[_na] = P["cid"].to_numpy(dtype=object)[_na]
    _tie = _u["tie"].reindex(_k).fillna(True).astype(bool).to_numpy()
    P["uid"], P["cand_u"] = _uid, _u["cand"].reindex(_k).fillna(False).astype(bool).to_numpy()
    _other = (P["co20"] | P["c_grant"] | P["pi_is_reviewer"]).to_numpy(dtype=bool)
    P["untied_u"] = P["untied_A"].to_numpy(dtype=bool) | (
        P["c_inst_canon"].to_numpy(dtype=bool) & ~_tie & ~_other
    )
    del _u, _k, _uid, _na, _tie, _other
st = P[~P["temp"]]
say(
    f"applications {a['project_num'].nunique()} | meetings {a['agenda'].nunique()} | standing seats on a "
    f"canonical institution {(st['cid'] != '').mean():.3f} "
    f"| applications at a canonical institution {(a['cid'] != '').mean():.3f} | standing seats at the "
    f"applicant institution: ROR {st['c_inst_org'].mean():.4f}, canonical {st['c_inst_canon'].mean():.4f}"
)

resub = a["project_num"].str.contains(r"-\d{2}A\d+$", regex=True)
renew = a["award_type"].astype(str).eq("2") | resub
a["due"] = pd.to_datetime(dict(year=a["cyc_year"], month=a["cyc"] + renew.astype(int), day=5))

# PIs' institutions over time
po = pd.read_parquet(IN / "pi_org.parquet")
po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
po["cid"] = po["akey"].map(lambda k: CANON.get("A:" + k, ""))
po["when"] = pd.to_datetime(po["notice"], errors="coerce").fillna(
    pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")
)
po["lf"] = [lf_of(x, y) for x, y in zip(po["pi_last"], po["pi_first"], strict=False)]
pos = po[po["cid"] != ""].sort_values("when")
say(
    f"PI records {len(po)} | on a canonical institution {(po['cid'] != '').mean():.3f} | PIs "
    f"{po['pi_id'].nunique()}"
)
size = {}
# three fiscal years around the award; for awards of the last fiscal year of the records, the last three
fy_last = int(po["fy"].max())
for fy in range(int(a["fy"].min()), int(a["fy"].max()) + 1):
    hi = min(fy + 1, fy_last)
    s = pos[pos["fy"].between(hi - 2, hi)].groupby("cid")["pi_id"].nunique()
    size.update({(k, fy): int(v) for k, v in s.items()})

ext, n_co, n_known, n_any = [], [], [], []
for t in a.itertuples():
    co = [int(i) for i in t.all_pi_ids if i is not None and not pd.isna(i) and int(i) != t.pi_id]
    orgs = [ci.inst_at(i, np.datetime64(t.due)) for i in co]
    ext.append(frozenset(o for o, _ in orgs if o and o != t.cid))
    n_co.append(len(co))
    n_known.append(sum(bool(o) for o, _ in orgs))
    n_any.append(sum(k for _, k in orgs))
a["ext"], a["n_co"], a["n_co_known"], a["n_co_any"] = ext, n_co, n_known, n_any
say(
    f"multi-PI applications {int((a['n_co'] > 0).sum())} | co-PI appearances {int(a['n_co'].sum())} | with "
    f"an institution {int(a['n_co_known'].sum())} "
    f"({a['n_co_known'].sum() / max(a['n_co'].sum(), 1):.3f}) | applications with a co-PI at another "
    f"institution {int(((a['ext'].str.len() > 0) & (a['cid'] != '')).sum())}"
)
say(f"co-PI appearances with any institution {int(a['n_co_any'].sum())} | {ci.report()}")

# ---------------------------------------------------------------- A: loophole size
S = P[~P["temp"] & P["sim_specter2"].notna()].copy()
S["n"] = S.groupby("project_num")["sim_specter2"].transform("size")
S = S[S["n"] >= 5]
S["rank"] = S.groupby("project_num")["sim_specter2"].rank(ascending=False, method="first")
S["pct"] = 100 * (S["rank"] - 1) / (S["n"] - 1)
free = S[S["untied_u"]]
tgt = free.loc[free.groupby("project_num")["rank"].idxmin()].set_index("project_num")
if DRY:
    tgt = tgt.iloc[:400]
ai = a.set_index("project_num")
focal_lf = r[~r["temp"]].groupby("agenda")["last_first"].agg(set).to_dict()
cred_pool = {k: (v["when"].values, v["pi_id"].values, v["lf"].values) for k, v in pos.groupby(["cid", "srg"])}
reach_cache = {}


def reachable(cid: str, code: str, due, own: set, focal: set) -> bool:
    if not cid:
        return False
    key = (cid, code, due, frozenset(own))
    if key in reach_cache:
        return reach_cache[key]
    v = cred_pool.get((cid, code))
    ok = False
    if v is not None:
        m = (v[0] < np.datetime64(due)) & (v[0] >= np.datetime64(due) - np.timedelta64(5 * 365, "D"))
        ok = any(int(p) not in own and lf not in focal for p, lf in zip(v[1][m], v[2][m], strict=False))
    reach_cache[key] = ok
    return ok


def school_known(uid) -> bool:
    """A unit id that names a school (institution|school); institution|?person marks an unknown school."""
    return isinstance(uid, str) and "|" in uid and not uid.split("|", 1)[1].startswith("?")


def other_institution(c: pd.DataFrame, t: pd.Series) -> np.ndarray:
    """For each reviewer in c, whether the institution differs from that of reviewer t. Two reviewers joined
    to award records differ when their institutions differ or, within a university with several schools, when
    both schools are known and differ. Where either is not joined, the institutions written on the roster
    are compared."""
    cid, uid, rkey = (c[k].to_numpy(dtype=object) for k in ("cid", "uid", "rkey"))
    both = (cid != "") & bool(t["cid"])
    known = np.array([school_known(u) for u in uid], dtype=bool) & school_known(t["uid"])
    within = known & (uid != t["uid"])
    return np.where(both, np.where(cid == t["cid"], within, True), rkey != t["rkey"]).astype(bool)


Sg = {k: v for k, v in S.groupby("project_num")}
stand_cnt = P[~P["temp"]].groupby(["project_num", "cid"]).size()
temps = {k: v for k, v in P[P["temp"] & P["sim_specter2"].notna() & P["untied_u"]].groupby("project_num")}
rows = []
for pn, t in tgt.iterrows():
    ap = ai.loc[pn]
    own = {int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)}
    focal = focal_lf.get(ap["agenda"], set())
    X = Sg[pn]
    fr = X[X["untied_u"]]
    if UNIT == "school":
        reach_t, reach_rand = bool(t["cand_u"]), float(fr["cand_u"].mean())
    else:
        reach_t = reachable(t["cid"], ap["code"], ap["due"], own, focal)
        reach_rand = np.mean([reachable(c, ap["code"], ap["due"], own, focal) for c in fr["cid"]])
    same = (X["uid"] == t["uid"]) if t["uid"] else (X["person"] == t["person"])
    rest = X[~same & X["untied_u"]]
    b = rest.loc[rest["rank"].idxmin()] if len(rest) else None
    tp = temps.get(pn)
    rows.append(
        {
            "project_num": pn,
            "code": ap["code"],
            "target_rank": t["rank"],
            "target_pct": t["pct"],
            "target_linked": bool(t["cid"]),
            "reachable": reach_t,
            "reachable_random_untied": reach_rand,
            "replacement_rank": b["rank"] if b is not None else np.nan,
            "replacement_dpct": (b["pct"] - t["pct"]) if b is not None else np.nan,
            "target_sim": t["sim_specter2"],
            "replacement_sim": b["sim_specter2"] if b is not None else np.nan,
            "roster_sd": X["sim_specter2"].std(),
            "roster_median": X["sim_specter2"].median(),
            "collateral": int(stand_cnt.get((pn, t["cid"]), 1)) - 1 if t["cid"] else 0,
            "temp_as_close": bool(
                tp is not None and other_institution(tp[tp["sim_specter2"] >= t["sim_specter2"]], t).any()
            ),
            "has_ext": bool(len(ap["ext"])) and bool(ap["cid"]),
            "actual": bool(t["cid"]) and t["cid"] in ap["ext"],
        }
    )
A = pd.DataFrame(rows)
A["replacement_dsd"] = (A["target_sim"] - A["replacement_sim"]) / A["roster_sd"]
A["target_dsd"] = (A["target_sim"] - A["roster_median"]) / A["roster_sd"]
A["replacement_share_of_gap"] = (A["target_sim"] - A["replacement_sim"]) / (
    A["target_sim"] - A["roster_median"]
)
A.to_parquet(OUT / "loophole_by_application.parquet", index=False)
# calibration: do actual external co-PIs meet the reachability condition themselves?
cal = []
for t in a[(a["n_co"] > 0) & (a["cid"] != "")].itertuples():
    for i in t.all_pi_ids:
        if i is None or pd.isna(i) or int(i) == t.pi_id:
            continue
        c = ci.inst_at(int(i), np.datetime64(t.due))[0]
        if not c or c == t.cid:
            continue
        v = cred_pool.get((c, t.code))
        mine = False
        if v is not None:
            m = (v[0] < np.datetime64(t.due)) & (v[0] >= np.datetime64(t.due) - np.timedelta64(5 * 365, "D"))
            mine = int(i) in set(int(p) for p in v[1][m])
        cal.append(
            {
                "self_same_section_award": mine,
                "institution_reachable": reachable(c, t.code, t.due, {int(t.pi_id)}, set()),
            }
        )
cal = pd.DataFrame(cal)
resA = {
    "ranked_applications": int(S["project_num"].nunique()),
    "with_untied_target": len(A),
    "target_linked_%": 100 * A["target_linked"].mean(),
    "target_rank_median": A["target_rank"].median(),
    "target_rank1_%": 100 * (A["target_rank"] == 1).mean(),
    "reachable_%": 100 * A["reachable"].mean(),
    "reachable_random_untied_%": 100 * A["reachable_random_untied"].mean(),
    "replacement_rank_median": A["replacement_rank"].median(),
    "replacement_dpct_median": A["replacement_dpct"].median(),
    "replacement_dpct_mean": A["replacement_dpct"].mean(),
    "target_above_median_sd_median": A["target_dsd"].median(),
    "replacement_dsd_median": A["replacement_dsd"].median(),
    "replacement_dsd_p75": A["replacement_dsd"].quantile(0.75),
    "replacement_share_of_gap_median": A["replacement_share_of_gap"].median(),
    "replacement_share_of_gap_p75": A["replacement_share_of_gap"].quantile(0.75),
    "collateral_any_%": 100 * (A["collateral"] > 0).mean(),
    "collateral_mean_if_any": A.loc[A["collateral"] > 0, "collateral"].mean(),
    "temp_as_close_%": 100 * A["temp_as_close"].mean(),
    "temp_as_close_if_reachable_%": 100 * A.loc[A["reachable"], "temp_as_close"].mean(),
    "apps_with_external_coPI": int(A["has_ext"].sum()),
    "actual_coPI_at_target_n": int((A["has_ext"] & A["actual"]).sum()),
    "actual_coPI_at_target_%_of_ext": 100 * A.loc[A["has_ext"], "actual"].mean(),
    "external_coPIs_calibrated": len(cal),
    "coPI_self_same_section_award_%": 100 * cal["self_same_section_award"].mean(),
    "coPI_institution_reachable_%": 100 * cal["institution_reachable"].mean(),
}
pd.Series(resA).to_csv(OUT / "loophole.csv")
say("A " + " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in resA.items()))

# ---------------------------------------------------------------- B: use
rmin, rmax = r["date"].min(), r["date"].max()
hist_any = {k: np.sort(v.values.astype("datetime64[D]")) for k, v in r.groupby(["code", "person"])["date"]}
hist_std = {
    k: np.sort(v.values.astype("datetime64[D]")) for k, v in r[~r["temp"]].groupby(["code", "person"])["date"]
}
sec_people = r[~r["temp"]].groupby("code")["person"].agg(lambda s: sorted(set(s))).to_dict()
p_rows = {k: (v["date"].values.astype("datetime64[D]"), v["cid"].values) for k, v in r.groupby("person")}
focal_people = r.groupby("agenda")["person"].agg(set).to_dict()
focal_cids = r.groupby("agenda")["cid"].agg(lambda s: set(s) - {""}).to_dict()
Bapps = a[
    ((a["ext"].str.len() > 0) | ALL)
    & ((a["fy"] == FY_ONLY) | (FY_ONLY == 0))
    & (a["cid"] != "")
    & (a["mdate"] >= rmin + 3 * YEAR)
    # the future arm needs two years of rosters after the meeting; with USE_PAST none after it are read
    & ((a["mdate"] <= rmax - 2 * YEAR) | PAST)
]
# Ties of an institution's reviewers count only PIs placed elsewhere.
# An award shared between a reviewer and a PI placed at the reviewer's own institution, other than the
# applicant institution, is a tie that the co-PI brings. The application is dropped only for other awards.
_rm = pd.read_csv(WORK_OUT / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
_lk = pd.read_csv(IN / "pi_links_all.csv", dtype=str)
_rev = _rm.merge(_lk, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
_rev["pi_id"] = _rev["pi_id"].astype(float).astype("int64")
_mp = pd.read_parquet(IN / "multi_pi.parquet")
_mp["s0"] = pd.to_datetime(_mp["budget_start"], errors="coerce").fillna(
    pd.to_datetime(_mp["start"], errors="coerce")
)
_cp = pd.DataFrame(
    [
        (x, y, s0, e, pn)
        for pn, ids, s0, e in zip(
            _mp["project_num"],
            _mp["all_pi_ids"],
            _mp["s0"],
            pd.to_datetime(_mp["end"], errors="coerce"),
            strict=False,
        )
        for x, y in itertools.permutations(sorted(set(ids)), 2)
    ],
    columns=["a", "b", "s", "e", "pn"],
)
_cp = _cp[_cp["a"].isin(set(_rev["pi_id"]))]
_app = (
    a[["project_num", "all_pi_ids"]]
    .explode("all_pi_ids")
    .dropna(subset=["all_pi_ids"])
    .rename(columns={"all_pi_ids": "b"})
)
_app["b"] = _app["b"].astype(float).astype("int64")
GT = (
    P.loc[P["c_grant"], ["project_num", "person", "mdate", "cid"]]
    .merge(_rev, on="person")
    .merge(_app, on="project_num")
    .merge(_cp, left_on=["pi_id", "b"], right_on=["a", "b"])
)
GT["mdate"] = pd.to_datetime(GT["mdate"])
GT = GT[
    (GT["pn"] != GT["project_num"])
    & (GT["s"] < GT["mdate"])
    & (GT["e"].isna() | (GT["e"] > GT["mdate"] - pd.DateOffset(years=3)))
][["project_num", "person", "cid", "b"]].drop_duplicates()
_ai = a.set_index("project_num")
_where = {}
for pn_, b_ in set(zip(GT["project_num"], GT["b"], strict=False)):
    t_ = _ai.loc[pn_]
    _where[(pn_, b_)] = (
        t_["cid"] if int(b_) == int(t_["pi_id"]) else ci.inst_at(int(b_), np.datetime64(t_["due"]))[0]
    )
GT["b_cid"] = [_where[(x, y)] for x, y in zip(GT["project_num"], GT["b"], strict=False)]
GT["app_cid"] = GT["project_num"].map(_ai["cid"])
GT["local"] = (GT["cid"] != "") & (GT["cid"] == GT["b_cid"]) & (GT["cid"] != GT["app_cid"])
_found = set(zip(GT["project_num"], GT["person"], strict=False))
_all = set(zip(P.loc[P["c_grant"], "project_num"], P.loc[P["c_grant"], "person"], strict=False))
_bad = set(GT.loc[~GT["local"], "project_num"]) | {pn_ for pn_, _ in _all - _found}
say(
    f"shared-award pairs {len(_all)} | traced to a PI {len(_found)} | applications with a shared award "
    f"{len({x for x, _ in _all})} | of them kept because every award is with a PI at the reviewer's "
    f"institution {len({x for x, _ in _all} - _bad)}"
)
GT_LOCAL = set(zip(GT.loc[GT["local"], "project_num"], GT.loc[GT["local"], "person"], strict=False))
Bapps = Bapps[~Bapps["project_num"].isin(_bad)]
PI_OA = pd.read_csv(IN / "pi_oa.csv", dtype=str).groupby("pi_id")["oa_id"].agg(set).to_dict()
if UNIT == "school":
    import school_units as su

    SC = su.Schools(pd.read_parquet(WORK_OUT / "dept_rule" / "pi_dept.parquet"))
    SC.set_rosters(r, _rev.groupby("person")["pi_id"].agg(list).to_dict())
    _rec = {c: (v["fy"].values, v["pi_id"].values, v["m"].values) for c, v in SC.records.groupby("cid")}
    _fy_last, _usize = int(SC.records["fy"].max()), {}

    def by_school(M: pd.DataFrame, day: int) -> pd.DataFrame:
        """The members' units by school: uid, the unit's schools (um; 0 unknown) and what is known (sch)."""
        info = [SC.rev_unit_before(p_, c_, day) for p_, c_ in zip(M["person"], M["cid"], strict=False)]
        st_, mk = [i[0] for i in info], [i[1] for i in info]
        known = {}
        for c_, s_, k_ in zip(M["cid"], st_, mk, strict=False):
            if c_ in SC.multi and s_ >= 2:
                known.setdefault(c_, set()).add(k_)
        comp = {c_: su.components(v) for c_, v in known.items()}
        uid, um, sch = [], [], []
        for c_, s_, k_ in zip(M["cid"], st_, mk, strict=False):
            if c_ not in SC.multi:
                uid.append(c_), um.append(su.ALL), sch.append("one unit")
            elif s_ >= 2:
                g_ = next(x for x in comp[c_] if x & k_)
                uid.append(f"{c_}|{su.name(g_)}"), um.append(g_), sch.append("school")
            else:
                uid.append(f"{c_}|?"), um.append(0), sch.append("unknown")
        return M.assign(uid=uid, um=um, sch=sch)

    def team_in(c_: str, um: int, co: list) -> tuple:
        """(hit, hit_lo) of a unit: co holds (status, schools) of the application's co-PIs at c_."""
        if not co:
            return False, False
        if c_ not in SC.multi:
            return True, True
        if not um:
            return True, False
        return any(s_ < 2 or (k_ & um) for s_, k_ in co), any(s_ >= 2 and (k_ & um) for s_, k_ in co)

    def unit_size(c_: str, um: int, fy: int) -> int:
        """PIs with an award record in the unit over three fiscal years, as `size` for institutions."""
        key = (c_, um, fy)
        if key not in _usize:
            v = _rec.get(c_)
            n_ = 0
            if v is not None:
                hi_ = min(fy + 1, _fy_last)
                w_ = (v[0] >= hi_ - 2) & (v[0] <= hi_)
                if um and um != su.ALL:
                    w_ &= (v[2] & um) > 0
                n_ = len(np.unique(v[1][w_]))
            _usize[key] = n_
        return _usize[key]


if DRY:
    Bapps = Bapps[Bapps["agenda"].isin(Bapps["agenda"].drop_duplicates().iloc[:DRY])]
say(f"B applications {len(Bapps)} (meetings {Bapps['mdate'].min().date()} to {Bapps['mdate'].max().date()})")

rev_ids = cc.load_people(a)
Bapps = a.loc[Bapps.index]
pi_oa = set().union(*a["pi_oa"].values)
w, by_person, by_aid = cc.load_works(rev_ids, pi_oa)
W, have, Aemb = cc.load_embeddings("specter2", w, a)
row_of = pd.Series(np.arange(len(a)), index=a["project_num"].values)
wdate, wres, wprof = w["date"].values, w["research"].values, w["prof_ok"].values
empty = np.array([], dtype=int)
say(f"works {len(w)} loaded")


def cid_near(person: str, md: np.datetime64, lo: np.datetime64, hi: np.datetime64) -> str:
    d, c = p_rows.get(person, (np.array([], dtype="datetime64[D]"), np.array([])))
    m = (d >= lo) & (d <= hi)
    cs = set(c[m]) - {""}
    return cs.pop() if len(cs) == 1 and (c[m] != "").all() else ""


on_by = {pn: g for pn, g in P[~P["temp"]].groupby("project_num")}
units = []
k = 0
for agenda, idx in Bapps.groupby("agenda").indices.items():
    apps = Bapps.iloc[idx]
    code, md = apps["code"].iloc[0], np.datetime64(apps["mdate"].iloc[0], "D")
    fp, fc = focal_people.get(agenda, set()), focal_cids.get(agenda, set())
    lo5, lo3 = md - np.timedelta64(5 * 365 + 1, "D"), md - np.timedelta64(3 * 365 + 1, "D")
    for _, ap in apps.iterrows():
        due = np.datetime64(ap["due"], "D")
        on = on_by.get(ap["project_num"])
        if on is None:
            continue
        on_s = on["sim_specter2"].dropna().values
        if len(on_s) < 5:
            continue
        nl = {}
        # for each outside institution with a PI of the application: papers and names of the PIs elsewhere
        pids = [int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)]
        pnm = [lf_of(x.split("|")[1] or "", x.split("|")[0] or "") for x in ap["all_pi_names"]]
        at = [
            ap["cid"] if i == int(ap["pi_id"]) else ci.inst_at(i, np.datetime64(ap["due"]))[0] for i in pids
        ]
        for c_ in ap["ext"]:
            oth = [j for j, x in enumerate(at) if x != c_]
            ids_ = set().union(*[PI_OA.get(str(pids[j]), set()) for j in oth]) if oth else set()
            nl[c_] = (
                np.unique(np.concatenate([by_aid.get(x, empty) for x in ids_] + [empty])),
                {pnm[j] for j in oth} if len(pnm) == len(pids) else set(ap["pi_names"]),
            )
        # members: on-roster standing
        mem = []
        for _, m in on.iterrows():
            hs, ha = (
                hist_std.get((code, m["person"]), np.array([], dtype="datetime64[D]")),
                hist_any.get((code, m["person"]), np.array([], dtype="datetime64[D]")),
            )
            if ((hs >= due - np.timedelta64(365, "D")) & (hs < due)).any():
                kind = "on"
            elif not (ha < md).any() and md >= np.datetime64(rmin + 2 * YEAR, "D"):
                kind = "unseen"
            else:
                kind = "on_other"
            sim = m["sim_specter2"]
            tied_m = bool(m["tied_S"] if SYM else m["tied_B"])
            if tied_m and m["cid"] in nl:
                v = by_person.get(m["person"], empty)
                v = v[(wdate[v] >= lo5) & (wdate[v] < md)] if len(v) else empty
                sh = v[np.isin(v, nl[m["cid"]][0])] if len(v) else empty
                q = m["person"]
                lfq = q.split("|")[0] + "|" + ((q.split("|")[1].split() or [""])[0] if "|" in q else "")
                tied_m = bool(
                    m["c_inst_org"]
                    or m["c_inst_canon"]
                    or len(sh[wres[sh] & (wdate[sh] >= lo3)])
                    or (m["c_grant"] and (ap["project_num"], q) not in GT_LOCAL)
                    or lfq in nl[m["cid"]][1]
                )
            mem.append(
                (
                    m["cid"],
                    kind,
                    tied_m,
                    sim,
                    1 + int((on_s > sim).sum()) if not np.isnan(sim) else np.nan,
                    m["n_prof"],
                    "focal",
                    bool(((ha >= md - A0_FAR) & (ha <= md - A0_NEAR)).any()),
                    m["person"],
                )
            )
        # members: off-roster
        shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
        av = Aemb[row_of[ap["project_num"]]].astype(np.float32)
        for p in sec_people.get(code, []):
            if p in fp:
                continue
            ha, hs = hist_any.get((code, p)), hist_std.get((code, p))
            if hs is None:
                continue
            if PAST:
                ha, hs = ha[ha < md], hs[hs < md]
                if (
                    not len(hs)
                    or ha.max() >= due - np.timedelta64(365, "D")
                    or hs.max() < due - np.timedelta64(3 * 365, "D")
                ):
                    continue
                arm, lo, hi = "past", due - np.timedelta64(3 * 365, "D"), md - np.timedelta64(1, "D")
            elif ha.min() > md and hs.min() <= md + np.timedelta64(2 * 365, "D"):
                arm, lo, hi = "future", md - np.timedelta64(3 * 365, "D"), md + np.timedelta64(2 * 365, "D")
            elif ha.max() < due - np.timedelta64(365, "D") and hs.max() >= due - np.timedelta64(3 * 365, "D"):
                arm, lo, hi = "past", due - np.timedelta64(3 * 365, "D"), md + np.timedelta64(2 * 365, "D")
            elif LEFT and ha.max() < md and ((hs >= md - A0_FAR) & (hs <= md - A0_NEAR)).any():
                arm, lo, hi = "left", due - np.timedelta64(3 * 365, "D"), md + np.timedelta64(2 * 365, "D")
            else:
                continue
            c = cid_near(p, md, lo, hi)
            if not c:
                continue
            v = by_person.get(p, empty)
            v = v[(wdate[v] >= lo5) & (wdate[v] < md)] if len(v) else empty
            sh = v[np.isin(v, shared_app)] if len(v) else empty
            co = sh[wres[sh] & (wdate[sh] >= lo3)]
            prof = v[wprof[v] & ~np.isin(v, sh)] if len(v) else empty
            prof = prof[have[prof]]
            sim = float(np.sort(W[prof].astype(np.float32) @ av)[-3:].mean()) if len(prof) >= 3 else np.nan
            lfp = p.split("|")[0] + "|" + ((p.split("|")[1].split() or [""])[0] if "|" in p else "")
            tied = bool(len(co)) or c == ap["cid"] or lfp in ap["pi_names"]
            if tied and c in nl:
                sh_ = v[np.isin(v, nl[c][0])] if len(v) else empty
                tied = bool(len(sh_[wres[sh_] & (wdate[sh_] >= lo3)])) or lfp in nl[c][1]
            mem.append(
                (
                    c,
                    arm,
                    tied,
                    sim,
                    1 + int((on_s > sim).sum()) if not np.isnan(sim) else np.nan,
                    int(len(prof)),
                    "off",
                    arm == "left",
                    p,
                )
            )
        cols = ["cid", "kind", "tied", "sim", "rank_eq", "n_prof", "where", "a0", "person"]
        M = pd.DataFrame(mem, columns=cols)
        M = M[(M["cid"] != "") & (M["cid"] != ap["cid"])]
        M["uid"] = M["cid"]
        if UNIT == "school":
            day_ = int(md.astype(np.int64))
            M = by_school(M, day_)
            co_at = {}
            for i_, c_ in zip(pids, at, strict=False):
                if c_ and c_ != ap["cid"]:
                    co_at.setdefault(c_, []).append(SC.pi_unit(i_, c_, day_))
        tied_at = set(M.loc[M["tied"], "cid"])  # an institution with a tied member gives no unit
        for _u, grp in M.groupby("uid"):
            c = grp["cid"].iloc[0]
            if c in tied_at:
                continue
            if (grp["where"] == "focal").any():
                if c not in fc:
                    continue
                kinds = set(grp["kind"])
                if "on" in kinds:
                    utype, el = "on", grp[grp["kind"] == "on"]
                elif kinds == {"unseen"}:
                    utype, el = "unseen", grp
                else:
                    continue
            else:
                if c in fc:
                    continue
                utype, el = "off", grp
            todo = [(utype, el)]
            if LEFT and utype == "off":
                todo = [(u_, e_) for u_, e_ in (("off", el[~el["a0"]]), ("left", el[el["a0"]])) if len(e_)]
            for utype, el in todo:
                best = el.sort_values("rank_eq").iloc[0]
                units.append(
                    {
                        "project_num": ap["project_num"],
                        "agenda": agenda,
                        "code": code,
                        "fy": ap["fy"],
                        "cid": c,
                        "unit": utype,
                        "arm": "/".join(sorted(set(el["kind"]))) if utype == "off" else utype,
                        "rank_eq": best["rank_eq"],
                        "n_prof": best["n_prof"],
                        "hit": c in ap["ext"],
                    }
                    | (
                        {"a0": bool(el["a0"].any()), "rank_a0": el.loc[el["a0"], "rank_eq"].min()}
                        if LEFT
                        else {}
                    )
                )
                if UNIT == "school":
                    um_ = int(grp["um"].iloc[0])
                    h_hi, h_lo = team_in(c, um_, co_at.get(c, []))
                    units[-1] |= {
                        "uid": _u,
                        "um": um_,
                        "sch": grp["sch"].iloc[0],
                        "hit_inst": units[-1]["hit"],
                        "hit": h_hi,
                        "hit_lo": h_lo,
                    }
    k += 1
    if k % 500 == 0:
        say(f"B meetings {k}, units {len(units)}")
U = pd.DataFrame(units)
U["inst_size"] = [size.get((c, f), 0) for c, f in zip(U["cid"], U["fy"], strict=False)]
if UNIT == "school":
    U["inst_size"] = [unit_size(c, m_, f) for c, m_, f in zip(U["cid"], U["um"], U["fy"], strict=False)]
U["band"] = (
    pd.cut(U["rank_eq"], [0, 3, 10, np.inf], labels=["1-3", "4-10", "11+"])
    .astype(object)
    .where(U["rank_eq"].notna(), "unscored")
    .astype(str)
)
U["size5"] = pd.qcut(U["inst_size"].rank(method="first"), 5, labels=False)
U["pf5"] = pd.qcut(U["n_prof"].rank(method="first"), 5, labels=False)
U.to_parquet(OUT / "units.parquet", index=False)
rate = U.groupby(["unit", "band"])["hit"].agg(["size", "sum"])
rate["per_1000"] = 1000 * rate["sum"] / rate["size"]
rate.to_csv(OUT / "hit_rates.csv")
say("B units\n" + rate.round(2).to_string())
if UNIT == "school":
    tab = U.groupby(["unit", "band", "sch"]).agg(
        units=("hit", "size"), hit_inst=("hit_inst", "sum"), hit=("hit", "sum"), hit_lo=("hit_lo", "sum")
    )
    tab["pct_of_band"] = (100 * tab["units"] / tab.groupby(level=[0, 1])["units"].transform("sum")).round(1)
    tab.to_csv(OUT / "school_status.csv")
    say("B units by what is known of the school\n" + tab.to_string())
    n_app = U.groupby(["project_num", "cid"])["uid"].nunique()
    say(
        f"B institutions of an application with more than one unit {100 * (n_app > 1).mean():.2f}% of "
        f"{len(n_app)} | hits: institution {int(U['hit_inst'].sum())}, hit {int(U['hit'].sum())}, "
        f"hit_lo {int(U['hit_lo'].sum())}"
    )
if ALL:
    (OUT / "summary.txt").write_text("\n".join(log) + "\n")
    sys.exit(0)


def lpm(D: pd.DataFrame, B: int = 2000) -> pd.DataFrame:
    B = 50 if DRY else B
    """Application fixed-effects linear probability model.

    Intervals come from 2,000 resamples of study sections.
    """
    D = D[
        D.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())
    ].copy()
    names, cols = [], []
    for b in ["1-3", "4-10", "11+", "unscored"]:
        for u in ["on", "unseen"]:
            names.append(f"{u}:{b}")
            cols.append(((D["unit"] == u) & (D["band"] == b)).astype(float).values)
    for b in ["4-10", "11+", "unscored"]:
        names.append(f"band:{b}")
        cols.append((D["band"] == b).astype(float).values)
    for j in range(1, 5):
        names.append(f"size5:{j}")
        cols.append((D["size5"] == j).astype(float).values)
        names.append(f"pf5:{j}")
        cols.append((D["pf5"] == j).astype(float).values)
    X = np.column_stack(cols)
    y = D["hit"].astype(float).values
    app = D["project_num"].astype("category").cat.codes.values
    cnt = np.bincount(app)
    Xd = X - (np.apply_along_axis(lambda c: np.bincount(app, weights=c), 0, X) / cnt[:, None])[app]
    yd = y - (np.bincount(app, weights=y) / cnt)[app]
    keep = Xd.std(0) > 0
    Xd, names = Xd[:, keep], [n for n, k_ in zip(names, keep, strict=False) if k_]
    sec = D["code"].astype("category").cat.codes.values
    nsec = int(sec.max()) + 1
    XX = np.zeros((nsec, Xd.shape[1], Xd.shape[1]))
    Xy = np.zeros((nsec, Xd.shape[1]))
    np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
    np.add.at(Xy, sec, Xd * yd[:, None])
    beta = np.linalg.lstsq(XX.sum(0), Xy.sum(0), rcond=None)[0]
    Wb = np.random.default_rng(42).multinomial(nsec, np.full(nsec, 1 / nsec), size=B).astype(float)
    bb = np.array([np.linalg.lstsq(np.tensordot(wb, XX, 1), wb @ Xy, rcond=None)[0] for wb in Wb])
    out = pd.DataFrame(
        {
            "term": names,
            "beta_per_1000": 1000 * beta,
            "lo": 1000 * np.percentile(bb, 2.5, 0),
            "hi": 1000 * np.percentile(bb, 97.5, 0),
            "upper95_one_sided": 1000 * np.percentile(bb, 95, 0),
        }
    )
    i13, i11 = names.index("on:1-3"), names.index("on:11+")
    d = bb[:, i13] - bb[:, i11]
    out.loc[len(out)] = [
        "on:1-3 minus on:11+",
        1000 * (beta[i13] - beta[i11]),
        1000 * np.percentile(d, 2.5),
        1000 * np.percentile(d, 97.5),
        1000 * np.percentile(d, 95),
    ]
    n13 = (
        D[(D["unit"] == "on") & (D["band"] == "1-3")]
        .groupby("project_num")
        .size()
        .reindex(D["project_num"].unique(), fill_value=0)
        .mean()
    )
    out.loc[len(out)] = [
        "excess top-3 hits per 1,000 applications",
        1000 * beta[i13] * n13,
        1000 * np.percentile(bb[:, i13], 2.5) * n13,
        1000 * np.percentile(bb[:, i13], 97.5) * n13,
        1000 * np.percentile(bb[:, i13], 95) * n13,
    ]
    out.attrs["n"] = (len(D), D["project_num"].nunique(), nsec, n13)
    return out


R = lpm(U)
R.to_csv(OUT / "use_test.csv", index=False)
say(
    "B LPM (units, applications, sections, mean top-3 on-roster institutions per application): "
    f"{R.attrs['n']}\n" + R.round(3).to_string()
)
if UNIT == "school":
    Ul = U[U["sch"] != "unknown"].assign(hit=lambda d: d["hit_lo"])
    Rl = lpm(Ul)
    Rl.to_csv(OUT / "use_test_lo.csv", index=False)
    say(f"B LPM, units of known school, hit_lo: {Rl.attrs['n']}\n" + Rl.round(3).to_string())
for arm in [] if PAST else ["future", "past"]:
    Ua = U[(U["unit"] != "off") | U["arm"].str.contains(arm)]
    Ra = lpm(Ua, B=500)
    Ra.to_csv(OUT / f"use_test_{arm}_only.csv", index=False)
    say(f"B LPM, comparison {arm} only\n" + Ra[Ra["term"].str.startswith("on:")].round(3).to_string())
(OUT / "summary.txt").write_text("\n".join(log) + "\n")
say("done")
