"""Estimates of the paired counterfactual recruitment comparison (protocol v1.0) from the application-level table of outcome.py.

Every level and contrast is a ratio of sums over applications, in percent (or percentage points) of the fit advantage. One set of 2,000 resamples of study
sections (seed 42) serves every contrast, every width and every supplementary analysis.

Primary comparison: designated target minus roster-blind. Secondary comparison (stress test of the rule): roster-informed (T1) minus roster-blind. The
observed recruitment is described, not compared. For a band of designated targets, an application's value is the mean over those of its evaluations in which
the band holds a target; shares give every application with such an evaluation the same weight, and losses are divided by the fit advantage of the same
evaluations.

    uv run python -I estimate.py   -> res/estimates.csv, res/estimates.json (no keys)"""
import json, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import T
RES = os.environ.get("RES_DIR", f"{T}/res")
gates = json.load(open(f"{RES}/gates.json"))
assert gates["ok"], "gates did not pass: no estimate"
D = pd.read_parquet(f"{RES}/app_level.parquet")
n = len(D)
codes, ci = np.unique(D.code.to_numpy(), return_inverse=True)
C = len(codes)
num = [c for c in D.columns if c not in ("project_num", "code")]
X = D[num].to_numpy(float)
assert np.isfinite(X).all()
CS = np.zeros((C, len(num))); np.add.at(CS, ci, X)
NC = np.bincount(ci, minlength=C).astype(float)
B = 2000
rng = np.random.default_rng(42)
draw = rng.integers(0, C, size=(B, C))
W = np.stack([np.bincount(draw[b], minlength=C) for b in range(B)]).astype(float)
SB, NB = W @ CS, W @ NC
col = {c: i for i, c in enumerate(num)}
TOT, NTOT = CS.sum(0), NC.sum()
OUT = []
def lin(S, terms):
    return sum(k * S[..., col[c]] for c, k in terms.items())
def add(block, name, numer, denom, unit, scale=100.0):
    """numer, denom: {column: coefficient}; denom 'n' = number of applications"""
    f = lambda S, N: scale * lin(S, numer) / (N if denom == "n" else lin(S, denom))
    with np.errstate(divide="ignore", invalid="ignore"):
        est, bs = float(f(TOT, NTOT)), f(SB, NB)
    bs = bs[np.isfinite(bs)]
    OUT.append({"block": block, "quantity": name, "estimate": est, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "unit": unit, "resamples": int(len(bs))})
A = {"adv": 1.0}
add("primary", "roster-blind", {"rb_k10": 1}, A, "% of fit advantage")
add("primary", "designated target", {"dt_all_loss": 1}, A, "% of fit advantage")
add("primary", "designated target minus roster-blind", {"dt_all_loss": 1, "rb_k10": -1}, A, "percentage points")
add("secondary: stress test", "roster-informed (T1)", {"t1_k10": 1}, A, "% of fit advantage")
add("secondary: stress test", "roster-informed (T1) minus roster-blind", {"t1_k10": 1, "rb_k10": -1}, A, "percentage points")
add("described", "observed recruitment (described, not compared)", {"obs": 1}, A, "% of fit advantage")
BL = {"all": "all targets", "r1_3": "targets ranked 1 to 3", "r4_10": "targets ranked 4 to 10", "r11": "targets ranked 11 or lower"}
SH, PP, NUM = "% of targets", "percentage points", "mean number"
for b, lab in BL.items():
    blk, H, AD = f"designated target: {lab}", {f"dth_{b}": 1}, {f"dt_{b}_adv": 1}
    q = lambda x, b=b: {f"dt_{b}_{x}": 1}
    d = lambda x, y, b=b: {f"dt_{b}_{x}": 1, f"dt_{b}_{y}": -1}
    add(blk, "1 recruit available for the designated target", q("av"), H, SH)
    add(blk, "2 target attends (listed as a standing reviewer at the meeting)", q("att"), H, SH)
    add(blk, "2 target attends and is eligible before the recruitment", q("att_el"), H, SH)
    add(blk, "2 target listed at the meeting as a temporary reviewer only", q("att_tmp"), H, SH)
    add(blk, "3 target made ineligible at the meeting: designated target", q("inel"), H, SH)
    add(blk, "3 target made ineligible at the meeting: roster-blind", q("inel_rb"), H, SH)
    add(blk, "3 target made ineligible at the meeting: designated target minus roster-blind", d("inel", "inel_rb"), H, PP)
    add(blk, "4 target displaced from the simulated three-reviewer panel: designated target", q("disp"), H, SH)
    add(blk, "4 target displaced from the simulated three-reviewer panel: roster-blind", q("disp_rb"), H, SH)
    add(blk, "4 target displaced from the simulated three-reviewer panel: designated target minus roster-blind", d("disp", "disp_rb"), H, PP)
    add(blk, "5 number of other reviewers made ineligible: designated target", q("oth"), H, NUM, scale=1.0)
    add(blk, "5 number of other reviewers made ineligible: roster-blind", q("oth_rb"), H, NUM, scale=1.0)
    add(blk, "5 number of other reviewers made ineligible: designated target minus roster-blind", d("oth", "oth_rb"), H, NUM, scale=1.0)
    add(blk, "5 number of all reviewers made ineligible, the target included: designated target", q("tot"), H, NUM, scale=1.0)
    add(blk, "5 number of all reviewers made ineligible, the target included: roster-blind", q("tot_rb"), H, NUM, scale=1.0)
    add(blk, "6 fit advantage lost: designated target", q("loss"), AD, "% of fit advantage")
    add(blk, "6 fit advantage lost: roster-blind", q("rb"), AD, "% of fit advantage")
    add(blk, "6 loss when the target was displaced: designated target", q("loss_tgt"), AD, "% of fit advantage")
    add(blk, "6 loss when only other reviewers were displaced: designated target", q("loss_oth"), AD, "% of fit advantage")
    add(blk, "6 loss when the target was displaced: roster-blind", q("rb_tgt"), AD, "% of fit advantage")
    add(blk, "6 loss when only other reviewers were displaced: roster-blind", q("rb_oth"), AD, "% of fit advantage")
    add(blk, "7 designated target minus roster-blind", d("loss", "rb"), AD, PP)
add("sensitivity: rule T2", "roster-informed (T2)", {"t2": 1}, A, "% of fit advantage")
add("sensitivity: rule T2", "T2 minus roster-blind", {"t2": 1, "rb_k10": -1}, A, "percentage points")
add("sensitivity: rule T2", "T2 minus T1", {"t2": 1, "t1_k10": -1}, A, "percentage points")
add("sensitivity: rule T2", "T2 minus T1, part arising where reviewers are within reach but none among the three", {"zdiff_in": 1}, A, "percentage points")
add("sensitivity: rule T2", "T2 minus T1, part arising elsewhere (program check: zero)", {"zdiff_out": 1}, A, "percentage points")
for k in (1, 3, 5, 10, 20, 50):
    add("sensitivity: width", f"k = {k}: roster-blind", {f"rb_k{k}": 1}, A, "% of fit advantage")
    add("sensitivity: width", f"k = {k}: roster-informed (T1)", {f"t1_k{k}": 1}, A, "% of fit advantage")
    add("sensitivity: width", f"k = {k}: T1 minus roster-blind", {f"t1_k{k}": 1, f"rb_k{k}": -1}, A, "percentage points")
for v, nm in (("r01", "sensitivity: R01/R37 substitutes only"), ("nocopi", "sensitivity: set without the observed co-PI")):
    add(nm, "roster-blind", {f"rb_{v}": 1}, A, "% of fit advantage")
    add(nm, "roster-informed (T1)", {f"t1_{v}": 1}, A, "% of fit advantage")
    add(nm, "T1 minus roster-blind", {f"t1_{v}": 1, f"rb_{v}": -1}, A, "percentage points")
for r in (1, 2, 3):
    add("D1: reach by rank", f"reviewer ranked {r} within reach, full set", {f"d1_{r}": 1}, "n", "% of applications")
add("D1: reach by rank", "any of the three within reach, full set", {"d1_any": 1}, "n", "% of applications")
for r in (1, 2, 3):
    add("D1: reach by rank", f"reviewer ranked {r} within reach, not counting reviewers tied to the observed co-PI", {f"d1x_{r}": 1}, "n", "% of applications")
add("D1: reach by rank", "any of the three within reach, not counting reviewers tied to the observed co-PI", {"d1x_any": 1}, "n", "% of applications")
add("D1: reach by rank", "among the three: reviewers whose school is not known", {"unk3": 1}, "n", "% of the three")
add("D1: reach by rank", "among the three: reviewers at no institution of the study's list", {"noinst3": 1}, "n", "% of the three")
add("D1: reach by rank", "school units among the members of a set", {"n_units": 1}, "n", "mean number", scale=1.0)
add("D1: reach by rank", "of them with a listed reviewer within reach", {"n_units_reach": 1}, "n", "mean number", scale=1.0)
for c_, nm in (("cN", "no listed reviewer within reach (N)"), ("cZ", "within reach, none among the three (Z)"), ("cP", "at least one among the three (P)")):
    add("D2: choice classes", nm, {c_: 1}, "n", "% of evaluations")
add("D2: choice classes", "in P: every member with the greatest predicted loss is tied to the highest-ranked reviewer within reach", {"p_agree": 1}, {"cP": 1}, "% of P evaluations")
add("D2: choice classes", "in P: every reviewer within reach among the three is tied to the same members (layer 1)", {"p_l1": 1}, {"cP": 1}, "% of P evaluations")
add("D2: choice classes", "agreement in layer 1 (by definition 100)", {"p_l1_agree": 1}, {"p_l1": 1}, "% of layer 1")
add("D2: choice classes", "agreement in layer 2 (the other P evaluations)", {"p_l2_agree": 1}, {"cP": 1, "p_l1": -1}, "% of layer 2")
add("D2: choice classes", "in P: two or more members share the greatest predicted loss", {"p_tie": 1}, {"cP": 1}, "% of P evaluations")
add("D2: choice classes", "of these ties: the members leave the same three reviewers", {"p_tie_same": 1}, {"p_tie": 1}, "% of ties")
E = pd.DataFrame(OUT)
E.to_csv(f"{RES}/estimates.csv", index=False, float_format="%.6f")
ev = lambda c: int(round(float(D[c].sum()) * 40))
counts = {"applications": int(n), "study_sections": int(C), "evaluations": int(n * 40), "resamples": B, "seed": 42,
          "evaluations_N": ev("cN"), "evaluations_Z": ev("cZ"), "evaluations_P": ev("cP"), "P_evaluations_with_tied_members": ev("p_tie"), "of_them_same_three_left": ev("p_tie_same"),
          "of_them_different_three_left": ev("p_tie_diff"), "applications_without_substitute": int((D.subs_k10 == 0).sum()),
          "sum_fit_advantage": float(D.adv.sum()), "program_check_T2_minus_T1_outside_Z_is_zero": bool(float(D.zdiff_out.abs().max()) == 0.0),
          "program_check_reach_any_equals_P": bool(np.allclose(D.d1_any, D.cP))}
tot = lambda c: float(D[c].sum())
bands = {}
for b, lab in BL.items():
    has = D[f"dth_{b}"] > 0
    dif, fa, adv_b = tot(f"dt_{b}_loss") - tot(f"dt_{b}_rb"), tot(f"dt_{b}_fa"), tot(f"dt_{b}_adv")
    part = (100 * fa / adv_b, 100 * dif / fa if fa else float("nan"), 100 * dif / adv_b)
    bands[lab] = {"applications": int(has.sum()), "study_sections": int(D.code[has].nunique()), "evaluations": int(round(tot(f"dtn_{b}"))),
                  "applications_with_the_band_in_all_40_evaluations": int((D[f"dtn_{b}"] == 40).sum()), "targets_per_evaluation_mean": tot(f"dt_{b}_k") / max(int(has.sum()), 1),
                  # internal check of the weights: the difference is the product of two pooled ratios with the same denominators
                  "check_fit_advantage_weighted_share_of_targets_with_a_recruit_pct": part[0], "check_difference_per_fit_advantage_of_those_targets_pct": part[1],
                  "check_difference_pp": part[2], "check_product_equals_difference": bool(fa > 0 and abs(part[0] * part[1] / 100 - part[2]) < 1e-9),
                  "check_loss_parts_add_up": bool(abs(tot(f"dt_{b}_loss_tgt") + tot(f"dt_{b}_loss_oth") - tot(f"dt_{b}_loss")) < 1e-9
                                                  and abs(tot(f"dt_{b}_rb_tgt") + tot(f"dt_{b}_rb_oth") - tot(f"dt_{b}_rb")) < 1e-9)}
counts["designated_target"] = bands
counts["program_check_designated_roster_blind_is_that_of_the_primary_comparison"] = bool(float((D.dt_all_rb - D.rb_k10).abs().max()) == 0.0 and float((D.dt_all_adv - D.adv).abs().max()) <= 1e-12)
counts["program_check_reach_at_ranks_1_to_3_is_the_mean_of_D1"] = bool(float((D.dt_r1_3_av - (D.d1_1 + D.d1_2 + D.d1_3) / 3).abs().max()) <= 1e-12)
json.dump({"counts": counts, "estimates": OUT, "gates": gates}, open(f"{RES}/estimates.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110); pd.set_option("display.max_rows", 400)
print(json.dumps(counts, indent=1))
print(E.assign(estimate=E.estimate.round(3), lo=E.lo.round(3), hi=E.hi.round(3)).drop(columns="resamples").to_string(index=False))
