"""Supplementary decomposition of the designated-target result. Step 2 of 2: estimates, intervals and checks.

    uv run python -I conditional_estimates.py DIR/by_application.parquet STORED/app_level.parquet STORED/estimates.json OUT_DIR

For a band of targets, application a, evaluation e (of the n_a that hold a target of the band) and target t (of the k_ae in the band), the weight of the main
comparison is w = 1 / (n_a k_ae). With R = 1 when a recruit could reach the target, A the fit advantage, D and B the losses under the designated-target and the
roster-blind strategy:

    main result                      sum w (D - B)   / sum w A
    share of the fit advantage       sum w R A       / sum w A          (1)
    loss within reach                sum w R D       / sum w R A   and   sum w R B / sum w R A
    additional loss within reach     sum w R (D - B) / sum w R A        (2)

D = B when no recruit could reach the target, so the main result equals (1) x (2). Shares of targets use the weights without the fit advantage: sum w R / N and
sum w R y / sum w R, with N the number of applications in the band.

Intervals: the 2,000 resamples of study sections of the main comparison (seed 42, the same draws), percentiles 2.5 and 97.5.
Writes conditional_targeting.csv, decomposition.csv, counts.csv and checks.json (no keys)."""
import json
import os
import sys

import numpy as np
import pandas as pd

NEW, STORED, MAIN, OUT = sys.argv[1:5]
T, S = pd.read_parquet(NEW), pd.read_parquet(STORED)
main = json.load(open(MAIN))
assert T.project_num.tolist() == S.project_num.tolist() and T.code.tolist() == S.code.tolist()
BANDS = {"all": "all targets", "r1_3": "targets ranked 1 to 3", "r4_10": "targets ranked 4 to 10", "r11": "targets ranked 11 or lower"}
codes, ci = np.unique(S.code.to_numpy(), return_inverse=True)
C, B = len(codes), 2000
draw = np.random.default_rng(42).integers(0, C, size=(B, C))
W = np.stack([np.bincount(draw[b], minlength=C) for b in range(B)]).astype(float)
num = [c for c in T.columns if c not in ("project_num", "code")]
cs = np.zeros((C, len(num)))
np.add.at(cs, ci, T[num].to_numpy(float))
tot, sb = dict(zip(num, cs.sum(0))), dict(zip(num, (W @ cs).T))


def ratio(f, scale=100.0):
    """f: (sums) -> (numerator, denominator). Estimate and percentile interval."""
    (a, b), (x, y) = f(tot), f(sb)
    v = scale * x / y
    assert np.isfinite(v).all()
    return scale * a / b, *np.percentile(v, [2.5, 97.5])


stored = {(e["block"], e["quantity"]): e for e in main["estimates"]}
rows, dec, cnt, chk = [], [], [], {}
for b, label in BANDS.items():
    s = lambda x, b=b: (lambda q: q[f"{b}_{x}"])
    sh = lambda x, b=b: (lambda q: (q[f"{b}_{x}"], q[f"{b}_r"]))
    ls = lambda x, b=b: (lambda q: (q[f"{b}_{x}"], q[f"{b}_r_adv"]))
    Q = [("targets within reach", "% of targets", lambda q: (q[f"{b}_r"], q[f"{b}_h"])),
         ("fit advantage of targets within reach", "% of the fit advantage of all targets", lambda q: (q[f"{b}_r_adv"], q[f"{b}_adv"])),
         ("fit advantage lost, designated target", "% of fit advantage, targets within reach", ls("r_loss")),
         ("fit advantage lost, roster-blind", "% of fit advantage, targets within reach", ls("r_rb")),
         ("additional loss, designated target minus roster-blind", "percentage points, targets within reach", lambda q: (q[f"{b}_r_loss"] - q[f"{b}_r_rb"], q[f"{b}_r_adv"])),
         ("target attends and is eligible before the recruitment", "% of targets within reach", sh("r_att_el")),
         ("target disqualified at the meeting, designated target", "% of targets within reach", sh("r_inel")),
         ("target disqualified at the meeting, roster-blind", "% of targets within reach", sh("r_inel_rb")),
         ("target displaced from the panel, designated target", "% of targets within reach", sh("r_disp")),
         ("target displaced from the panel, roster-blind", "% of targets within reach", sh("r_disp_rb")),
         ("recruits who could reach the target, share of the comparable set", "% of the set, targets within reach", sh("r_chance"))]
    est = {}
    for name, unit, f in Q:
        e, lo, hi = ratio(f)
        est[name] = e
        rows.append({"targets": label, "quantity": name, "estimate": e, "lo": lo, "hi": hi, "unit": unit})
    # the decomposition
    whole = ratio(lambda q: (q[f"{b}_loss"] - q[f"{b}_rb"], q[f"{b}_adv"]))
    old = stored[(f"designated target: {label}", "7 designated target minus roster-blind")]
    old_counts = main["counts"]["designated_target"][label]
    share, extra = est["fit advantage of targets within reach"], est["additional loss, designated target minus roster-blind"]
    out_b, out_a = tot[f"{b}_rb"] - tot[f"{b}_r_rb"], tot[f"{b}_adv"] - tot[f"{b}_r_adv"]
    app = T[T[f"{b}_r"] > 0]
    w = 1.0 / app[f"{b}_r"]
    dec.append({"targets": label, "additional loss, all targets (pp)": whole[0], "share of fit advantage within reach (%)": share, "additional loss within reach (pp)": extra,
                "product (pp)": share * extra / 100, "share of targets within reach (%)": est["targets within reach"],
                "all-target loss divided by share of targets (pp)": 100 * whole[0] / est["targets within reach"],
                "roster-blind loss, targets out of reach (%)": 100 * out_b / out_a,
                "mean fit advantage within reach / all targets": share / est["targets within reach"],
                "additional loss if every application with a target within reach weighed the same (pp)": 100 * float((w * (app[f"{b}_r_loss"] - app[f"{b}_r_rb"])).sum() / (w * app[f"{b}_r_adv"]).sum())})
    ra = T[f"{b}_r_adv"].to_numpy(float)
    sec = np.zeros(C)
    np.add.at(sec, ci, ra)
    has = T[f"{b}_r"] > 0
    cnt.append({"targets": label, "applications in the band": int(tot[f"{b}_h"]), "applications with a target within reach": int(has.sum()),
                "study sections in the band": int(T.code[T[f"{b}_h"] > 0].nunique()), "study sections with a target within reach": int(T.code[has].nunique()),
                "evaluations in the band": int(tot[f"{b}_evaluations"]), "evaluations with a target within reach": int(tot[f"{b}_evaluations_r"]),
                "targets (application x reviewer)": int(tot[f"{b}_reviewers"]), "targets within reach (application x reviewer)": int(tot[f"{b}_reviewers_r"]),
                "target-evaluations": int(tot[f"{b}_targets"]), "target-evaluations within reach": int(tot[f"{b}_targets_r"]),
                "effective number of targets within reach (Kish)": ra.sum() ** 2 / tot[f"{b}_square"], "effective number of applications (Kish)": ra.sum() ** 2 / (ra**2).sum(),
                "effective number of study sections (Kish)": sec.sum() ** 2 / (sec**2).sum()})
    n = T[f"{b}_h"].to_numpy() > 0
    chk[label] = {
        "largest difference from the stored application-level table": {x: float((T[f"{b}_{x}"] - S[f"dt_{b}_{x}"])[n].abs().max()) for x in ("k", "av", "att_el", "inel", "inel_rb", "disp", "disp_rb", "loss", "rb", "fa", "adv")},
        "main result and interval, difference from the stored ones": [whole[i] - old[k] for i, k in enumerate(("estimate", "lo", "hi"))],
        "share within reach equals the stored availability": abs(est["targets within reach"] - stored[(f"designated target: {label}", "1 recruit available for the designated target")]["estimate"]) < 1e-9,
        "conditional difference equals the stored check of the main program": abs(extra - old_counts["check_difference_per_fit_advantage_of_those_targets_pct"]) < 1e-9,
        "difference of the two levels equals the conditional difference": abs(est["fit advantage lost, designated target"] - est["fit advantage lost, roster-blind"] - extra) < 1e-9,
        "all of the main difference comes from targets within reach": abs((tot[f"{b}_loss"] - tot[f"{b}_rb"]) - (tot[f"{b}_r_loss"] - tot[f"{b}_r_rb"])) < 1e-9,
        "product equals the main result": abs(share * extra / 100 - whole[0]) < 1e-9,
        "resamples": B, "resamples in which the product equals the main result": int((np.abs((sb[f"{b}_r_adv"] / sb[f"{b}_adv"]) * ((sb[f"{b}_r_loss"] - sb[f"{b}_r_rb"]) / sb[f"{b}_r_adv"]) - (sb[f"{b}_loss"] - sb[f"{b}_rb"]) / sb[f"{b}_adv"]) < 1e-12).sum())}
os.makedirs(OUT, exist_ok=True)
pd.DataFrame(rows).to_csv(f"{OUT}/conditional_targeting.csv", index=False, float_format="%.6f")
pd.DataFrame(dec).to_csv(f"{OUT}/decomposition.csv", index=False, float_format="%.6f")
pd.DataFrame(cnt).to_csv(f"{OUT}/counts.csv", index=False, float_format="%.1f")
chk = json.loads(json.dumps(chk, default=lambda x: x.item()))      # numpy values to plain ones
json.dump(chk, open(f"{OUT}/checks.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(dec).set_index("targets").T.round(4).to_string())
print(pd.DataFrame(cnt).set_index("targets").T.round(1).to_string())
print(json.dumps(chk, indent=1))
