"""Estimate the model's inputs from public review data and write results/exclusion/calib.json.

    REVIEW_PUBLIC=... uv run python -I src/exclusion/calibrate.py

Gallo et al. (2016, PLOS ONE, S1 File): two reviewers per application, each with a merit score and a
self-rated expertise for that application. From pairs within an application: the score shift per SD of
expertise (bias), the change in log disagreement variance per SD of the pair's mean expertise (noise), and
the single-reviewer reliability. Erosheva et al. (2020, Science Advances, public subset): preliminary
overall impact scores of NIH R01 reviews, one row per application and reviewer (reviews.py), on applications
with two or more scores, for the single-reviewer reliability at NIH. Scores are oriented
so that higher is better; intervals are percentile bootstraps over applications. Hesselberg et al. (2026,
PLOS ONE, four Norwegian funders): at the Research Council of Norway, external experts and panel
reviewers score the same application, which gives a second, binary estimate of both quantities.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from reviews import nih_reviews, scored  # noqa: E402

from paths import RESULTS, REVIEW_PUBLIC  # noqa: E402

PUB = Path(REVIEW_PUBLIC)
OUT = RESULTS / "exclusion"
B = 2000
rng = np.random.default_rng(0)


def gallo():
    d = pd.read_csv(PUB / "gallo2016" / "gallo2016_S1.csv", lineterminator="\r")
    d.columns = [c.strip() for c in d.columns]
    d["merit"] = -d["SM"] / d["SM"].std()  # score SDs, higher is better
    d["exp"] = -(d["RE"] - d["RE"].mean()) / d["RE"].std()  # expertise SDs, higher is more expert
    g = d.sort_values("RevID").groupby("PropID")
    w = pd.DataFrame(
        {
            "dm": g["merit"].first() - g["merit"].last(),
            "de": g["exp"].first() - g["exp"].last(),
            "me": g["exp"].mean(),
        }
    )

    def est(w):
        bias = (w.dm * w.de).sum() / (w.de**2).sum()
        r2 = (w.dm - bias * w.de) ** 2
        x = w.me - w.me.mean()
        logvar = (x * np.log(r2 + 0.01)).sum() / (x**2).sum()
        rho = 1 - (w.dm**2 / 2).mean()  # score variance is 1
        return bias, logvar, rho

    return w, est


def nih():
    d = scored(nih_reviews(PUB))
    g = d.groupby("APPLICATION_ID")["IMPACT_INIT"].agg(["mean", "var", "size"])

    def est(g):
        within = (g["var"] * (g["size"] - 1)).sum() / (g["size"] - 1).sum()
        n0 = (g["size"].sum() - (g["size"] ** 2).sum() / g["size"].sum()) / (len(g) - 1)
        grand = (g["mean"] * g["size"]).sum() / g["size"].sum()
        between = (g["size"] * (g["mean"] - grand) ** 2).sum() / (len(g) - 1)
        return ((between - within) / n0) / ((between - within) / n0 + within)

    return g, est, len(d)


def norway():
    d = pd.read_csv(PUB / "norway" / "grant_peer_review_241026.csv", low_memory=False)
    d = d.rename(columns={"review_type_fac": "type", "application_id_anonymized_fac": "app"})
    d = d[
        d["funder_name_fac"].eq("NRC") & d["type"].isin(["external_expert", "panel_member", "depth_reviewer"])
    ]
    d = d.dropna(subset=["reviewer_score_num"])
    d["z"] = (d["reviewer_score_num"] - d["reviewer_score_num"].mean()) / d["reviewer_score_num"].std()
    d["expert"] = d["type"].eq("external_expert")
    w = d.groupby(["app", "expert"])["z"].agg(["mean", "var", "size"]).unstack()
    w.columns = [f"{a}_{'e' if b else 'p'}" for a, b in w.columns]
    w = w.dropna(subset=["mean_e", "mean_p"])

    def est(w):
        v = w[(w.size_e >= 2) & (w.size_p >= 2)]
        return (w.mean_e - w.mean_p).mean(), np.log(v.var_e.mean() / v.var_p.mean())

    return w, est


def boot(frame, est):
    draws = np.array([est(frame.iloc[rng.integers(len(frame), size=len(frame))]) for _ in range(B)])
    return np.percentile(draws, [2.5, 97.5], axis=0).T


w, eg = gallo()
bias, logvar, rho = eg(w)
ci = boot(w, eg)
g, en, n_reviews = nih()
rho_nih = en(g)
ci_nih = np.percentile([en(g.iloc[rng.integers(len(g), size=len(g))]) for _ in range(B)], [2.5, 97.5])
wn, eno = norway()
bias_n, logvar_n = eno(wn)
ci_n = boot(wn, eno)
out = {
    "norway_nrc": {
        "applications": len(wn),
        "expert_minus_panel_score_sd": [bias_n, *ci_n[0]],
        "log_variance_ratio_expert_to_panel": [logvar_n, *ci_n[1]],
    },
    "gallo": {
        "applications": len(w),
        "bias_score_sd_per_expertise_sd": [bias, *ci[0]],
        "log_disagreement_variance_per_expertise_sd": [logvar, *ci[1]],
        "single_reviewer_reliability": [rho, *ci[2]],
    },
    "nih": {
        "applications": len(g),
        "reviews": n_reviews,
        "single_reviewer_reliability": [rho_nih, *ci_nih],
    },
    "funding_rates_fy2025_r01": {"lowest_institute": 0.05, "all_nih": 0.11, "highest_institute": 0.17},
}
(OUT / "calib.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    print(k, json.dumps(v, default=lambda x: round(float(x), 3)))
