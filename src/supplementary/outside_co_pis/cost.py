"""What the new exclusions cost the panel in fit (NIH), with the method of Fig. 2.

    uv run python -I src/supplementary/outside_co_pis/cost.py        # after panels.py and exclusions.py

A share is the summed loss over the summed fit advantage of the panel before the exclusions (its fit minus the mean of the scored standing
reviewers), over the same applications and in the same pool. All intervals resample study sections, all columns of a row on the same draws.
Writes cost_loss.csv (by sample, pool and version of the school match, beside as many eligible reviewers removed at random) and
cost_temporary.csv (the same applications without and with temporary reviewers) to results/supplementary/outside_co_pis/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import KEEP, POOL, RESULTS, paired, share  # noqa: E402

A = pd.read_parquet(KEEP / "apps_all.parquet").set_index("project_num")
TM = pd.read_parquet(KEEP / "team.parquet")
P = pd.read_parquet(KEEP / "panels.parquet")
P["code"] = P["project_num"].map(A["code"])
assert P["code"].notna().all() and not P.duplicated(["project_num", "pool", "version"]).any()
outs = set(TM.loc[TM["role"] == "outside", "project_num"])
VER = {
    "main": "main: schools not known to differ",
    "sure": "sure: same school or one-school institution",
    "loose": "loose: any school of the university",
}


rows = []
for q in POOL:
    base = P[(P["pool"] == q) & (P["version"] == "main")]
    for v in VER:
        t = P[(P["pool"] == q) & (P["version"] == v)].set_index("project_num")
        x = base.set_index("project_num")[["adv", "code"]].copy()
        for c in ("loss", "rand", "on_panel", "removed"):
            x[c] = t[c].reindex(x.index).fillna(0.0)
        x = x[
            (x["removed"] == 0) | x.index.isin(outs)
        ]  # the others: applicant institution not linked, the co-PI may be inside
        for lab, y in (
            ("all funded applications with a panel", x),
            ("with an outside co-PI", x[x.index.isin(outs)]),
            ("with a new exclusion of a scored reviewer", x[x["removed"] > 0]),
        ):
            rows.append(
                {
                    "pool": POOL[q],
                    "match": VER[v],
                    "applications": lab,
                    "n": len(y),
                    "with a new exclusion": int((y["removed"] > 0).sum()),
                    "an excluded reviewer sat on a panel": int((y["on_panel"] > 0).sum()),
                    "no loss, %": 100 * (y["on_panel"] == 0).mean(),
                    "excluded reviewer on the panel, % of evaluations": 100 * y["on_panel"].mean(),
                    "reviewers excluded, mean": y["removed"].mean(),
                    **share(y),
                }
            )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "cost_loss.csv", index=False)
print(R.round(3).T.to_string(header=False))

# ---- without and with temporary reviewers, on the same applications
m = (
    P[P["version"] == "main"]
    .pivot(index="project_num", columns="pool", values=["adv", "loss", "rand", "removed", "on_panel"])
    .dropna()
)
m.columns = [f"{a}_{b}" for a, b in m.columns]
m["code"] = A["code"].reindex(m.index)
m = m[((m["removed_standing"] == 0) & (m["removed_all"] == 0)) | m.index.isin(outs)]
rows = []
for lab, y in (
    ("all funded applications", m),
    ("with an outside co-PI", m[m.index.isin(outs)]),
    ("a standing reviewer newly excluded", m[m["removed_standing"] > 0]),
    (
        "a standing or temporary reviewer newly excluded",
        m[(m["removed_standing"] > 0) | (m["removed_all"] > 0)],
    ),
):
    c = {
        "ls": y["loss_standing"],
        "as": y["adv_standing"],
        "la": y["loss_all"],
        "aa": y["adv_all"],
        "n": np.ones(len(y)),
    }
    f = {
        "standing only, %": lambda s: 100 * s["ls"] / s["as"],
        "with temporary, %": lambda s: 100 * s["la"] / s["aa"],
        "change, points": lambda s: 100 * (s["la"] / s["aa"] - s["ls"] / s["as"]),
        "relative change, %": lambda s: 100 * ((s["la"] / s["aa"]) / (s["ls"] / s["as"]) - 1),
        "standing only, fit units": lambda s: s["ls"] / s["n"],
        "with temporary, fit units": lambda s: s["la"] / s["n"],
        "change, fit units": lambda s: (s["la"] - s["ls"]) / s["n"],
        "relative change in the summed loss, fit units, %": lambda s: 100 * (s["la"] / s["ls"] - 1),
        "relative change in the summed fit advantage, %": lambda s: 100 * (s["aa"] / s["as"] - 1),
    }
    for k, g in f.items():
        a, lo, hi = paired(c, y["code"], g)
        rows.append({"applications": lab, "n": len(y), "quantity": k, "estimate": a, "lo": lo, "hi": hi})
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "cost_temporary.csv", index=False)
print(R.round(4).to_string(index=False))
n = R.drop_duplicates("applications").set_index("applications")["n"]
s = pd.read_csv(RESULTS / "exclusions_steps.csv").set_index(["pool", "step"])["applications"]
assert (
    n["a standing reviewer newly excluded"]
    == s[("standing", "an excluded reviewer who can sit on the panels")]
)
assert (
    n["a standing or temporary reviewer newly excluded"]
    == s[("standing or temporary", "compared with and without temporary reviewers")]
)
