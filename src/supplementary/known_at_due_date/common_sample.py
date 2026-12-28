"""NIH, the applications of Supplementary Fig. 1: the targeted loss under earlier rosters, with schools and candidates read from
records dated before the due date.

    uv run python -I src/supplementary/known_at_due_date/common_sample.py ROUTES SECTIONS BY_APPLICATION STORED OUT_CSV

ROUTES          nih_by_application.parquet of panelfit_nih.py run with UNIT=school
SECTIONS        loophole_by_application.parquet: the study section of each application
BY_APPLICATION  by_application.parquet of choices.py
STORED          gradient_long.csv of supplementary/common_sample

The sample, the denominator (the fit advantage before recent collaborators are recused) and the resamples (5,000
draws of study sections, seed 42) are those of supplementary/common_sample/common_sample.py. The script stops
unless the estimate and the interval of Supplementary Fig. 1 come back. replaced is explained in choices.py: `as stored` is the
main analysis and `all three` the choice with every input before the due date. change_points is the share lost
minus the share as stored, in percentage points, taken inside each draw for its interval (change_lo, change_hi).
"""

import sys

import numpy as np
import pandas as pd

routes, sections, by_app, stored, out = sys.argv[1:6]
d = pd.read_parquet(
    routes, columns=["project_num", "variant", "k", "route", "n_removed", "fix", "panel", "roster_mean"],
    filters=[("k", "==", "3"), ("variant", "in", ["main", "exante_year"]), ("route", "in", ["A", "max", "maxc"])],
)  # fmt: skip
w = d.pivot(
    index="project_num", columns=["variant", "route"], values=["fix", "panel", "roster_mean", "n_removed"]
)
rm = w["roster_mean", "main", "max"]
collab = (
    (w["n_removed", "main", "A"] > 0)
    & w["fix", "main", "A"].notna()
    & w["panel", "main", "A"].notna()
    & rm.notna()
)


def measured(v: str) -> pd.Series:
    return w["fix", v, "maxc"].notna() & w["panel", v, "maxc"].notna() & w["roster_mean", v, "maxc"].notna()


t = pd.DataFrame({"adv": w["panel", "main", "A"] - rm, "stored": w["fix", "exante_year", "maxc"]})
t = t[collab & measured("main") & measured("exante_year")]
R = pd.read_parquet(by_app, filters=[("variant", "==", "exante_year"), ("route", "==", "maxc")])
R = R.pivot(index="project_num", columns="mode", values="fix")
t = t.join(R[["as stored", "screen", "candidates", "reviewers", "all three"]])
assert np.abs(t["as stored"] - t["stored"]).max() < 1e-9
sec = pd.read_parquet(sections, columns=["project_num", "code"]).drop_duplicates("project_num")
t["section"] = sec.set_index("project_num")["code"].reindex(t.index)
print("applications", len(t), "| without a loss under a replacement", t.isna().sum().to_dict())
MODES = ["as stored", "screen", "candidates", "reviewers", "all three"]
ok = t[MODES].notna().all(axis=1)


def shares(z: pd.DataFrame) -> pd.DataFrame:
    S = z.groupby("section", sort=True)[MODES + ["adv"]].sum()
    G, rng, C = len(S), np.random.default_rng(42), []
    for i in range(0, 5000, 128):
        for row in rng.integers(0, G, size=(min(128, 5000 - i), G)):
            C.append(np.bincount(row, minlength=G))
    B, tot = np.array(C, float) @ S.to_numpy(), S.sum().to_numpy()
    e, b = 100 * tot[:-1] / tot[-1], 100 * B[:, :-1] / B[:, [-1]]
    rows = []
    for j, m in enumerate(MODES):
        lo, hi = np.percentile(b[:, j], [2.5, 97.5])
        clo, chi = np.percentile(b[:, j] - b[:, 0], [2.5, 97.5])
        rows.append((m, len(z), G, e[j], lo, hi, e[j] - e[0], clo, chi))
    names = [
        "replaced",
        "applications",
        "study_sections",
        "share_lost_pct",
        "lo",
        "hi",
        "change_points",
        "change_lo",
        "change_hi",
    ]
    return pd.DataFrame(rows, columns=names)


S = pd.read_csv(stored)
S = S[
    (S["cohort"] == "common")
    & (S["key"] == "aimed_before_due")
    & (S["denominator_kind"] == "collaborator base")
].iloc[0]
assert len(t) == S["n"]
full = shares(t.assign(**{m: t[m].fillna(t["as stored"]) for m in MODES}))
g = full.iloc[0]
gap = max(abs(g["share_lost_pct"] - S["estimate"]), abs(g["lo"] - S["lower"]), abs(g["hi"] - S["upper"]))
assert gap < 1e-9, gap
print(f"stored estimate and interval come back, largest gap {gap:.1e}")
T = shares(t[ok])
T.to_csv(out, index=False)
print(T.to_string(index=False))
