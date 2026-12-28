"""The test by earlier rosters with the institutions' earlier funding strength, field expertise and collaboration network added to the model.

    uv run python -I src/use_exante/history.py                       # after history_measures.py; a minute on a laptop
    COI_WORK=data/work uv run python -I src/use_exante/history.py    # from the coded table

Model 1 is the test by earlier rosters: a linear probability model with application fixed effects, fit bands and fifths of institution size and of the
reviewer's paper count. Model 2 adds the 13 measures of history_measures.py. The script reads records/history.parquet and nothing else. Every model
uses the same units and the same 2,000 resamples of study sections (seed 42), so the difference between two models has its own interval. Writes to
results/nih/use_exante/, per 1,000 institutions:

history.csv         adjusted difference between listed and off-roster institutions by band of fit, and ranks 1 to 3 minus ranks 11 and below
history_change.csv  Model 1 minus the other model in each band, and that change at ranks 1 to 3 minus the change at ranks 11 and below
history_units.csv   institutions and institutions with a co-PI, by group and band

A change between two models is not the share of the difference that a mechanism explains: part of the five years before the due date can
fall after the reviewer took the seat."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import KEEP_IN, RESULTS, M  # noqa: E402

FUNDING = ["projects", "cost", "growth"]
FIELD = ["section_pis", "group_pis", "nearest"]
NETWORK = ["pi_wrote", "pi_papers", "pi_shared", "joint_papers", "joint_strength", "joint_projects", "no_ror"]
SAME = [
    "projects",
    "section_pis_r01",
    "group_pis_r01",
    "nearest_terms",
    *NETWORK,
]  # measures that exist for both windows
EARLY = ["projects_early", "section_pis_r01_early", "group_pis_r01_early", "nearest_terms_early"]
EARLY += [f"{v}_early" for v in NETWORK[:-1]] + ["no_ror"]
MODELS = {
    "Model 1": [],
    "Model 1 + funding strength": FUNDING,
    "Model 1 + field expertise": FIELD,
    "Model 1 + collaboration network": NETWORK,
    "Model 2": [*FUNDING, *FIELD, *NETWORK],
    "Model 2, standing reviewers' own awards left out of the field measures": [
        *FUNDING,
        *(f"{v}_others" for v in FIELD),
        *NETWORK,
    ],
    "Model 2, measures that exist for both windows, up to the due date": SAME,
    "Model 2, the same measures, up to three years before the due date": EARLY,
}
BANDS = ("1-3", "4-10", "11+")
D = pd.read_parquet(KEEP_IN / "history.parquet")
sections = sorted(D["code"].unique())
W = M.weights(len(sections))
F = {}
for name, extra in MODELS.items():
    F[name] = M.fit(D, arms=("on",), extra=tuple(extra), sections=sections, W=W)
    assert set(extra) <= set(F[name]["names"]), name
    print(f"{name}: {len(extra)} measures, resamples of lower rank {F[name]['low_rank_draws']}", flush=True)


def value(name: str) -> dict:
    """The estimate and its resamples in each band, and for ranks 1 to 3 minus ranks 11 and below."""
    f = F[name]
    v = {f"ranks {b}": (f["beta"][i], f["bb"][:, i]) for b in BANDS for i in [f["names"].index(f"on:{b}")]}
    a, b = v["ranks 1-3"], v["ranks 11+"]
    return v | {"ranks 1-3 minus ranks 11+": (a[0] - b[0], a[1] - b[1])}


size = {
    "applications": D["project_num"].nunique(),
    "study_sections": len(sections),
    "institutions_in_model": len(D),
}
rows, change = [], []
base = value("Model 1")
for name, extra in MODELS.items():
    v = value(name)
    for band, (est, draws) in v.items():
        rows.append(
            {"model": name, "measures_added": len(extra), "row": band, **M.summary(est, draws), **size}
        )
    if extra:
        d = {b: (base[b][0] - v[b][0], base[b][1] - v[b][1]) for b in v}
        for band, (est, draws) in d.items():
            label = band.replace("minus ranks", "minus change at ranks")
            change.append(
                {"model": name, "change": f"Model 1 minus this model, {label}", **M.summary(est, draws)}
            )
R, C = pd.DataFrame(rows), pd.DataFrame(change)
N = D.assign(group=D["unit"].map({"on": "listed", "off": "off-roster"})).groupby(
    ["band", "group"], as_index=False
)["hit"]
N = N.agg(institutions="size", with_a_co_pi="sum")
R.to_csv(RESULTS / "history.csv", index=False)
C.to_csv(RESULTS / "history_change.csv", index=False)
N.to_csv(RESULTS / "history_units.csv", index=False)
print(R.drop(columns=list(size)).round(2).to_string(index=False))
print(C.round(2).to_string(index=False))
print(N.to_string(index=False))
