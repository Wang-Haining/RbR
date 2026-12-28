"""Standing, temporary and mail reviewers among the new exclusions, and the base rate of a shared institution (NIH).

    uv run python -I src/supplementary/outside_co_pis/base_rate.py        # after counts.py

The base rate is the share of the other study sections' meetings of the same review cycle at which somebody of the outside co-PIs' institution sat.
Writes mail.csv and base_rate.csv to results/supplementary/outside_co_pis/."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import KEEP, RESULTS, paired  # noqa: E402

A = pd.read_parquet(KEEP / "apps_all.parquet").set_index("project_num")
TM = pd.read_parquet(KEEP / "team.parquet")
s0 = set(TM.loc[TM["role"] == "outside", "project_num"])
assert len(s0) == 4456
SEATS, SO = pd.read_parquet(KEEP / "seats.parquet"), pd.read_parquet(KEEP / "seats_outside.parquet")

# ---- standing, temporary and mail reviewers
new = SO[SO["new_main"]]
b = new.groupby("project_num")["temp"].agg(t="any", s=lambda s: (~s).any())
ML = pd.read_parquet(KEEP / "mail.parquet").drop_duplicates(["project_num", "person"])
mk, seated = (
    set(map(tuple, ML[["project_num", "person"]].to_numpy())),
    set(map(tuple, SEATS[["project_num", "person"]].to_numpy())),
)
X = pd.read_parquet(KEEP / "events_by_application.parquet")  # the applications of counts.py
assert set(b.index) == set(X.index[X["d_main"]]) and set(b.index[b["s"]]) == set(X.index[X["d_std_main"]])
assert not new.duplicated(["project_num", "person"]).any()
rows = [
    ("applications with a new exclusion by institution alone, reviewers seated at the meeting", len(b)),
    ("   a standing reviewer only", int((b["s"] & ~b["t"]).sum())),
    ("   a temporary reviewer only", int((~b["s"] & b["t"]).sum())),
    ("   both", int((b["s"] & b["t"]).sum())),
    ("seats", len(new)),
    ("   standing", int((~new["temp"]).sum())),
    ("   temporary", int(new["temp"].sum())),
    ("   the same person counted twice in an application", 0),
    (
        "mail reviewers at the co-PI's institution without another tie, outside every count above: applications",
        ML["project_num"].nunique(),
    ),
    ("   mail reviewers", len(mk)),
    ("   who also sat at the meeting", len(mk & seated)),
    ("   applications without any other new exclusion", len(set(ML["project_num"]) - set(b.index))),
    (
        "   applications with a new exclusion if mail reviewers were counted too",
        len(set(ML["project_num"]) | set(b.index)),
    ),
]
D = pd.DataFrame(rows, columns=["what", "n"])
D.to_csv(RESULTS / "mail.csv", index=False)
print("\n", D.to_string(index=False, max_colwidth=130))

# ---- the base rate
BR = pd.read_parquet(KEEP / "base_rate.parquet")
BR = BR[BR["kind"] == "outside co-PI"]
EV = pd.read_parquet(KEEP / "events_by_application.parquet")
if "project_num" not in EV.columns:
    EV = EV.reset_index(names="project_num")
unit, anys = set(SO.loc[SO["hi"], "project_num"]), set(EV.loc[EV["a"] & EV["c"], "project_num"])
P = pd.read_csv(RESULTS / "counts_base_rate.csv")
P = P[(P["institution"] == "outside co-PI") & (P["reviewers"] == "standing or temporary")].iloc[0]
own = paired(
    {"a": A.index.isin(s0) & A.index.isin(unit), "n": A.index.isin(s0)},
    A["code"],
    lambda s: 100 * s["a"] / s["n"],
)
rows = [
    (
        "somebody of the co-PI's university at the meeting, any school",
        len(anys),
        100 * len(anys) / len(s0),
        "4,456 applications, equal weights",
    ),
    ("somebody of the same unit: same school, or schools not known to differ", len(unit), own[0], "same"),
    ("   at least one of them without another tie: a new exclusion", len(b), 100 * len(b) / len(s0), "same"),
    (
        "   all of them tied to the team otherwise",
        len(unit) - len(b),
        100 * (len(unit) - len(b)) / len(s0),
        "same",
    ),
    (
        "the same unit at the other sections' meetings of the same cycle",
        None,
        float(P["other sections of the cycle, %"]),
        "4,456 applications, equal weights; each the share of the other sections' meetings (median 172)",
    ),
    (
        "   own meeting minus those",
        None,
        float(P["difference"]),
        f"95% interval {P['d_lo']:.2f} to {P['d_hi']:.2f}",
    ),
    (
        "sections of the same broad field only: own meeting",
        None,
        float(P["own meeting there, %"]),
        f"{int(P['applications with other sections of the same group']):,} applications",
    ),
    (
        "sections of the same broad field only: the other meetings",
        None,
        float(P["other sections of the same group, %"]),
        "same",
    ),
]
D = pd.DataFrame(rows, columns=["what", "applications", "%", "base"])
D["applications"] = D["applications"].astype("Int64")
D.to_csv(RESULTS / "base_rate.csv", index=False)
assert abs(own[0] - float(P["own meeting, %"])) < 1e-9 and unit >= set(b.index)
print("\n", D.round(2).to_string(index=False, max_colwidth=100))
