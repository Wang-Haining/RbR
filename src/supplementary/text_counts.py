"""Counts of the samples and of the data flow, and four sets of sums behind Fig. 4d, that no other result file holds.

    REVIEW_PUBLIC=... uv run python -I src/supplementary/text_counts.py

Runs last: it counts rows of tables that the other programs have written, and needs the review workbook of the co-PI affiliations in
work/copi/ and both samples drawn for the comparison of fit measures (work/out/validate_v*.csv, the final one, and
work/out/validate_seed_old/, the initial one). Writes results/nih/flow/text_counts.csv, one row per count. Only totals are written or
printed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "use_exante"), str(SRC / "exclusion")]
import model as M  # noqa: E402
from reviews import nih_reviews  # noqa: E402

from paths import IN, OUT, RESULTS, REVIEW_PUBLIC, WORK  # noqa: E402

ROWS = []


def put(key: str, value) -> None:
    v = float(value)
    ROWS.append((key, int(v) if v == int(v) else v))


# ---- applications whose number lies before the first cluster of the review cycles read from application numbers
c = pd.read_parquet(OUT / "supplementary/review_cycle/cycles.parquet", columns=["by_number"])
put("review cycle: applications numbered before the first cluster", (c["by_number"] == 3 * 2013 - 1).sum())

# ---- ranked applications due early enough for the award records of the preceding five years to be incomplete
a = pd.read_parquet(OUT / "collab_B/apps.parquet", columns=["due"])
put("ranked applications due before October 2018", (pd.to_datetime(a["due"]) < pd.Timestamp("2018-10-01")).sum())

# ---- standing seats and the institutions they are linked to
canon = json.loads((IN / "canon.json").read_text())
r = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("")
r = r[r["section"].isin(["CHAIRPERSON", "MEMBERS"])].drop_duplicates(["agenda", "person"])
r = r[r["temp"] != "True"]
name = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
put("standing seats", len(r))
put("standing seats linked to an institution", (name.map(lambda x: canon.get("R:" + x, "")) != "").sum())

# ---- co-PI affiliations checked by hand
u = pd.read_excel(WORK / "copi/copi_institution_review_reviewed.xlsx", sheet_name="Review_unknown", dtype=str)
one = u[u["priority"] == "1"]
found = one["map_method"].notna()  # the institution named was matched to one campus
hand = "co-PI institutions checked by hand: "
put(hand + "medium confidence, institution with a standing reviewer", found.sum())
put(hand + "campus unresolved", (~found).sum())
put(hand + "high confidence, differs from the simpler rule", (u["priority"] == "2").sum())

# ---- the initial and the final sample for the comparison of fit measures
v1, o1, v2, o2 = (pd.read_csv(d / f"validate_v{i}.csv") for i in (1, 2) for d in (OUT, OUT / "validate_seed_old"))
cycles, old = (set(map(tuple, d[["cyc", "cyc_year"]].drop_duplicates().to_numpy())) for d in (v1, o1))
assert cycles == old
inner = [set(d.loc[d["rank_irg"].notna(), "project_num"]) for d in (v1, o1)]
pairs = [set(map(tuple, d[["person", "project_num"]].astype(str).to_numpy())) for d in (v2, o2)]
put("validation samples: review cycles", len(cycles))
put("validation samples: applications in both", len(set(v1["project_num"]) & set(o1["project_num"])))
put("validation samples: applications in both, within groups", len(inner[0] & inner[1]))
put("validation samples: reviewer-award pairs in both", len(pairs[0] & pairs[1]))

# ---- applications with a collaborator exclusion and a target on the meeting roster, but none on earlier rosters
P = pd.read_parquet(
    OUT / "panel_fit_routes_school/nih_by_application.parquet",
    columns=["project_num", "variant", "route", "k", "n_removed", "fix"],
    filters=[("k", "==", "3"), ("variant", "in", ["main", "exante_year"])],
)
main, earlier = (P[P["variant"] == v] for v in ("main", "exante_year"))
target = [set(d.loc[(d["route"] == "maxc") & d["fix"].notna(), "project_num"]) for d in (main, earlier)]
tie = set(main.loc[(main["route"] == "A") & (main["n_removed"] > 0) & main["fix"].notna(), "project_num"])
lost, roster = (tie & target[0]) - target[1], set(earlier["project_num"])
put("collaborator comparison: no standing reviewer listed in the year before the due date", len(lost - roster))
put("collaborator comparison: no institution with a potential recruit on the earlier rosters", len(lost & roster))

# ---- study sections of two samples whose files hold the applications only
section = pd.read_parquet(OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"])
section = section.set_index("project_num")["code"]
four = ["main", "temp", "exante_year", "exante_year_temp"]
P = pd.read_parquet(
    OUT / "panel_fit_routes_school/nih_by_application.parquet",
    columns=["project_num", "fix", "panel", "roster_mean"],
    filters=[("k", "==", "3"), ("route", "==", "maxc"), ("variant", "in", four)],
).dropna()
n = P["project_num"].value_counts()
put("ranked with either roster and either pool: applications", (n == 4).sum())
put("ranked with either roster and either pool: study sections", section.reindex(n.index[n == 4]).nunique())
X = pd.read_parquet(OUT / "supplementary/outside_co_pis/events_by_application.parquet", columns=["code", "a"])
put("applications with an outside co-PI", X["a"].sum())
put("applications with an outside co-PI: study sections", X.loc[X["a"], "code"].nunique())

# ---- the public scores: reviews listed in two study groups, and reviewers per discussed application (as in src/exclusion/transfer.py)
d = nih_reviews(REVIEW_PUBLIC)
listed = pd.read_csv(Path(REVIEW_PUBLIC) / "erosheva_nih/NIH-public-data_Erosheva-et-al.csv", usecols=["APPLICATION_ID"])
put("reviews listed in two groups", len(listed) - len(d))
final = pd.to_numeric(d["IMPACT_FINAL"], errors="coerce").notna().groupby(d["APPLICATION_ID"]).sum()
size = d.groupby("APPLICATION_ID").size()
n = size[(final == size) & (size >= 2)]
assert n.between(2, 5).all()
for i in (2, 3, 4, 5):
    put(f"discussed applications by number of reviewers: {i}", (n == i).sum())

# ---- by earlier rosters: applications with both types of institution in a rank band
D = M.compared(pd.read_parquet(OUT / "use_exante/due.parquet"))
for b in ("1-3", "4-10", "11+"):
    t = D[D["band"] == b]
    kinds = t.groupby("project_num")["unit"].nunique()
    both = t[t["project_num"].isin(kinds.index[kinds == 2])]
    put(f"both types of institution, applications: ranks {b}", both["project_num"].nunique())
    if b == "1-3":
        put("both types at ranks 1-3: listed institutions with a co-PI", both.loc[both["unit"] == "on", "hit"].sum())
t = D[(D["band"] == "unscored") & (D["unit"] == "on") & D["hit"].astype(bool)]
put("applications with a co-PI at a listed institution without a scored reviewer", t["project_num"].nunique())

# ---- the same comparison: institutions whose papers cannot be found
h = pd.read_parquet(OUT / "use_exante/records/history_counts.parquet", columns=["no_ror"])
put("pairs of an institution without a ROR identifier, %", 100 * h["no_ror"].mean())

# ---- by attendance: what the applications with an outside co-PI contribute
U = pd.read_parquet(OUT / "open/strategic_B_past_school/units.parquet", columns=["project_num", "unit", "band", "hit"])
A = pd.read_parquet(OUT / "use_members/apps.parquet")
A = A[(A["ext"].map(len) > 0) & A["in_test"]].set_index("project_num")
kinds = U.groupby("project_num")["unit"].agg(set).reindex(A.index)
kinds = kinds.map(lambda x: x if isinstance(x, set) else set())
on = kinds.map(lambda x: "on" in x)
early = pd.to_datetime(A["due"]) < pd.to_datetime(A["sec_first_roster"])
put("attendance: applications with an outside co-PI", len(A))
put("attendance: with listed institutions", on.sum())
put("attendance: no listed institution, due before the first roster", (~on & early).sum())
put("attendance: institutions of newly listed reviewers only, due before the first roster", (early & (kinds.map(lambda x: x == {"unseen"}))).sum())
put("attendance: no institution, due before the first roster", (early & (kinds.map(len) == 0)).sum())
new = set(kinds.index[kinds.map(lambda x: {"on", "unseen"} <= x)])
t = U[U["project_num"].isin(new) & (U["unit"] == "unseen") & (U["band"] == "1-3")]
label = "newly listed reviewers' institutions at ranks 1-3, applications with both types: "
put(label + "all", len(t))
put(label + "with a co-PI", t["hit"].sum())

# ---- the best match alone, and the panel after excluding its institution
L = pd.read_parquet(OUT / "strategic_B/loophole_by_application.parquet", columns=["replacement_dsd"])
put("best match alone: lower quartile of the loss, roster SD", L["replacement_dsd"].quantile(0.25))
L = pd.read_parquet(OUT / "open/strategic_B_past_school/loophole_by_application.parquet", columns=["project_num", "reachable"])
T = pd.read_parquet(OUT / "panel_fit_B_school/temp_by_application.parquet", columns=["project_num", "loss_main"])
t = L[L["reachable"]].merge(T, on="project_num", validate="one_to_one")["loss_main"]
put("best match's institution, a potential recruit there: applications", t.notna().sum())
put("best match's institution, a potential recruit there: median loss, roster SD", t.median())

# ---- outside co-PIs traced in the coauthorship network
C = pd.read_parquet(OUT / "collab_B/distance_calibration.parquet", columns=["project_num", "copi", "linked"])
C = C[C["linked"]]
put("co-PIs traced in the coauthorship network: distinct", C["copi"].nunique())
put("co-PIs traced in the coauthorship network: applications", C["project_num"].nunique())

# ---- the comparison of recruitment choices
K = OUT / "supplementary/counterfactual_recruitment"
S = pd.read_parquet(K / "tab/apps.parquet", columns=["copi_linked", "copi_npap"])
put("counterfactual comparison: outside co-PI linked to OpenAlex", S["copi_linked"].sum())
m = S["copi_linked"] & S["copi_npap"].between(5, 300)
put("counterfactual comparison: outside co-PI with 5 to 300 papers in five years", m.sum())
R = pd.concat(pd.read_parquet(f, columns=["kind"]) for f in sorted((K / "simf").glob("ref-*.parquet")))
put("counterfactual comparison: pairs of scientists behind the threshold", (R["kind"] == "same").sum())
T = pd.read_parquet(K / "res/app_level.parquet", columns=[f"dt_{b}_{x}" for b in ("all", "r1_3", "r4_10", "r11") for x in ("adv", "loss", "rb")])
for b, name in (("all", "all targets"), ("r1_3", "ranked 1 to 3"), ("r4_10", "ranked 4 to 10"), ("r11", "ranked 11 or lower")):
    for x, what in (("adv", "fit advantage"), ("loss", "loss, designated target"), ("rb", "loss, roster-blind")):
        put(f"designated target, {name}: summed {what}", T[f"dt_{b}_{x}"].sum())

out = pd.DataFrame(ROWS, columns=["key", "value"])
assert out["key"].is_unique and np.isfinite(out["value"].astype(float)).all()
(RESULTS / "nih/flow").mkdir(parents=True, exist_ok=True)
out.to_csv(RESULTS / "nih/flow/text_counts.csv", index=False)
print(out.to_string(index=False))
