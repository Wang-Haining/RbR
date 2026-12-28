"""The test by earlier rosters with co-PIs placed by records dated before the due date only, and with other readings of the school.

    uv run python -I src/use_exante/places.py        # after evidence.py

Placements that never look past the due date T
  own award          the co-PI's latest own NIH award of the five years before T, of any type
  any record         the same; without one, the institution of the co-PI's latest other record before T (affiliation years of
                     the OpenAlex profile, papers with the contact PI, papers acknowledging the award)
  label, dated       the label of the main analysis, kept only when a record before T names the same institution
Two readings of each: complete cases, applications whose co-PIs are all placed (the sample changes); and a lower count on the
applications of the main analysis, where a co-PI without a place counts as no co-PI. The second is not an estimate.
Writes places.csv, places_samples.csv and schools.csv to results/nih/use_exante/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import lines, show  # noqa: E402
from shared import KEEP_IN, RESULTS, UN, WORK, M, su  # noqa: E402

T = UN["load"]()
A0 = T["apps"].copy()
G = pd.read_parquet(KEEP_IN / "copi_places.parquet")
G["due"] = G["due"].values.astype("datetime64[D]")

# the own-award rule for everyone, checked against the stored one
P = pd.read_parquet(WORK / "out" / "dept_rule" / "pi_dept.parquet", columns=["pi_id", "when", "cid"])
P = P[(P["cid"] != "") & P["pi_id"].isin(set(G["pi_id"]))]
q = G.reset_index().merge(P, on="pi_id")
d, w = q["due"].to_numpy("datetime64[D]"), q["when"].to_numpy("datetime64[D]")
q = (
    q[(w < d) & (w >= d - np.timedelta64(5 * 365, "D"))]
    .sort_values(["index", "when"], kind="stable")
    .drop_duplicates("index", keep="last")
)
G["own"] = G.index.map(q.set_index("index")["cid"]).fillna("")
# the rule of the main analysis reads research project awards; pi_dept.parquet holds every NIH award of a contact PI
base_row = G["rule_cid"].fillna("") != ""
print(
    f"own award of the rule {int(base_row.sum())} of {len(G)} | any NIH award of the five years before T {int((G['own'] != '').sum())} | where both exist, same institution "
    f"{100 * (G.loc[base_row & (G['own'] != ''), 'own'] == G.loc[base_row & (G['own'] != ''), 'rule_cid']).mean():.1f}%"
)
G["own"] = np.where(base_row, G["rule_cid"], G["own"])
G["label"] = G["cid_B"].fillna("")  # no label row: no candidate institution was found
G["any"] = np.where(G["own"] != "", G["own"], G["latest_before"].fillna(""))
E = pd.read_parquet(WORK / "copi" / "copi_labels_final.parquet")
ev = pd.read_parquet(KEEP_IN / "label_evidence.parquet")
G = G.merge(ev, on=["pi_id", "due"], how="left")
G["dated"] = np.where(
    G["evidence"].isna()
    | G["evidence"].isin(["own award before the due date", "other record before the due date"]),
    G["label"],
    "",
)

multi = (
    pd.concat([T["members_due"][["cid", "multi"]], T["copis"][["cid", "multi"]]])
    .drop_duplicates("cid")
    .set_index("cid")["multi"]
)
K = (
    T["copis"]
    .drop_duplicates(["project_num", "pi_id", "cid"])
    .set_index(["project_num", "pi_id", "cid"])[["st_Tb", "mk_Tb"]]
)
home = A0.set_index("project_num")["cid"]
G["home"] = G["project_num"].map(home)


def copis(col: str) -> pd.DataFrame:
    x = G[(G[col] != "") & (G[col] != G["home"])][["project_num", "pi_id", col]].rename(columns={col: "cid"})
    x = x.join(K, on=["project_num", "pi_id", "cid"])
    x["multi"] = x["cid"].map(multi).fillna(False).astype(bool)
    x["st_Tb"] = (
        x["st_Tb"].fillna(0).astype(int)
    )  # school not looked up for a new place: unknown, counts at any school
    x["mk_Tb"] = x["mk_Tb"].fillna(0).astype(np.int64)
    one = ~x["multi"]
    x.loc[one, "st_Tb"], x.loc[one, "mk_Tb"] = 3, su.ALL
    return x


stored = M.compared(pd.read_parquet(UN["UNITS"] / "due.parquet"))
base = set(stored["project_num"])
rows, samp = lines("Main analysis (labels)", stored, M.fit(stored, arms=("on",))), []
# gate: the label placement built here gives the stored table
T["copis"] = copis("label")
T["apps"] = A0.assign(outside=A0["project_num"].isin(set(T["copis"]["project_num"])))
U = M.compared(UN["due_units"](T))
print(
    "label placement built here: units",
    len(U),
    "of",
    len(stored),
    "| co-PI institutions, ranks 1-3",
    U[U["band"] == "1-3"].groupby("unit")["hit"].agg(["size", "sum"]).to_dict("index"),
)
assert set(U["project_num"]) == base and U["hit"].sum() == stored["hit"].sum()
for col, name in (
    ("own", "own award before the due date"),
    ("any", "any record before the due date"),
    ("dated", "label with a record before the due date"),
):
    known = G.groupby("project_num")[col].agg(lambda s: (s != "").all())
    X = copis(col)
    T["copis"] = X
    T["apps"] = A0.assign(outside=A0["project_num"].isin(set(X["project_num"]) & set(known.index[known])))
    U = M.compared(UN["due_units"](T))
    rows += lines(f"Complete cases: {name}", U, M.fit(U, arms=("on",)))
    ids = set(U["project_num"])
    both = ids & base
    z = G[G["project_num"].isin(base)]
    g = G[(G["label"] != "") & (G[col] != "")]
    samp.append(
        {
            "placement": name,
            "co_pis_on_the_main_applications": len(z),
            "placed_%": 100 * (z[col] != "").mean(),
            "same_institution_as_the_label_%": 100 * (g[col] == g["label"]).mean(),
            "applications": len(ids),
            "also_in_main_analysis": len(both),
            "left": len(base - ids),
            "new": len(ids - base),
        }
    )
    s = stored[stored["project_num"].isin(both)]
    rows += lines(f"Main analysis on the applications kept: {name}", s, M.fit(s, arms=("on",)))
    # lower count on the applications of the main analysis
    T["apps"] = A0.assign(outside=A0["project_num"].isin(set(stored["project_num"])))
    V = UN["due_units"](T)
    V = V[V["project_num"].isin(base)]
    t = V[V["band"] == "1-3"].groupby("unit")["hit"].agg(["size", "sum"])
    samp[-1] |= {
        "lower_count_listed": int(t.loc["on", "sum"]),
        "of_listed": int(t.loc["on", "size"]),
        "lower_count_off_roster": int(t.loc["off", "sum"]),
        "of_off_roster": int(t.loc["off", "size"]),
    }
R, S = pd.DataFrame(rows), pd.DataFrame(samp)
R.to_csv(RESULTS / "places.csv", index=False)
S.to_csv(RESULTS / "places_samples.csv", index=False)
show(R, ("1-3",))
print(S.round(1).T.to_string())

# ---- unknown schools: the co-PI counted at any school of the university, and only where both schools are on record
T["apps"], T["copis"] = A0, UN["load"]()["copis"]
rows = []
for col, name in (
    ("hit", "Main analysis: an unknown school counts"),
    ("hit_inst", "A co-PI at any school of the university counts"),
    ("hit_lo", "Only a co-PI whose school is on record counts"),
):
    d = stored.assign(hit=stored[col])
    rows += lines(name, d, M.fit(d, arms=("on",)))
k = M.compared(stored[(stored["sch"] != "unknown")])
rows += lines(
    "Units of known school, co-PIs whose school is on record",
    k.assign(hit=k["hit_lo"]),
    M.fit(k.assign(hit=k["hit_lo"]), arms=("on",)),
)
Q = pd.DataFrame(rows)
Q.to_csv(RESULTS / "schools.csv", index=False)
show(Q, ("1-3",))
