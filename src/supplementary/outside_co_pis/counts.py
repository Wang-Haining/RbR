"""How many reviewers became ineligible because of the institution of an outside co-PI, by event and population (NIH). Counts only.

    uv run python -I src/supplementary/outside_co_pis/counts.py        # after ties.py and panels.py

Writes to results/supplementary/outside_co_pis/:
counts_events.csv        events a to f for each population (applications, share, 95% interval)
counts_seats.csv         reviewers at the co-PIs' institutions, by what else ties them to the team
counts_quantities.csv    applications, applications x institutions, seats and distinct reviewers, by version of the school match
counts_joint.csv         several outside co-PIs: joint count and each co-PI's own contribution
counts_unknown.csv       what is not known
counts_base_rate.csv     somebody of the co-PI's institution at the meeting against the meetings of other sections in the same cycle"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import KEEP, RESULTS, UN, WORK, M, paired, ratio  # noqa: E402

A = pd.read_parquet(KEEP / "apps_all.parquet")
TM = pd.read_parquet(KEEP / "team.parquet")
Q = pd.read_parquet(KEEP / "seats.parquet")
SP = pd.read_parquet(KEEP / "seat_pi.parquet")
E = pd.read_parquet(KEEP / "events.parquet").set_index("project_num")
CP = pd.read_parquet(KEEP / "collab_by_pi.parquet")
ML = pd.read_parquet(KEEP / "mail.parquet")
BR = pd.read_parquet(KEEP / "base_rate.parquet")
A = A.set_index("project_num")
assert len(A) == 48852 and A.index.is_unique
KEY = ["project_num", "person"]

# ---- every seat at an outside co-PI's institution, with what else ties the reviewer
o = SP[SP["role"] == "outside"]
S = o.groupby([*KEY, "temp", "cid", "multi"])[["hi", "lo"]].any().reset_index()
S = S.merge(
    Q[
        [
            *KEY,
            "co20",
            "c_grant",
            "pi_is_reviewer",
            "c_inst_org",
            "c_inst_canon",
            "untied_A",
            "matched",
            "sim_specter2",
        ]
    ],
    on=KEY,
    how="left",
    validate="one_to_one",
)
assert S["untied_A"].notna().all() and not S.duplicated(KEY).any()
g = CP.assign(tie=CP["paper"] | CP["award"], out=CP["role"] == "outside")
rest = g[g["tie"] & ~g["out"]].groupby(KEY).size().rename("rest").reset_index()
S = S.merge(rest, on=KEY, how="left")
collab = S["co20"] | S["c_grant"]
home = S["c_inst_org"] | S["c_inst_canon"]
S["why"] = np.select(
    [S["untied_A"], home, S["pi_is_reviewer"], collab & S["rest"].notna(), collab],
    [
        "no other tie: new exclusion by institution alone",
        "also at the applicant institution (identifier match)",
        "is a PI of the application",
        "also collaborated with the contact PI or a co-PI inside",
        "also collaborated, with outside co-PIs only",
    ],
    "?",
)
assert (S["why"] != "?").all()
for v, c in (("main", S["hi"]), ("sure", S["lo"]), ("loose", True)):
    S["new_" + v] = S["untied_A"] & c
S.to_parquet(KEEP / "seats_outside.parquet", index=False)
rows = []
for (t, w), x in S.groupby(["temp", "why"]):
    rows.append(
        {
            "reviewers": "temporary" if t else "standing",
            "tie": w,
            "seats": len(x),
            "same school or not known to differ": int(x["hi"].sum()),
            "same school for certain": int(x["lo"].sum()),
            "applications (main match)": x.loc[x["hi"], "project_num"].nunique(),
            "distinct reviewers (main match)": x.loc[x["hi"], "person"].nunique(),
        }
    )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "counts_seats.csv", index=False)
print(R.to_string(index=False))

# ---- quantities
rows = []
for v, name in (
    ("new_main", "main: same university, schools not known to differ"),
    ("new_sure", "sure: same school, or one-school institution"),
    ("new_loose", "loose: same university, any school"),
):
    for lab, k in (("standing", ~S["temp"]), ("temporary", S["temp"]), ("standing or temporary", True)):
        x = S[S[v] & k]
        rows.append(
            {
                "match": name,
                "reviewers": lab,
                "applications": x["project_num"].nunique(),
                "applications x institutions": len(x[["project_num", "cid"]].drop_duplicates()),
                "seats": len(x),
                "distinct reviewers": x["person"].nunique(),
                "meetings": A.loc[x["project_num"].unique(), "agenda"].nunique(),
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "counts_quantities.csv", index=False)
print(R.to_string(index=False))

# ---- events by application
outs = TM[TM["role"] == "outside"]
X = pd.DataFrame(index=A.index)
X["code"] = A["code"]
X["a"] = X.index.isin(set(outs["project_num"]))
# b: the rosters of the year before the due date, schools as in the main analysis
u = pd.read_parquet(WORK / "out" / "school_rule" / "units.parquet")
u = u[u["kind"] == "due"].copy()
u["cid"] = u["uid"].str.split("|").str[0]
X["has_due"] = X.index.isin(set(u["project_num"]))
d = u[u["cid"] != ""].merge(outs[["project_num", "cid"]].drop_duplicates(), on=["project_num", "cid"])
X["b_loose"], X["b"] = X.index.isin(set(d["project_num"])), X.index.isin(set(d.loc[d["tie"], "project_num"]))
X["c"] = X.index.isin(set(S["project_num"]))
X["c_std"] = X.index.isin(set(S.loc[~S["temp"], "project_num"]))
for v in ("main", "sure", "loose"):
    X["d_" + v] = X.index.isin(set(S.loc[S["new_" + v], "project_num"]))
    X["d_std_" + v] = X.index.isin(set(S.loc[S["new_" + v] & ~S["temp"], "project_num"]))
ranked = (E["scored_standing"] >= 5) & (E["standing_eligible"] >= 4)
X["ranked"] = ranked.reindex(X.index)
for q, n in (("standing", "e_std"), ("all", "e_all")):
    for v in ("main", "sure", "loose"):
        X[f"{n}_{v}"] = ((E[f"{q}_top3_{v}"] > 0) & ranked).reindex(X.index) & X["a"]
        X[f"{n}1_{v}"] = (E[f"{q}_first_{v}"] & ranked).reindex(X.index) & X["a"]
# f: the best-matched listed reviewer without a tie to the rest of the team, applications of the member tables (2017 on)
T = UN["load"]()
V = T["members_due"]
ap = T["apps"]
X["in_f"] = X.index.isin(set(ap["project_num"]))
V = V[V["vis"] & V["sim"].notna() & V["project_num"].isin(set(ap.loc[ap["ext"].map(len) > 0, "project_num"]))]
V = V[~(V["inst_ror"] | V["co_else"] | V["name_else"] | V["g_else"])]
V = V.merge(A["cid"].rename("home").reset_index(), on="project_num")
V = V[(V["cid"] == "") | (V["cid"] != V["home"])]
n_ = V.groupby("project_num").size()
B1 = V.sort_values(["project_num", "sim"], ascending=[True, False], kind="stable").drop_duplicates(
    "project_num"
)
o2 = T["copis"].rename(columns={"st_Tb": "pst", "mk_Tb": "pmk"})[
    ["project_num", "pi_id", "cid", "pst", "pmk"]
]
j = B1.merge(o2, on=["project_num", "cid"], how="inner")
j = j[~((j["st_b"] >= 2) & (j["pst"] >= 2) & ((j["mk_b"] & j["pmk"]) == 0))]
at = set(j["project_num"])
X["f_place"] = X.index.isin(at)
seat = set(map(tuple, S.loc[S["new_main"], KEY].to_numpy()))
came = set(map(tuple, Q[KEY].to_numpy()))
j1 = j.drop_duplicates("project_num")
X["f_came"] = X.index.isin(
    {p for p, r in zip(j1["project_num"], j1["person"], strict=True) if (p, r) in came}
)
X["f"] = X.index.isin({p for p, r in zip(j1["project_num"], j1["person"], strict=True) if (p, r) in seat})
X["f_named"] = X.index.isin(set(B1["project_num"]))
X.to_parquet(KEEP / "events_by_application.parquet")

due = M.compared(pd.read_parquet(UN["UNITS"] / "due.parquet"))
b_apps = set(due["project_num"])
main = pd.read_csv(RESULTS.parents[1] / "nih" / "use_exante" / "estimates.csv").set_index(["key", "sample"])
main = main.loc[("roster before the due date", "applications with a co-PI at another institution")]
assert len(b_apps) == main["applications"]
POP = {
    "all funded applications": pd.Series(True, index=X.index),
    "applications with an outside co-PI": X["a"],
    "applications compared by earlier rosters": X.index.to_series().isin(b_apps),
}
LAB = [
    ("a", "a. co-PI at another institution", None),
    (
        "b",
        "b. that institution had a standing reviewer on the rosters of the year before the due date",
        "has_due",
    ),
    ("b_loose", "   same university, any school", "has_due"),
    ("c", "c. somebody of that university at the meeting", None),
    ("c_std", "   a standing reviewer", None),
    ("d_main", "d. at least one new exclusion", None),
    ("d_std_main", "   a standing reviewer", None),
    ("d_sure", "   same school for certain", None),
    ("d_loose", "   any school of the university", None),
    ("e_std_main", "e. a new exclusion among the three best-matched eligible standing reviewers", None),
    ("e_std1_main", "   the best-matched one", None),
    ("e_all_main", "e. among the three best-matched eligible standing or temporary reviewers", None),
    ("e_all1_main", "   the best-matched one", None),
    ("f_place", "f. the reviewer named in advance works at the co-PI's institution", "in_f"),
    ("f_came", "   and came to the meeting in any role", "in_f"),
    ("f", "   and is a new exclusion", "in_f"),
]
rows = []
for pop, m in POP.items():
    for c, lab, need in LAB:
        z = X[m & (X[need] if need else True)]
        k, n = int(z[c].sum()), len(z)
        p, lo, hi = ratio(z[c], np.ones(n), z["code"])
        rows.append(
            {
                "population": pop,
                "event": lab,
                "applications": k,
                "of": n,
                "%": 100 * p,
                "lo": 100 * lo,
                "hi": 100 * hi,
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "counts_events.csv", index=False)
print(R.round(2).to_string(index=False))
# among applications with a new exclusion
z = X[X["a"]]
for c, d_ in (("e_std_main", "d_std_main"), ("e_all_main", "d_main")):
    y = z[z[d_]]
    print(
        c,
        "given",
        d_,
        int(y[c].sum()),
        "of",
        len(y),
        [round(100 * v, 1) for v in ratio(y[c], np.ones(len(y)), y["code"])],
    )

# ---- applicant institution not linked, other schools of the applicant's university
nl = SP[SP["role"] == "applicant institution not linked"].drop_duplicates(KEY)
tie = pd.read_parquet(WORK / "out" / "school_rule" / "ties.parquet")
os_ = tie[tie["applicant_inst"] & tie["hi"] & ~tie["hi_contact"] & tie["only_inst"]]
# ---- joint and single contributions
m = o[o["hi"]].merge(S.loc[S["new_main"], KEY], on=KEY)
per = m.groupby(KEY)["pi_id"].nunique().rename("by").reset_index()
m = m.merge(per, on=KEY)
np_out = outs.groupby("project_num")["pi_id"].nunique()
rows = []
for lab, keep in (
    ("one outside co-PI", np_out == 1),
    ("two or more outside co-PIs", np_out >= 2),
    ("all", np_out >= 1),
):
    ps = set(np_out.index[keep])
    y = m[m["project_num"].isin(ps)]
    joint = y.drop_duplicates(KEY)
    alone = y.groupby(["project_num", "pi_id"]).size()
    last = y[y["by"] == 1].groupby(["project_num", "pi_id"]).size()
    rows.append(
        {
            "applications": lab,
            "n": len(ps),
            "outside co-PIs": int(np_out[keep].sum()),
            "applications with a new exclusion": joint["project_num"].nunique(),
            "new exclusions, all co-PIs removed together": len(joint),
            "sum over co-PIs, each added first": int(alone.sum()),
            "sum over co-PIs, each added last": int(last.sum()),
            "co-PIs who exclude somebody when added first": len(alone),
            "co-PIs who exclude somebody when added last": len(last),
        }
    )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "counts_joint.csv", index=False)
print(R.T.to_string(header=False))

# ---- the collaborative route of outside co-PIs, wherever the reviewer works
k = g[g["tie"]].groupby(KEY).agg(out=("out", "any"), other=("out", lambda s: (~s).any())).reset_index()
k = k[k["out"] & ~k["other"]].merge(
    Q[[*KEY, "temp", "cid", "c_inst_org", "c_inst_canon", "pi_is_reviewer"]], on=KEY
)
k = k[~(k["c_inst_org"] | k["c_inst_canon"] | k["pi_is_reviewer"])]
k = k.merge(S[[*KEY, "hi"]], on=KEY, how="left")
k["here"] = k["hi"].fillna(False).astype(bool)
print(
    "collaborated with outside co-PIs only: seats",
    len(k),
    "applications",
    k["project_num"].nunique(),
    "| at the co-PI's institution",
    int(k["here"].sum()),
    "| elsewhere: standing",
    int((~k["here"] & ~k["temp"]).sum()),
    "temporary",
    int((~k["here"] & k["temp"]).sum()),
    "applications",
    k.loc[~k["here"], "project_num"].nunique(),
)
inst = set(S.loc[S["new_main"], "project_num"])
print(
    "applications with an exclusion that outside co-PIs brought by any route:",
    len(inst | set(k["project_num"])),
    "| institution alone",
    len(inst),
)
k.to_parquet(KEEP / "collab_only_outside.parquet", index=False)

# ---- unknown
new = S[S["new_main"]]
un = [
    ("co-PI appearances", int((TM["role"] != "contact PI").sum()), int((TM["role"] != "contact PI").sum())),
    ("   institution unknown", int((TM["role"] == "institution unknown").sum()), None),
    (
        "   institution known, not linked to the rosters",
        int((TM["role"] == "institution not linked").sum()),
        None,
    ),
    (
        "   applicant institution not linked to the rosters",
        int((TM["role"] == "applicant institution not linked").sum()),
        None,
    ),
    ("   seats at the institutions of the last group, outside every count here", len(nl), None),
    ("outside co-PIs", len(outs), None),
    ("   institution assigned with less than high confidence", int((~outs["high"]).sum()), None),
    ("   institution that never appears on a roster", int((~outs["on_rosters"]).sum()), None),
    ("   no OpenAlex record (collaborations not seen)", int((~outs["has_openalex"]).sum()), None),
    (
        "   at an institution with several schools, school unknown",
        int((outs["pi_st"] < 2).sum()) if "pi_st" in outs else int((outs["st"] < 2).sum()),
        None,
    ),
    ("reviewers at the meetings of these applications", len(Q), None),
    ("   institution not linked", int((Q["cid"] == "").sum()), None),
    ("new exclusions (main match)", len(new), None),
    ("   school of either side unknown", int((~new["lo"]).sum()), None),
    ("   reviewer without an OpenAlex record (collaborations not seen)", int((~new["matched"]).sum()), None),
    (
        "   reviewer without a fit score (cannot sit on a simulated panel)",
        int(new["sim_specter2"].isna().sum()),
        None,
    ),
    (
        "applications with a mail reviewer at the co-PI's university, outside every count here",
        ML["project_num"].nunique(),
        None,
    ),
    ("   of them, without any other new exclusion", len(set(ML["project_num"]) - inst), None),
    (
        "reviewers excluded only by a co-PI in another school of the applicant's university, outside every count here",
        len(os_),
        None,
    ),
    ("   applications", os_["project_num"].nunique(), None),
]
R = pd.DataFrame([(a_, b_) for a_, b_, _ in un], columns=["what", "n"])
R.to_csv(RESULTS / "counts_unknown.csv", index=False)
print(R.to_string(index=False))

# ---- base rate
rows = []
for kind, x in BR.groupby("kind"):
    x = x.merge(A["code"].reset_index(), on="project_num")
    for lab, obs, base in (
        ("standing or temporary", x["seats"] > 0, "base_any"),
        ("standing", x["standing_seats"] > 0, "base_standing"),
    ):
        p, lo, hi = ratio(obs, np.ones(len(x)), x["code"])
        b, blo, bhi = ratio(x[base], np.ones(len(x)), x["code"])
        df = paired(
            {"o": obs, "b": x[base], "n": np.ones(len(x))},
            x["code"],
            lambda s: s["o"] / s["n"] - s["b"] / s["n"],
        )
        i = x["same_irg_meetings"] > 0
        col = "irg_any" if base == "base_any" else "irg_standing"
        rows.append(
            {
                "institution": kind,
                "reviewers": lab,
                "applications": len(x),
                "own meeting, %": 100 * p,
                "lo": 100 * lo,
                "hi": 100 * hi,
                "other sections of the cycle, %": 100 * b,
                "difference": 100 * df[0],
                "d_lo": 100 * df[1],
                "d_hi": 100 * df[2],
                "applications with other sections of the same group": int(i.sum()),
                "own meeting there, %": 100 * obs[i].mean(),
                "other sections of the same group, %": 100 * x.loc[i, col].mean(),
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "counts_base_rate.csv", index=False)
print(R.round(2).T.to_string(header=False))
