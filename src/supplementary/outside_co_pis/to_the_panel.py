"""From the reviewer named in advance to the panel, for the institutions of ranks 1 to 3 that hosted a co-PI in the test by earlier rosters.

    uv run python -I src/supplementary/outside_co_pis/to_the_panel.py        # after counts.py

T0  the best listed reviewer of the institution before the due date (for the comparison group, the best former reviewer)
T1  the co-PI placed at that institution
T2  who came to the meeting, and who is a new exclusion under the study's rules
T3  the three best-matched eligible reviewers and the loss in panel fit
Schools at the meeting are read as in the main analysis; the look-up of the test is shown beside it. Writes path_events.csv,
path_reviewers.csv, path_states.csv and path_loss.csv to results/supplementary/outside_co_pis/."""

# ruff: noqa: E712, E731

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import KEEP, RESULTS, UN, WORK, M, paired  # noqa: E402

KEY = ["project_num", "person"]
T = UN["load"]()
A = pd.read_parquet(KEEP / "apps_all.parquet").set_index("project_num")
UN["KNOWN"] = ("on_latest", "tenure", "seats_1y", "meetings_1y", "person")
D = M.compared(UN["due_units"](T))
_s = M.compared(pd.read_parquet(UN["UNITS"] / "due.parquet"))
assert len(D) == len(_s) and set(
    map(tuple, D.loc[D["hit"], ["project_num", "uid", "band"]].to_numpy())
) == set(map(tuple, _s.loc[_s["hit"], ["project_num", "uid", "band"]].to_numpy()))
H = D[(D["band"] == "1-3") & D["hit"]].reset_index(drop=True)
assert (
    H.groupby("unit").size().to_dict()
    == _s[(_s["band"] == "1-3") & _s["hit"]].groupby("unit").size().to_dict()
)
Q = pd.read_parquet(KEEP / "seats.parquet")
S = pd.read_parquet(KEEP / "seats_outside.parquet")
CP = pd.read_parquet(KEEP / "collab_by_pi.parquet")
P = pd.read_parquet(KEEP / "panels.parquet")
P = P[P["version"] == "main"]
TM = pd.read_parquet(KEEP / "team.parquet")
SP = pd.read_parquet(KEEP / "seat_pi.parquet")
SP = SP[SP["role"] == "outside"].groupby(KEY)[["hi_b"]].any().reset_index()
E = pd.read_parquet(KEEP / "events.parquet").set_index("project_num")

# ---- eligibility at the meeting and rank by the full fit score; gate against the cluster's counts
tie = pd.read_parquet(WORK / "out" / "school_rule" / "ties.parquet")
free = tie[tie["applicant_inst"] & ~tie["hi"] & tie["only_inst"]][KEY]
Q = (
    Q.merge(free.assign(freed=True), on=KEY, how="left")
    .merge(S[[*KEY, "hi", "new_main", "why"]], on=KEY, how="left")
    .merge(SP, on=KEY, how="left")
)
Q["freed"], Q["new"] = Q["freed"].fillna(False).astype(bool), Q["new_main"].fillna(False).astype(bool)
Q["el"] = Q["untied_A"] | Q["freed"]
Q["new_b"] = Q["untied_A"] & Q["hi_b"].fillna(False).astype(bool)
for q, k in (("standing", ~Q["temp"]), ("all", pd.Series(True, index=Q.index))):
    x = Q[k & Q["el"] & Q["sim_specter2"].notna()]
    Q["rank_" + q] = (
        x.groupby("project_num")["sim_specter2"].rank(ascending=False, method="first").reindex(Q.index)
    )
    n = (x["new"] & (Q.loc[x.index, "rank_" + q] <= 3)).groupby(x["project_num"]).sum()
    e = E[f"{q}_top3_main"].reindex(n.index)
    print(
        f"gate, {q}: applications {len(n)} | new exclusions in the first three {int(n.sum())} against {int(e.sum())} | applications that differ {int((n != e).sum())}"
    )

# ---- units
H["u"] = np.arange(len(H))
V = T["members_due"]
H = H.merge(V[[*KEY, "co_any", "name_any", "g_any"]], on=KEY, how="left", validate="one_to_one")
who = Q.rename(columns={"cid": "cid_m"})[
    [
        *KEY,
        "temp",
        "cid_m",
        "untied_A",
        "co20",
        "c_grant",
        "pi_is_reviewer",
        "c_inst_org",
        "c_inst_canon",
        "why",
        "hi",
        "new",
        "new_b",
        "rank_standing",
        "rank_all",
    ]
]
H = H.merge(who, on=KEY, how="left", validate="one_to_one")
H["came"] = H["temp"].notna()
rest = CP.assign(tie=CP["paper"] | CP["award"], out=CP["role"] == "outside")
r_ = rest[rest["tie"]].groupby(KEY)["out"].agg(by_outside="any", by_rest=lambda s: (~s).any()).reset_index()
H = H.merge(r_, on=KEY, how="left")
for c in ("by_outside", "by_rest"):
    H[c] = H[c].fillna(False).astype(bool)
c_ = H["came"]
same_inst = H["cid_m"].fillna("") == H["cid"]
H["state"] = np.select(
    [
        ~c_,
        H["new"].fillna(False).astype(bool),
        H["by_rest"]
        | H["c_inst_org"].fillna(False).astype(bool)
        | H["c_inst_canon"].fillna(False).astype(bool),
        H["by_outside"],
        ~same_inst & (H["cid_m"].fillna("") == ""),
        ~same_inst,
    ],
    [
        "did not come",
        "came: new exclusion by the co-PI's institution alone",
        "came: already excluded by a tie to the rest of the team",
        "came: excluded by the co-PI's institution and by collaboration with the co-PI",
        "came: institution at the meeting not linked",
        "came: listed at another institution at the meeting",
    ],
    "came: school at the meeting differs from the co-PI's",
)
# others of the institution at the meeting
o = (
    H[["u", "project_num", "cid", "person"]]
    .rename(columns={"person": "best"})
    .merge(
        Q[["project_num", "person", "cid", "temp", "new", "new_b", "hi", "rank_standing", "rank_all"]],
        on=["project_num", "cid"],
        how="inner",
    )
)
oth = o[o["person"] != o["best"]]
H["someone"] = H["u"].isin(set(o["u"]))
H["other_new"] = H["u"].isin(set(oth.loc[oth["new"], "u"]))
H["other_new_std"] = H["u"].isin(set(oth.loc[oth["new"] & ~oth["temp"], "u"]))
H["any_new"] = H["u"].isin(set(o.loc[o["new"], "u"])) | H["new"].fillna(False).astype(bool)
H["any_new_std"] = H["u"].isin(set(o.loc[o["new"] & ~o["temp"], "u"])) | (
    H["new"].fillna(False).astype(bool) & ~H["temp"].fillna(True).astype(bool)
)
H["any_new_b"] = H["u"].isin(set(o.loc[o["new_b"], "u"]))
H["top3_std"] = H["u"].isin(set(o.loc[o["new"] & (o["rank_standing"] <= 3), "u"]))
H["top3_all"] = H["u"].isin(set(o.loc[o["new"] & (o["rank_all"] <= 3), "u"]))
H["d_new"] = H["new"].fillna(False).astype(bool)
H["d_top3_std"], H["d_top3_all"] = H["d_new"] & (H["rank_standing"] <= 3), H["d_new"] & (H["rank_all"] <= 3)
inst = TM[TM["role"] == "outside"].groupby("project_num")["cid"].nunique()
H["n_inst"] = H["project_num"].map(inst)
H.to_parquet(KEEP / "top_institutions.parquet", index=False)

G = {"listed, 92": H["unit"] == "on", "off-roster, 9": H["unit"] == "off"}
rows = []
for lab, c in (
    ("a. a co-PI at the institution", pd.Series(True, index=H.index)),
    (
        "b. the institution had a standing reviewer on the rosters of the year before the due date",
        H["unit"] == "on",
    ),
    ("c. somebody of the university at the meeting", H["someone"]),
    ("d. at least one new exclusion at the institution", H["any_new"]),
    ("   a standing reviewer", H["any_new_std"]),
    ("   d with the school look-up of the test", H["any_new_b"]),
    ("e. a new exclusion among the three best-matched eligible standing reviewers", H["top3_std"]),
    ("e. among the three best-matched eligible standing or temporary reviewers", H["top3_all"]),
    (
        "f. the reviewer named in advance (comparison group: the best former reviewer) is a new exclusion",
        H["d_new"],
    ),
    ("   and among the three best-matched eligible standing reviewers", H["d_top3_std"]),
    ("   and among the three best-matched eligible standing or temporary reviewers", H["d_top3_all"]),
):
    rows.append({"event": lab, **{g: int((c & k).sum()) for g, k in G.items()}})
R = pd.DataFrame(rows)
R["application × institution pairs"] = ""
R.drop(columns="application × institution pairs").to_csv(RESULTS / "path_events.csv", index=False)
print(R.iloc[:, :3].to_string(index=False))
print(
    "applications behind the 92:",
    H.loc[G["listed, 92"], "project_num"].nunique(),
    "| behind the 9:",
    H.loc[G["off-roster, 9"], "project_num"].nunique(),
    "| applications with more than one outside institution",
    int((H["n_inst"] > 1).sum()),
)

rows = []
for g, k in G.items():
    x = H[k]
    for came, y in (
        ("came as a standing reviewer", x[x["came"] & (x["temp"] == False)]),
        ("came as a temporary reviewer", x[x["temp"] == True]),
        ("did not come", x[~x["came"]]),
    ):
        if not len(y):
            continue
        rows.append(
            {
                "group": g,
                "reviewer named in advance": came,
                "institutions": len(y),
                "wrote or shared an award with the co-PI before the due date": int(
                    (y["co_any"] | y["g_any"]).sum()
                ),
                "new exclusion": int(y["d_new"].sum()),
                "other reviewers of the institution newly excluded": int(y["other_new"].sum()),
                "   of them standing": int(y["other_new_std"].sum()),
                "at least one new exclusion": int(y["any_new"].sum()),
                "in the first three, standing": int(y["top3_std"].sum()),
                "in the first three, all": int(y["top3_all"].sum()),
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "path_reviewers.csv", index=False)
print(R.T.to_string(header=False))
R = (
    H.groupby(["unit", "state"])
    .size()
    .rename("institutions")
    .reset_index()
    .replace({"on": "listed, 92", "off": "off-roster, 9"})
)
R.to_csv(RESULTS / "path_states.csv", index=False)
print(R.to_string(index=False))

# ---- loss, by application
pv = P.pivot(index="project_num", columns="pool", values=["adv", "loss", "rand", "removed", "on_panel"])
pv.columns = [f"{a}_{b}" for a, b in pv.columns]
rows = []
for g, k in G.items():
    ps = H.loc[k, "project_num"].unique()
    x = pv.reindex(ps).dropna()
    x["code"] = A["code"].reindex(x.index)
    st = H.loc[k].drop_duplicates("project_num").set_index("project_num")["state"].reindex(x.index)
    for lab, y in (
        ("all of the group", x),
        (
            "with a new exclusion of a scored reviewer",
            x[(x["removed_standing"] > 0) | (x["removed_all"] > 0)],
        ),
        ("a standing reviewer newly excluded", x[x["removed_standing"] > 0]),
        ("the reviewer named in advance came as a standing reviewer", x[st.str.startswith("came")]),
        ("the reviewer named in advance did not come", x[st.eq("did not come")]),
    ):
        if not len(y):
            continue
        c = {c: y[c] for c in pv.columns}
        r = {"group": g, "applications": lab, "n": len(y)}
        for q in ("standing", "all"):
            for what in ("loss", "rand"):
                f = lambda s, q=q, what=what: 100 * s[f"{what}_{q}"] / s[f"adv_{q}"]
                e_, lo, hi = paired(c, y["code"], f)
                r[f"{what} %, {q}"] = e_
                if len(y) >= 10:
                    r[f"{what} lo, {q}"], r[f"{what} hi, {q}"] = lo, hi
            r[f"an excluded reviewer sat on a panel, {q}"] = int((y[f"on_panel_{q}"] > 0).sum())
        if len(y) >= 10 and r["loss lo, standing"] > 0:
            r["change in the summed loss with temporary reviewers, %"], r["change lo"], r["change hi"] = (
                paired(c, y["code"], lambda s: 100 * (s["loss_all"] / s["loss_standing"] - 1))
            )
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "path_loss.csv", index=False)
print(R.round(2).T.to_string(header=False))
