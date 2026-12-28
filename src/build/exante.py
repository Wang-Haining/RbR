"""Opportunity and cost to the panel with the information an applicant has at the due date.

    UNIT=school COPI=B uv run python -I src/build/exante.py

The main analysis ranks the standing reviewers of the meeting by papers published up to the meeting. Here the
roster is limited to listed reviewers (standing reviewers of the meeting who held a standing seat on the study
section in the year before the due date), and fit is scored from papers published in the five years before the
due date. Ties, the candidate co-PI definition and panel fit are those of strategic_full.py and panel_fit.py.
The loss from removing the target chosen this way is also evaluated on the full meeting roster with the main
fit scores. With UNIT=school (school_rule.py, out/school_rule/units.parquet) a reviewer at the applicant
institution whom the school rule does not tie is eligible, the reviewers who leave with the target are those
of its unit and the candidate is one of that unit; the unit table takes schools from the meeting's roster
line and from award records within three years of the meeting, not only from what was known at the due
date. Writes out/exante{SFX}_school/. Otherwise writes out/exante{SFX}/."""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import OUT as WORK_OUT  # noqa: E402

os.environ["USE_SYM"] = "0"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only

OUTE = WORK_OUT / ("exante" + ci.SFX + ("_" + UNIT if UNIT else ""))
OUTE.mkdir(parents=True, exist_ok=True)
hist_std = {
    k: np.sort(v.values.astype("datetime64[D]")) for k, v in r[~r["temp"]].groupby(["code", "person"])["date"]
}
rev_ids = cc.load_people(a)
w, by_person, by_aid = cc.load_works(rev_ids, set().union(*a["pi_oa"].values))
W, have, Aemb = cc.load_embeddings("specter2", w, a)
row_of = pd.Series(np.arange(len(a)), index=a["project_num"].values)
ai = a.set_index("project_num")  # load_people adds the PIs' author ids
wdate, wprof = w["date"].values, w["prof_ok"].values
empty = np.array([], dtype=int)
say(f"works {len(w)} loaded")

St = P[~P["temp"]]
listed, sim_ea = np.zeros(len(St), bool), np.full(len(St), np.nan)
pos_of = {pn: idx for pn, idx in St.groupby("project_num").indices.items()}
persons = St["person"].values
NO = np.array([], dtype="datetime64[D]")
for k, (pn, idx) in enumerate(pos_of.items()):
    ap = ai.loc[pn]
    due = np.datetime64(ap["due"], "D")
    lo5 = due - np.timedelta64(5 * 365 + 1, "D")
    shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    av = Aemb[row_of[pn]].astype(np.float32)
    for j in idx:
        hs = hist_std.get((ap["code"], persons[j]), NO)
        if not ((hs >= due - np.timedelta64(365, "D")) & (hs < due)).any():
            continue
        listed[j] = True
        v = by_person.get(persons[j], empty)
        v = v[(wdate[v] >= lo5) & (wdate[v] < due)] if len(v) else empty
        prof = v[wprof[v] & ~np.isin(v, shared_app)] if len(v) else empty
        prof = prof[have[prof]]
        if len(prof) >= 3:
            sim_ea[j] = float(np.sort(W[prof].astype(np.float32) @ av)[-3:].mean())
    if k % 5000 == 0:
        say(f"applications {k}")
E = St[["project_num", "person", "cid", "untied_A", "sim_specter2"]].copy()
E["uid"] = E["cid"]
if UNIT == "school":
    _u = pd.read_parquet(WORK_OUT / "school_rule" / "units.parquet")
    _u = (
        _u[_u["kind"] == "meet"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    _k = pd.MultiIndex.from_frame(E[["project_num", "person"]])
    _uid = _u["uid"].reindex(_k).to_numpy(dtype=object)
    _na = pd.isna(_uid)
    _uid[_na] = E["cid"].to_numpy(dtype=object)[_na]
    E["uid"] = _uid
    E["cand_unit"] = _u["cand"].reindex(_k).fillna(False).astype(bool).values
    _tie = _u["tie"].reindex(_k).fillna(True).astype(bool).values
    # a reviewer at the applicant institution whom the school rule does not tie is eligible
    _home = (E["cid"] != "") & (E["cid"] == E["project_num"].map(ai["cid"]))
    _other = (St["co20"] | St["c_grant"] | St["pi_is_reviewer"]).astype(bool).values
    E["untied_A"] = E["untied_A"].values | (_home.values & ~_tie & ~_other)
    del _u
E["listed"], E["sim_ea"] = listed, sim_ea
E.to_parquet(OUTE / "pairs_exante.parquet", index=False)
say(
    f"standing seats {len(E)} | listed before the due date {listed.mean():.3f} | of those scored "
    f"{np.isfinite(sim_ea[listed]).mean():.3f}"
)


def top3(x):
    return float(x[:3].mean()) if len(x) >= 3 else np.nan


main_t = tgt["person"].to_dict()
rows = []
for pn, X in E.groupby("project_num", sort=False):
    L = X[X["listed"] & X["sim_ea"].notna()].sort_values("sim_ea", ascending=False)
    if len(L) < 5:
        continue
    ap = ai.loc[pn]
    own = {int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)}
    focal = focal_lf.get(ap["agenda"], set())
    sim, el, cid = L["sim_ea"].to_numpy(), L["untied_A"].to_numpy(dtype=bool), L["uid"].to_numpy()
    if not el.any():
        continue
    t = int(np.flatnonzero(el)[0])
    tp, tc = L["person"].iloc[t], cid[t]
    gone = (cid == tc) if tc else (np.arange(len(sim)) == t)
    before, after = top3(sim[el]), top3(sim[el & ~gone])
    sd, med = sim.std(ddof=1), np.median(sim)
    # the same aim, evaluated on the full meeting roster with the main fit scores
    M = X[X["sim_specter2"].notna()].sort_values("sim_specter2", ascending=False)
    ms, me = M["sim_specter2"].to_numpy(), M["untied_A"].to_numpy(dtype=bool)
    mg = (M["uid"].to_numpy() == tc) if tc else (M["person"].to_numpy() == tp)
    mb, ma = top3(ms[me]), top3(ms[me & ~mg])
    msd, mmed = (ms.std(ddof=1), np.median(ms)) if len(ms) >= 5 else (np.nan, np.nan)
    rows.append(
        {
            "project_num": pn,
            "n_listed": len(L),
            "target": tp,
            "target_rank": t + 1,
            "target_linked": bool(tc),
            "same_as_main_target": main_t.get(pn) == tp,
            "reachable": bool(L["cand_unit"].iloc[t])
            if UNIT == "school"
            else reachable(tc, ap["code"], ap["due"], own, focal),
            "reachable_random": float(
                L["cand_unit"].to_numpy()[el].mean()
                if UNIT == "school"
                else np.mean([reachable(c, ap["code"], ap["due"], own, focal) for c in cid[el]])
            ),
            "loss": (before - after) / sd,
            "margin": (before - med) / sd,
            "share": (before - after) / (before - med),
            "loss_meeting": (mb - ma) / msd,
            "margin_meeting": (mb - mmed) / msd,
            "share_meeting": (mb - ma) / (mb - mmed),
        }
    )
A = pd.DataFrame(rows)
A.to_parquet(OUTE / "exante_by_application.parquet", index=False)


def dist(s, pct=False):
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    q = s.quantile([0.25, 0.5, 0.75])
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f"n {len(s)} | median {f(q[0.5])} | p25 {f(q[0.25])} | p75 {f(q[0.75])}"


say(
    f"ranked applications, listed reviewers and papers before the due date: {len(A)} | listed scored "
    f"reviewers per application, median {A['n_listed'].median():.0f}"
)
say(
    f"target is the best-fitting listed reviewer {100 * (A['target_rank'] == 1).mean():.1f}% | same person "
    f"as the main target {100 * A['same_as_main_target'].mean():.1f}%"
)
say(
    f"opportunity: candidate co-PI at the target's institution {100 * A['reachable'].mean():.1f}% | random "
    f"listed reviewer with no fixed tie {100 * A['reachable_random'].mean():.1f}% | target institution "
    f"linked {100 * A['target_linked'].mean():.1f}%"
)
say("price among listed reviewers, fit at the due date (SD): " + dist(A["loss"]))
say(
    "  as a share of the fit advantage: "
    + dist(A["share"], True)
    + f" | more than half {100 * (A['share'].dropna() > 0.5).mean():.1f}%"
)
say("  fit advantage (SD): " + dist(A["margin"]))
say("price of the same aim on the meeting roster, main fit scores (SD): " + dist(A["loss_meeting"]))
say(
    "  as a share of the fit advantage: "
    + dist(A["share_meeting"], True)
    + f" | more than half {100 * (A['share_meeting'].dropna() > 0.5).mean():.1f}%"
)
(OUTE / "summary.txt").write_text("\n".join(log) + "\n")
