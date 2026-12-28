"""Opportunity and cost to the panel when the applicant aims from the roster visible at the due date.

    [UNIT=school] COPI=B uv run python -I src/build/exante_full_roster.py

Candidates are the reviewers who held a standing seat on the study section that reviewed the application in
the year before the due date, whether or not they sit at the meeting; a second set keeps only those on the
latest roster dated before the due date. Every candidate is described with records dated before the due
date. The institution is that of the candidate's latest standing listing on the study section. Fit is the
mean of the three highest similarities between the application and the candidate's papers of the five years
before the due date, leaving out papers shared with the applicants. A candidate is tied through the
applicant institution (registry or canonical match), a research paper of at most 20 authors shared with a PI
in the three years before the due date, a multi-PI award shared with a PI whose period overlaps those three
years, or being a PI of the application. The target is the best-fitting candidate with no tie.

Only the loss uses the meeting: it is measured on the standing reviewers of the meeting with the main fit
scores and ties, every standing reviewer at the target institution leaves, and the loss is zero when none
sits there. With UNIT=school (school_rule.py, out/school_rule/units.parquet) the tie through the applicant
institution, the reviewers who leave with the target, whether the target's unit has a candidate and the
reviewers the school rule frees at the meeting are counted by school, with schools taken from the meeting's
roster line and from award records within three years of the meeting, not only from what was known at the
due date. Writes out/exante_full{SFX}_school/. Otherwise writes out/exante_full{SFX}/."""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN as INP  # noqa: E402
from paths import OUT as OUTP  # noqa: E402

os.environ["USE_SYM"] = "0"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only

OUTE = OUTP / ("exante_full" + ci.SFX + ("_" + UNIT if UNIT else ""))
if UNIT == "school":
    _u = pd.read_parquet(OUTP / "school_rule" / "units.parquet")
    _d = (
        _u[_u["kind"] == "due"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    _m = (
        _u[_u["kind"] == "meet"]
        .drop_duplicates(["project_num", "person"])
        .set_index(["project_num", "person"])
    )
    UID_D, TIE_D, CAND_D = _d["uid"].to_dict(), _d["tie"].to_dict(), _d["cand"].to_dict()
    UID_M, TIE_M = _m["uid"].to_dict(), _m["tie"].to_dict()
    del _u, _d, _m
OUTE.mkdir(parents=True, exist_ok=True)
NO = np.array([], dtype="datetime64[D]")
rs = r[~r["temp"]].sort_values("date")
seat = {
    k: (v["date"].values.astype("datetime64[D]"), v["cid"].values, v["ror"].values)
    for k, v in rs.groupby(["code", "person"])
}
name_of = rs.drop_duplicates("person").set_index("person")["last_first"].to_dict()
by_code = {}
roster_dates = {k: np.unique(v.values.astype("datetime64[D]")) for k, v in rs.groupby("code")["date"]}
for (code, person), (d, _, _) in seat.items():
    by_code.setdefault(code, []).append((person, d))
rev_ids = cc.load_people(a)
w, by_person, by_aid = cc.load_works(rev_ids, set().union(*a["pi_oa"].values))
W, have, Aemb = cc.load_embeddings("specter2", w, a)
row_of = pd.Series(np.arange(len(a)), index=a["project_num"].values)
ai = a.set_index("project_num")  # load_people adds the PIs' author ids
wdate, wprof, wres = w["date"].values, w["prof_ok"].values, w["research"].values
wn = w["authors_count"].fillna(0).values
# multi-PI awards shared between a reviewer and another PI, as in grant_ties_full.py
rm = pd.read_csv(OUTP / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk = pd.read_csv(INP / "pi_links_all.csv", dtype=str)
rev = rm.merge(lk, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rev_pi = (
    rev.assign(pi_id=rev["pi_id"].astype(float).astype("int64")).groupby("person")["pi_id"].agg(set).to_dict()
)
mp = pd.read_parquet(INP / "multi_pi.parquet")
mp["s0"] = pd.to_datetime(mp["budget_start"], errors="coerce").fillna(
    pd.to_datetime(mp["start"], errors="coerce")
)
mp["e0"] = pd.to_datetime(mp["end"], errors="coerce")
rev_all = set().union(*rev_pi.values())
joint = {}
for gpn, ids, s0, e0 in zip(mp["project_num"], mp["all_pi_ids"], mp["s0"], mp["e0"], strict=False):
    ids = {int(i) for i in ids if i is not None and not pd.isna(i)}
    for x in ids & rev_all:
        for y in ids - {x}:
            joint.setdefault((x, y), []).append((s0, e0, gpn))
say(f"reviewers with a RePORTER profile id {len(rev_pi)} | reviewer-PI pairs on a shared award {len(joint)}")
empty = np.array([], dtype=int)
say(f"works {len(w)} loaded")


def top3(x):
    return float(x[:3].mean()) if len(x) >= 3 else np.nan


main_t = tgt["person"].to_dict()
at_meeting = {pn: g.set_index("person") for pn, g in P.groupby("project_num")}
rows, seats = [], []
for k, (pn, X) in enumerate(P[~P["temp"]].groupby("project_num", sort=False)):
    ap = ai.loc[pn]
    code, due = ap["code"], np.datetime64(ap["due"], "D")
    lo5, lo3, lo1 = (due - np.timedelta64(n * 365 + (n > 1), "D") for n in (5, 3, 1))
    shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    av = Aemb[row_of[pn]].astype(np.float32)
    here = at_meeting[pn]
    due_ts, own_all = (
        pd.Timestamp(due),
        {int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)},
    )
    rd = roster_dates.get(code, NO)
    last = rd[rd < due][-1] if (rd < due).any() else None
    cand = []
    for person, d in by_code.get(code, []):
        if not ((d >= lo1) & (d < due)).any():
            continue
        v = by_person.get(person, empty)
        v = v[(wdate[v] >= lo5) & (wdate[v] < due)] if len(v) else empty
        sh = v[np.isin(v, shared_app)] if len(v) else empty
        prof = v[wprof[v] & ~np.isin(v, sh)] if len(v) else empty
        prof = prof[have[prof]]
        sim = float(np.sort(W[prof].astype(np.float32) @ av)[-3:].mean()) if len(prof) >= 3 else np.nan
        dd, cc_, rr_ = seat[(code, person)]
        cid, ror_id = cc_[dd < due][-1], rr_[dd < due][-1]
        co = sh[wres[sh] & (wdate[sh] >= lo3)]
        co20 = bool((wn[co] > 0).any() and wn[co][wn[co] > 0].min() <= 20)
        grant = any(
            g != pn and s0 < due_ts and (pd.isna(e0) or e0 > due_ts - YEAR * 3)
            for x in rev_pi.get(person, ())
            for y in own_all
            for s0, e0, g in joint.get((x, y), ())
        )
        inst = (cid != "" and cid == ap["cid"]) or (ror_id != "" and ror_id == ap["org_ror"])
        uid = cid
        if UNIT == "school":
            uid = UID_D.get((pn, person), cid)
            if cid != "" and cid == ap["cid"]:
                inst = bool(TIE_D.get((pn, person), True))
        free = not (inst or co20 or grant or name_of.get(person) in ap["pi_names"])
        where = (
            "absent"
            if person not in here.index
            else ("temporary" if here.loc[person, "temp"] else "standing")
        )
        cand.append((person, cid, free, sim, where, last is not None and bool((d == last).any()), uid))
    C = pd.DataFrame(cand, columns=["person", "cid", "free", "sim", "where", "latest", "uid"])
    seats.append(C.assign(project_num=pn))
    own = {int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)}
    focal = focal_lf.get(ap["agenda"], set())
    for roster, Cs in (("year", C), ("latest", C[C["latest"].astype(bool)])):
        L = Cs[Cs["sim"].notna()].sort_values("sim", ascending=False)
        if len(L) < 5 or not L["free"].any():
            continue
        t = int(np.flatnonzero(L["free"].to_numpy())[0])
        tp, tc, tw, tu = L["person"].iloc[t], L["cid"].iloc[t], L["where"].iloc[t], L["uid"].iloc[t]
        # the loss on the standing reviewers of the meeting, main fit scores
        M = X[X["sim_specter2"].notna()].sort_values("sim_specter2", ascending=False)
        ms, me = M["sim_specter2"].to_numpy(), M["untied_A"].to_numpy()
        mk, xk = M["cid"].to_numpy(), X["cid"].to_numpy()
        if UNIT == "school":
            mk = np.array([UID_M.get((pn, p_), c_) for p_, c_ in zip(M["person"], M["cid"], strict=True)])
            xk = np.array([UID_M.get((pn, p_), c_) for p_, c_ in zip(X["person"], X["cid"], strict=True)])
            # a reviewer at the applicant institution whom the school rule does not tie is eligible
            fr = np.array(
                [
                    c_ != "" and c_ == ap["cid"] and not TIE_M.get((pn, p_), True)
                    for p_, c_ in zip(M["person"], M["cid"], strict=True)
                ]
            )
            me = me | (fr & ~(M["co20"] | M["c_grant"] | M["pi_is_reviewer"]).to_numpy(dtype=bool))
        mg = (mk == tu) if tu else (M["person"].to_numpy() == tp)
        mb, ma = top3(ms[me]), top3(ms[me & ~mg])
        msd, mmed = (ms.std(ddof=1), np.median(ms)) if len(ms) >= 5 else (np.nan, np.nan)
        rows.append(
            {
                "project_num": pn,
                "roster": roster,
                "n_listed": len(L),
                "n_listed_absent": int((L["where"] == "absent").sum()),
                "target": tp,
                "target_rank": t + 1,
                "target_where": tw,
                "target_linked": bool(tc),
                "removes_someone": bool(mg.any()),
                "institution_hit": bool(((xk == tu) if tu else (X["person"].to_numpy() == tp)).any()),
                "same_as_main_target": main_t.get(pn) == tp,
                "reachable": bool(CAND_D.get((pn, tp), False))
                if UNIT == "school"
                else reachable(tc, code, ap["due"], own, focal),
                "reachable_random": float(
                    np.mean([bool(CAND_D.get((pn, p_), False)) for p_ in L.loc[L["free"], "person"]])
                    if UNIT == "school"
                    else np.mean([reachable(c, code, ap["due"], own, focal) for c in L.loc[L["free"], "cid"]])
                ),
                "loss_meeting": (mb - ma) / msd,
                "margin_meeting": (mb - mmed) / msd,
                "share_meeting": (mb - ma) / (mb - mmed),
            }
        )
    if k % 5000 == 0:
        print(f"applications {k}", flush=True)
S_ = pd.concat(seats, ignore_index=True)
S_.to_parquet(OUTE / "seats_at_due_date.parquet", index=False)
AA = pd.DataFrame(rows)
AA.to_parquet(OUTE / "by_application.parquet", index=False)


def dist(s, pct=False):
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    q = s.quantile([0.25, 0.5, 0.75])
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f"n {len(s)} | median {f(q[0.5])} | p25 {f(q[0.25])} | p75 {f(q[0.75])}"


wh = S_["where"].value_counts(normalize=True)
say(
    f"standing seats in the year before the due date {len(S_)} | at the meeting as standing "
    f"{wh.get('standing', 0):.3f}, as temporary {wh.get('temporary', 0):.3f}, absent "
    f"{wh.get('absent', 0):.3f} | scored {S_['sim'].notna().mean():.3f}"
)
lw = S_.loc[S_["latest"].astype(bool), "where"].value_counts(normalize=True)
say(
    f"seats on the latest roster before the due date {int(S_['latest'].sum())} | at the meeting as "
    f"standing {lw.get('standing', 0):.3f}, as temporary {lw.get('temporary', 0):.3f}, absent "
    f"{lw.get('absent', 0):.3f}"
)
for roster in ("year", "latest"):
    A = AA[AA["roster"] == roster]
    say(f"candidates: {roster}")
    say(
        f"ranked applications: {len(A)} | scored reviewers per application, median "
        f"{A['n_listed'].median():.0f} | of them absent from the meeting, mean "
        f"{A['n_listed_absent'].mean():.2f}"
    )
    tw = A["target_where"].value_counts(normalize=True)
    say(
        f"target sits at the meeting as a standing reviewer {100 * tw.get('standing', 0):.1f}% | as a "
        f"temporary reviewer {100 * tw.get('temporary', 0):.1f}% | absent "
        f"{100 * tw.get('absent', 0):.1f}% | a standing reviewer from the target institution sits at the "
        f"meeting {100 * A['institution_hit'].mean():.1f}% | the aim removes at least one scored standing "
        f"reviewer {100 * A['removes_someone'].mean():.1f}% | same person as the main target "
        f"{100 * A['same_as_main_target'].mean():.1f}%"
    )
    say(
        f"opportunity: candidate co-PI at the target's institution {100 * A['reachable'].mean():.1f}% | "
        f"random reviewer with no existing conflict {100 * A['reachable_random'].mean():.1f}% | target "
        f"institution linked {100 * A['target_linked'].mean():.1f}%"
    )
    say("price on the meeting roster, main fit scores (SD): " + dist(A["loss_meeting"]))
    say(
        "  as a share of the fit advantage: "
        + dist(A["share_meeting"], True)
        + f" | zero {100 * (A['loss_meeting'].dropna() == 0).mean():.1f}%"
        + f" | more than half {100 * (A['share_meeting'].dropna() > 0.5).mean():.1f}%"
    )
    hit = A[A["target_where"] == "standing"]
    say("  when the target sits at the meeting as a standing reviewer (SD): " + dist(hit["loss_meeting"]))
    say("    as a share of the fit advantage: " + dist(hit["share_meeting"], True))
(OUTE / "summary.txt").write_text("\n".join(log) + "\n")
