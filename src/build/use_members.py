"""Members behind the NIH test for use, as the meeting has them and as the rosters show them before the due
date. The scripts of src/use_exante read these tables.

    UNIT=school USE_PAST=1 USE_ALL=1 COPI=B [LAG=days] uv run python -I src/build/use_members.py

The set-up and the tables of section B come from strategic_full.py; section A is not run. For every funded
application at a canonical institution whose meeting has three years of rosters before it, the script writes
under out/use_members (out/use_members_lag{LAG} when LAG is set):

apps.parquet      one row per application, in the order strategic_full.py visits them: dates, the outside
                  institutions of its co-PIs, whether it is in the main test (in_test_e0: no shared award
                  that drops it, a roster with five scored standing reviewers), the institutions with
                  anyone on the study section's rosters in the year before T, those with anyone at the
                  meeting, and the size of the meeting.
copis.parquet     one row per co-PI placed outside the applicant institution: the institution and the school.
members_meeting.parquet (LAG unset only)  the members of the main test, one row per application and
                  person: standing reviewers of the meeting (listed, first listed at the meeting, other) and
                  former standing reviewers absent from it, with the fit and the tie that test uses, and the
                  fit from papers of the five years before the due date.
members_due.parquet  one row per application and person whose last standing seat on the study section falls
                  in the three years before T (T is the due date, or LAG days before it): whether the seat
                  is in the year before T, the last listing in any role, institution, school, fit from papers
                  of the five years before T, and each tie as of T. The school is given twice: st, mk from
                  the lookup of strategic_full.py, which reads award records on both sides of the day, and
                  st_b, mk_b from records up to the day before T (copis.parquet likewise, st_Tb and mk_Tb).
                  Nothing dated T or later decides any other column except `where`, the person's role at the
                  meeting, which is joined at the end.

Fit is the mean of the three highest similarities between the application and the person's papers in the
window, leaving out papers shared with the applicants, as in strategic_full.py."""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
os.environ["USE_SYM"] = "0"
assert os.environ.get("USE_ALL") == "1" and os.environ.get("USE_PAST") == "1", "run with USE_ALL=1 USE_PAST=1"
assert os.environ.get("UNIT") == "school" and os.environ.get("USE_LEFT", "") != "1", "run with UNIT=school"
LAG = int(os.environ.get("LAG", "0"))
src = (HERE / "strategic_full.py").read_text()
A_MARK = "# ---------------------------------------------------------------- A: loophole size"
B_MARK = "# ---------------------------------------------------------------- B: use"
assert src.count(A_MARK) == 1 and src.count(B_MARK) == 1 and src.count("\non_by = ") == 1
exec(src.split(A_MARK)[0])  # set-up
exec(src.split(B_MARK)[1].split("\non_by = ")[0])  # the tables of section B, up to its loop

OUTM = WORK_OUT / ("use_members" + (f"_lag{LAG}" if LAG else "") + ("_dry" if DRY else ""))
OUTM.mkdir(parents=True, exist_ok=True)
TD = np.timedelta64
ONE = TD(1, "D")
NOD = np.array([], dtype="datetime64[D]")

rs_ = r[~r["temp"]].sort_values("date")
seat = {
    k_: (v_["date"].values.astype("datetime64[D]"), v_["cid"].values, v_["ror"].values)
    for k_, v_ in rs_.groupby(["code", "person"])
}
focal_std = rs_.groupby("agenda")["person"].agg(set).to_dict()
code_rows = {
    k_: (v_["date"].values.astype("datetime64[D]"), v_["cid"].values) for k_, v_ in r.groupby("code")
}
# multi-PI awards shared between a reviewer and a PI, as in exante_full_roster.py
rev_pi = _rev.groupby("person")["pi_id"].agg(set).to_dict()
rev_all = set().union(*rev_pi.values())
joint = {}
for gpn_, ids_, s0_, e0_ in zip(
    _mp["project_num"],
    _mp["all_pi_ids"],
    _mp["s0"],
    pd.to_datetime(_mp["end"], errors="coerce"),
    strict=False,
):
    ids_ = {int(i) for i in ids_ if i is not None and not pd.isna(i)}
    for x_ in ids_ & rev_all:
        for y_ in ids_ - {x_}:
            joint.setdefault((x_, y_), []).append((s0_, e0_, gpn_))
say(f"reviewers with a RePORTER profile id {len(rev_pi)} | reviewer-PI pairs on a shared award {len(joint)}")

Aapps = a[(a["cid"] != "") & (a["mdate"] >= rmin + 3 * YEAR)]
if DRY:
    Aapps = Aapps[Aapps["agenda"].isin(set(Bapps["agenda"]))]
in_test = set(Bapps["project_num"])
say(f"applications {len(Aapps)} | of them in the main test before the roster condition {len(in_test)}")


def score(person: str, lo, hi, shared_app, av) -> tuple:
    """Fit, number of profile papers, the person's papers in [lo, hi) and those shared with the applicants."""
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= lo) & (wdate[v] < hi)] if len(v) else empty
    sh = v[np.isin(v, shared_app)] if len(v) else empty
    prof = v[wprof[v] & ~np.isin(v, sh)] if len(v) else empty
    prof = prof[have[prof]]
    sim = float(np.sort(W[prof].astype(np.float32) @ av)[-3:].mean()) if len(prof) >= 3 else np.nan
    return sim, len(prof), v, sh


def at_due(p_: str, cache: dict, lo, hi, shared_app, av) -> tuple:
    """score() over the five years before the due date, once per person and application."""
    if p_ not in cache:
        cache[p_] = score(p_, lo, hi, shared_app, av)
    return cache[p_]


def first_name_key(p: str) -> str:
    return p.split("|")[0] + "|" + ((p.split("|")[1].split() or [""])[0] if "|" in p else "")


def award_before(pi: int, cid: str, day: int) -> tuple:
    """(status, schools) from the PI's award records at the institution dated up to day. As
    Schools.award_school, which also reads records after day."""
    v = SC.idx.get((pi, cid))
    if v is None or not (v[0] <= day).any():
        return 0, 0
    ok = (v[0] <= day) & (v[1] > 0)
    if not ok.any():
        return 1, 0
    m, gap = v[1][ok], day - v[0][ok]
    near = gap <= su.WIN
    if not near.any():
        return 2, int(m[np.argmin(gap)])
    m, gap = m[near], gap[near]
    vals, cnt = np.unique(m, return_counts=True)
    top = np.isin(m, vals[cnt == cnt.max()])
    return 2, int(m[top][np.argmin(gap[top])])


_rb = {}


def rev_before(person: str, cid: str, day: int) -> tuple:
    """As Schools.rev_unit_before, with the award records cut at day as the roster lines are."""
    key = (person, cid, day)
    if key not in _rb:
        if not cid:
            res = (-2, 0)
        elif cid not in SC.multi:
            res = (3, su.ALL)
        else:
            v = SC.lines.get((person, cid))
            m = v[1][v[0] <= day] if v is not None else np.array([], dtype=np.int64)
            if len(m):
                vals, cnt = np.unique(m, return_counts=True)
                res = (5, int(vals[np.argmax(cnt)]))
            elif person not in SC.rev_pis:
                res = (-1, 0)
            else:
                res = max((award_before(x, cid, day) for x in SC.rev_pis[person]), key=lambda x: x[0])
        _rb[key] = res
    return _rb[key]


def pi_before(pi: int, cid: str, day: int) -> tuple:
    return (3, su.ALL) if cid not in SC.multi else award_before(pi, cid, day)


on_by = {pn_: g_ for pn_, g_ in P[~P["temp"]].groupby("project_num")}
rows0, rows2, arows, crows = [], [], [], []
vis_cache, sec_hist = {}, {}
kk, seq = 0, 0
for agenda, idx in Aapps.groupby("agenda").indices.items():
    apps = Aapps.iloc[idx]
    code, md = apps["code"].iloc[0], np.datetime64(apps["mdate"].iloc[0], "D")
    fp, fstd = focal_people.get(agenda, set()), focal_std.get(agenda, set())
    lo5, lo3 = md - TD(5 * 365 + 1, "D"), md - TD(3 * 365 + 1, "D")
    day_md = int(md.astype(np.int64))
    for _, ap in apps.iterrows():
        pn = ap["project_num"]
        due = np.datetime64(ap["due"], "D")
        on = on_by.get(pn)
        on_s = on["sim_specter2"].dropna().values if on is not None else np.array([])
        e0 = pn in in_test and len(on_s) >= 5
        pids = [int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)]
        pnm = [lf_of(x.split("|")[1] or "", x.split("|")[0] or "") for x in ap["all_pi_names"]]
        cpi = int(ap["pi_id"])
        at = [ap["cid"] if i == cpi else ci.inst_at(i, np.datetime64(ap["due"]))[0] for i in pids]
        nl = {}
        for c_ in ap["ext"]:
            oth = [j for j, x in enumerate(at) if x != c_]
            ids_ = set().union(*[PI_OA.get(str(pids[j]), set()) for j in oth]) if oth else set()
            nl[c_] = (
                np.unique(np.concatenate([by_aid.get(x, empty) for x in ids_] + [empty])),
                {pnm[j] for j in oth} if len(pnm) == len(pids) else set(ap["pi_names"]),
            )
        c_works = np.unique(
            np.concatenate([by_aid.get(x, empty) for x in PI_OA.get(str(cpi), set())] + [empty])
        )
        c_name = {pnm[pids.index(cpi)]} if len(pnm) == len(pids) and cpi in pids else set(ap["pi_names"])
        shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
        av = Aemb[row_of[pn]].astype(np.float32)
        d5 = due - TD(5 * 365 + 1, "D")
        due_score = {}
        n_on = 0
        if (
            on is not None
        ):  # how many of the meeting's standing reviewers held a seat in the year before the due date
            for q in on["person"]:
                hs = hist_std.get((code, q), NOD)
                n_on += bool(((hs >= due - TD(365, "D")) & (hs < due)).any())
        # ---- the members of the main test (strategic_full.py, section B, USE_PAST=1)
        if e0 and not LAG:
            for _, m in on.iterrows():
                q = m["person"]
                hs, ha = hist_std.get((code, q), NOD), hist_any.get((code, q), NOD)
                if ((hs >= due - TD(365, "D")) & (hs < due)).any():
                    kind = "on"
                elif not (ha < md).any() and md >= np.datetime64(rmin + 2 * YEAR, "D"):
                    kind = "unseen"
                else:
                    kind = "on_other"
                sim = m["sim_specter2"]
                tied_m = bool(m["tied_B"])
                if tied_m and m["cid"] in nl:
                    v = by_person.get(q, empty)
                    v = v[(wdate[v] >= lo5) & (wdate[v] < md)] if len(v) else empty
                    sh = v[np.isin(v, nl[m["cid"]][0])] if len(v) else empty
                    tied_m = bool(
                        m["c_inst_org"]
                        or m["c_inst_canon"]
                        or len(sh[wres[sh] & (wdate[sh] >= lo3)])
                        or (m["c_grant"] and (pn, q) not in GT_LOCAL)
                        or first_name_key(q) in nl[m["cid"]][1]
                    )
                st_, mk_ = SC.rev_unit_before(q, m["cid"], day_md)
                s_md = score(q, lo5, md, shared_app, av)
                s_du = at_due(q, due_score, d5, due, shared_app, av)
                rows0.append(
                    (
                        pn, q, m["cid"], kind, tied_m, sim,
                        1 + int((on_s > sim).sum()) if not np.isnan(sim) else np.nan,
                        m["n_prof"], "focal", int(st_), int(mk_), s_md[0], s_md[1], s_du[0], s_du[1],
                    )
                )  # fmt: skip
            for p in sec_people.get(code, []):
                if p in fp:
                    continue
                ha, hs = hist_any.get((code, p)), hist_std.get((code, p))
                if hs is None:
                    continue
                ha, hs = ha[ha < md], hs[hs < md]
                if not len(hs) or ha.max() >= due - TD(365, "D") or hs.max() < due - TD(3 * 365, "D"):
                    continue
                c = cid_near(p, md, due - TD(3 * 365, "D"), md - ONE)
                if not c:
                    continue
                sim, nprof, v, sh = score(p, lo5, md, shared_app, av)
                co = sh[wres[sh] & (wdate[sh] >= lo3)]
                lfp = first_name_key(p)
                tied = bool(len(co)) or c == ap["cid"] or lfp in ap["pi_names"]
                if tied and c in nl:
                    sh_ = v[np.isin(v, nl[c][0])] if len(v) else empty
                    tied = bool(len(sh_[wres[sh_] & (wdate[sh_] >= lo3)])) or lfp in nl[c][1]
                st_, mk_ = SC.rev_unit_before(p, c, day_md)
                s_du = at_due(p, due_score, d5, due, shared_app, av)
                rows0.append(
                    (
                        pn, p, c, "past", tied, sim,
                        1 + int((on_s > sim).sum()) if not np.isnan(sim) else np.nan,
                        nprof, "off", int(st_), int(mk_), sim, nprof, s_du[0], s_du[1],
                    )
                )  # fmt: skip
        # ---- the members as the rosters show them before T
        T = due - TD(LAG, "D")
        t5, t3, t1, t3s = (
            T - TD(5 * 365 + 1, "D"),
            T - TD(3 * 365 + 1, "D"),
            T - TD(365, "D"),
            T - TD(3 * 365, "D"),
        )
        T_ts, day_T = pd.Timestamp(T), int((T - ONE).astype(np.int64))
        for p in sec_people.get(code, []):
            hs = hist_std[(code, p)]
            hs = hs[hs < T]
            if not len(hs) or hs[-1] < t3s:
                continue
            ha = hist_any[(code, p)]
            ha = ha[ha < T]
            dd, cc_, rr_ = seat[(code, p)]
            cid_last, ror_last = cc_[dd < T][-1], rr_[dd < T][-1]
            stable = cid_near(p, T, t3s, T - ONE)
            sim, nprof, v, sh = (
                at_due(p, due_score, d5, due, shared_app, av) if not LAG else score(p, t5, T, shared_app, av)
            )
            co_any = bool(len(sh[wres[sh] & (wdate[sh] >= t3)]))
            lfp = first_name_key(p)
            name_any = lfp in ap["pi_names"]
            if cid_last in nl:
                sh_ = v[np.isin(v, nl[cid_last][0])] if len(v) else empty
                co_else = bool(len(sh_[wres[sh_] & (wdate[sh_] >= t3)]))
                name_else = lfp in nl[cid_last][1]
            else:
                co_else, name_else = co_any, name_any
            shc = v[np.isin(v, c_works)] if len(v) else empty
            co_contact = bool(len(shc[wres[shc] & (wdate[shc] >= t3)]))
            g_any = g_else = g_contact = False
            for x_ in rev_pi.get(p, ()):
                for j, y_ in enumerate(pids):
                    for s0_, e0_, gpn_ in joint.get((x_, y_), ()):
                        if gpn_ != pn and s0_ < T_ts and (pd.isna(e0_) or e0_ > T_ts - YEAR * 3):
                            g_any = True
                            if not (cid_last != "" and at[j] == cid_last and cid_last != ap["cid"]):
                                g_else = True
                            if y_ == cpi:
                                g_contact = True
            st_, mk_ = SC.rev_unit_before(p, cid_last, day_T)
            sb_, mb_ = rev_before(p, cid_last, day_T)
            rows2.append(
                (
                    pn, p, bool(hs[-1] >= t1), cid_last, bool(stable), int(st_), int(mk_), int(sb_), int(mb_),
                    sim, nprof,
                    co_any, co_else, co_contact, name_any, name_else, lfp in c_name, g_any, g_else, g_contact,
                    bool(ror_last != "" and ror_last == ap["org_ror"]), hs[-1], ha[-1],
                    "standing" if p in fstd else ("temporary" if p in fp else "absent"),
                )
            )  # fmt: skip
        key = (code, T)
        if key not in vis_cache:
            dts, cds = code_rows.get(code, (NOD, np.array([])))
            vis_cache[key] = sorted(set(cds[(dts >= t1) & (dts < T)]) - {""})
        if code not in sec_hist:
            dts = code_rows.get(code, (NOD, np.array([])))[0]
            sec_hist[code] = (dts.min() if len(dts) else np.datetime64("NaT"), np.unique(dts))
        arows.append(
            (
                pn, seq, agenda, code, int(ap["fy"]), ap["cid"], due, md, sorted(ap["ext"]), bool(e0),
                pn in in_test, len(on_s), len(pids) - 1, vis_cache[key], len(fp), len(fstd), int(n_on),
                sec_hist[code][0],
                int(((sec_hist[code][1] >= md - TD(3 * 365, "D")) & (sec_hist[code][1] < md)).sum()),
                sorted(focal_cids.get(agenda, set())),
            )
        )  # fmt: skip
        for j, i in enumerate(pids):
            if i != cpi and at[j] and at[j] != ap["cid"]:
                s1, m1 = SC.pi_unit(i, at[j], day_md)
                s2, m2 = SC.pi_unit(i, at[j], day_T)
                s3, m3 = pi_before(i, at[j], day_T)
                crows.append((pn, i, cpi, at[j], int(s1), int(m1), int(s2), int(m2), int(s3), int(m3)))
        seq += 1
    kk += 1
    if kk % 250 == 0:
        say(f"meetings {kk}, applications {seq}, meeting members {len(rows0)}, due-date members {len(rows2)}")

A_ = pd.DataFrame(
    arows,
    columns=[
        "project_num", "seq", "agenda", "code", "fy", "cid", "due", "mdate", "ext", "in_test_e0", "in_test",
        "n_scored_meeting", "n_copi", "vis_cids_any", "n_meeting_any", "n_meeting_standing",
        "n_meeting_listed", "sec_first_roster", "sec_roster_dates_3y", "meeting_cids_any",
    ],
)  # fmt: skip
A_["multi"] = A_["cid"].isin(SC.multi)
A_.to_parquet(OUTM / "apps.parquet", index=False)
C_ = pd.DataFrame(
    crows,
    columns=["project_num", "pi_id", "contact_pi", "cid", "st_md", "mk_md", "st_T", "mk_T", "st_Tb", "mk_Tb"],
)
C_["multi"] = C_["cid"].isin(SC.multi)
C_.to_parquet(OUTM / "copis.parquet", index=False)
if not LAG:
    M0 = pd.DataFrame(
        rows0,
        columns=[
            "project_num", "person", "cid", "kind", "tied", "sim", "rank_eq", "n_prof", "where", "st", "mk",
            "sim_md", "n_prof_md", "sim_due", "n_prof_due",
        ],
    )  # fmt: skip
    M0["multi"] = M0["cid"].isin(SC.multi)
    M0.to_parquet(OUTM / "members_meeting.parquet", index=False)
    f_ = M0[(M0["where"] == "focal") & M0["sim"].notna()]
    d_ = (f_["sim"] - f_["sim_md"]).abs()
    say(
        f"meeting members {len(M0)} | scored standing reviewers {len(f_)}: fit computed here against "
        f"pairs_full, missing {int(f_['sim_md'].isna().sum())}, max difference {d_.max():.2e}, share within "
        f"1e-4 {(d_ <= 1e-4).mean():.4f}"
    )
M2 = pd.DataFrame(
    rows2,
    columns=[
        "project_num", "person", "vis", "cid", "stable", "st", "mk", "st_b", "mk_b", "sim", "n_prof",
        "co_any", "co_else", "co_contact", "name_any", "name_else", "name_contact", "g_any", "g_else",
        "g_contact", "inst_ror", "last_standing", "last_any", "where",
    ],
)  # fmt: skip
M2["multi"] = M2["cid"].isin(SC.multi)
M2.to_parquet(OUTM / "members_due.parquet", index=False)
say(
    f"applications {len(A_)} | in the main test {int(A_['in_test_e0'].sum())} | outside co-PIs "
    f"{len(C_)} | due-date members {len(M2)}: listed in the year before {int(M2['vis'].sum())}, of them at "
    f"the meeting as "
    f"standing {(M2.loc[M2['vis'], 'where'] == 'standing').mean():.3f}; earlier seat only "
    f"{int((~M2['vis']).sum())}, of them at the meeting in any role "
    f"{(M2.loc[~M2['vis'], 'where'] != 'absent').mean():.3f}"
)
(OUTM / "summary.txt").write_text("\n".join(log) + "\n")
say("done")
