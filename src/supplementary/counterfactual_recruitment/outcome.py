"""Paired counterfactual recruitment comparison (protocol v1.0): predicted and realized loss of panel fit for every member of every comparable set.

    GATES=1 uv run python -I outcome.py     checks of the plumbing against the tables of outside_co_pis/; reads no comparable set, prints no loss of this design
    uv run python -I outcome.py             the run: res/app_level.parquet (application numbers; not distributed), res/app_coded.csv (no keys), res/gates.json

The pool and the reviewer profiles are computed as for the application without its outside co-PI, with the statements of common_team.py. A member of a
comparable set and a reviewer are tied when they are at the same institution unless the schools of both are known and differ.

Schools. Every school (reviewers, the observed co-PI, the retained team, the split of institutions by school) is read from the school table (base.E).
Every flag of outside_co_pis/ that depends on schools is recomputed from it and must equal the stored one row for row. Nothing is written outside base.T."""
import hashlib, json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import E, E_ROWS, F, T, school_rows
os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")      # as common_team.py
os.environ.pop("COI_WORK", None)
sys.path[:0] = [f"{F}/src", f"{F}/src/build"]
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import panelfit_nih as pn
import school_units as su
import coi_common as cc
from paths import IN as INP, OUT as OUTP
GATES = os.environ.get("GATES", "") == "1"
SFILE = os.environ.get("SFILE", f"{T}/freeze/S.parquet")
RES_DIR = f"{T}/res"
t0 = time.time()
def say(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)
assert str(INP).startswith(f"{F}/work/") and str(OUTP).startswith(f"{F}/work/")
assert school_rows() == E_ROWS, "not the school table of the paper"
O = OUTP / "supplementary" / "outside_co_pis"
K3, EPS = 3, 1e-12
IX = pn.IX
n = len(IX)
IXel = IX["el"].to_numpy(dtype=bool)
meet, due = pn.kind == "meet", pn.kind == "due"
key = pd.MultiIndex.from_arrays([IX["project_num"], IX["person"]])

# ---------------------------------------------------------------- eligibility without the outside co-PI
def pairs(x):
    return set(map(tuple, x[["project_num", "person"]].to_numpy()))
def only_outside(x):
    x = x[x["paper"] | x["award"]].assign(o=lambda d: d["role"] == "outside")
    s = x.groupby(["project_num", "person"])["o"].all()
    return set(s.index[s])
Q = pd.read_parquet(O / "seats.parquet")
Z, D = pd.read_parquet(O / "due_seats.parquet"), pd.read_parquet(O / "due_ties.parquet")
back_meet = only_outside(pd.read_parquet(O / "collab_by_pi.parquet")) - pairs(Q[Q["c_inst_org"] | Q["c_inst_canon"] | Q["pi_is_reviewer"]])
back_due = only_outside(D) - pairs(Z[Z["inst"] | Z["name"]])
back = (meet & np.asarray(key.isin(pd.MultiIndex.from_tuples(sorted(back_meet))))) | (due & np.asarray(key.isin(pd.MultiIndex.from_tuples(sorted(back_due)))))
assert not (back & pn.el_).any()
free = pn.el_ | back
I1 = pd.read_parquet(O / "common_team_index.parquet")
S1 = np.load(O / "common_team_scores.npy")
row = I1["row"].to_numpy()
pos1 = np.full(n, -1); pos1[row] = np.arange(len(I1))
def widen(col, fill, dtype):
    x = np.full(n, fill, dtype); x[row] = I1[col].to_numpy(); return x
uid, observed = widen("uid", "", object), widen("act", False, bool)
cidb = widen("cid", "", object)
common = pairs(D[(D["paper"] | D["award"]) & (D["role"] != "outside")])
named = Z.drop_duplicates(["project_num", "person"]).set_index(["project_num", "person"])["name"]
home = pd.read_parquet(pn.IN / f"app_inst{pn.SFX}.parquet", columns=["project_num", "cid"]).set_index("project_num")["cid"]
el_due, flips = free.copy(), 0
for i, p, x, kind, c, tie in zip(row, I1["project_num"], I1["person"], I1["kind"], I1["cid"], I1["home_tie"], strict=True):
    if kind != "due" or not c or c != home.get(p, ""):
        continue
    e = not tie and not bool(named.at[(p, x)]) and (p, x) not in common
    flips += int(e != bool(free[i]))
    el_due[i] = e
say("reviewers back in the pool without the outside co-PIs: at the meeting", int((back & meet).sum()), "| on the earlier rosters", int((back & due).sum()), "| eligibility at the applicant institution changed by schools before the due date:", flips)

# ---------------------------------------------------------------- schools
CANON = json.loads((INP / "canon.json").read_text())
r = cc.load_rosters(cc.load_ror())
r["rkey"] = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
r["cid"] = r["rkey"].map(lambda k: CANON.get("R:" + k, ""))
rm_ = pd.read_csv(OUTP / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk_ = pd.read_csv(INP / "pi_links_all.csv", dtype=str)
rv_ = rm_.merge(lk_, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rv_["pi_id"] = rv_["pi_id"].astype(float).astype("int64")
REV = rv_.groupby("person")["pi_id"].agg(list).to_dict()
text2 = (Path(F) / "src" / "build" / "use_members.py").read_text()
code2 = text2[text2.index("def award_before") : text2.index("\n\n\n", text2.index("def pi_before"))]
def lookups(table):
    sc = su.Schools(pd.read_parquet(table))
    sc.set_rosters(r, REV)
    ns = {"SC": sc, "su": su, "np": np}
    exec(code2, ns)                 # award_before, rev_before, pi_before of use_members.py (definitions only), bound to this table
    return sc, ns
SC, N = lookups(E)
say("institutions split by school:", len(SC.multi))

AA = pd.read_parquet(O / "apps_all.parquet").drop_duplicates("project_num").set_index("project_num")
AP = pd.read_parquet(f"{T}/tab/apps.parquet")
FINP = pd.read_parquet(f"{T}/diag/final_apps.parquet").project_num.tolist()
AP = AP[AP.project_num.isin(set(FINP))].drop_duplicates("project_num").set_index("project_num")
assert len(AP) == len(FINP) and AP.index.isin(AA.index).all() and all(p in pn.groups for p in AP.index)
TM = pd.read_parquet(O / "team.parquet")
TMo = TM[TM["role"] == "outside"].drop_duplicates(["project_num", "pi_id"]).set_index(["project_num", "pi_id"])
HM = {p: g for p, g in TM[TM["role"].isin(["contact PI", "inside"])].groupby("project_num")}
TMk = TM.drop_duplicates(["project_num", "pi_id"]).set_index(["project_num", "pi_id"])
OT = pd.read_parquet(INP / "awards.parquet", columns=["project_num", "org_type"]).drop_duplicates("project_num").set_index("project_num")["org_type"]
say("applications", len(AP), "| study sections", AP.code.nunique())

def tied(c_m, s_m, k_m, cid_r, s_r, k_r):
    """reviewers tied to a member: same institution, unless the schools of both are known and differ"""
    return (cid_r == c_m) & ~((s_r >= 2) & (s_m >= 2) & ((k_r & k_m) == 0))

def app_setup(p, SC, N):
    """Reviewer rows of one application with their schools, the observed co-PI's school, and the ties of the reviewers at the applicant's own institution to the
    retained team, all read from one school table with the statements of the existing program. Eligibility without the outside co-PI follows from them."""
    rows = pn.groups[p]
    assert (pos1[rows] >= 0).all(), "a reviewer row without half scores in the stored table"
    m, d = rows[pn.kind[rows] == "meet"], rows[pn.kind[rows] == "due"]
    aa, ap = AA.loc[p], AP.loc[p]
    due_day = int(np.datetime64(aa["due"], "D").astype(np.int64)); meet_day = int(np.datetime64(aa["mdate"], "D").astype(np.int64))
    assert due_day == int(np.datetime64(ap["due"], "D").astype(np.int64))
    before = due_day - 1
    out = {"m": m, "d": d, "before": before}
    for nm, rr, kind in (("m", m, "meet"), ("d", d, "due")):
        per, cid = pn.per_[rr], cidb[rr]
        info = [((N["rev_before"](x, c, before) if kind == "due" else SC.rev_unit(aa["agenda"], x, c, meet_day)) if c else (-2, 0)) for x, c in zip(per, cid)]
        out["cid_" + nm] = cid
        out["s_" + nm] = np.array([a[0] for a in info], dtype=np.int64); out["k_" + nm] = np.array([a[1] for a in info], dtype=np.int64)
    oc, copi = ap["copi_cid"], int(ap["copi"])
    so, ko = N["pi_before"](copi, oc, before)
    out["obs"] = (oc, int(so), int(ko))
    # the applicant's own institution: the retained team (contact PI and co-PIs there)
    h = aa["cid"] if isinstance(aa["cid"], str) else ""
    hm = HM.get(p)
    ht_m, ht_d, team = np.zeros(len(m), bool), np.zeros(len(d), bool), []
    if h and hm is not None:
        t_ = OT.get(p)
        m0 = su.AWARD_MASK.get(str(t_).strip().upper(), 0) if isinstance(t_, str) else 0
        # common_team.py: schools before the due date; at an institution split by school the contact PI's school is that of the application's own award
        mem = [N["pi_before"](int(i), h, before) for i in hm["pi_id"]]
        if h in SC.multi and m0:
            mem = [(6, m0)] + [N["pi_before"](int(i), h, before) for i in hm.loc[hm["role"] == "inside", "pi_id"]]
        # ties.py and school_rule.py: schools read at the meeting
        for i, role in zip(hm["pi_id"], hm["role"]):
            u = ((3, su.ALL) if h not in SC.multi else ((6, m0) if m0 else SC.pi_unit(int(i), h, meet_day))) if role == "contact PI" else SC.pi_unit(int(i), h, meet_day)
            team.append((int(i), role, int(u[0]), int(u[1])))
        for j in np.flatnonzero(out["cid_d"] == h):
            ht_d[j] = any(not (out["s_d"][j] >= 2 and x[0] >= 2 and (int(out["k_d"][j]) & x[1]) == 0) for x in mem)
        for j in np.flatnonzero(out["cid_m"] == h):
            ht_m[j] = any(not (out["s_m"][j] >= 2 and x[2] >= 2 and (int(out["k_m"][j]) & x[3]) == 0) for x in team)
    out["home"], out["ht_m"], out["ht_d"], out["team"] = h, ht_m, ht_d, team
    # eligibility without the outside co-PI: panelfit_nih.py at the meeting, the statements above on the earlier rosters
    at_m = (cidb[m] != "") & (cidb[m] == h)
    out["fm"] = (IXel[m] | (at_m & ~ht_m & ~pn.collab_[m].astype(bool) & ~pn.self_[m].astype(bool))) | back[m]
    fd = (IXel[d] | back[d]).copy()
    for j in np.flatnonzero((cidb[d] != "") & (cidb[d] == h)):
        x = pn.per_[d][j]
        fd[j] = (not ht_d[j]) and not bool(named.at[(p, x)]) and (p, x) not in common
    out["fd"] = fd
    out["Sm"], out["Sd"] = S1[pos1[m]], S1[pos1[d]]
    return out

def unit_ids(SC, cid, s, k, per):
    """unit ids of common_team.py for the reviewer rows of one application (both rosters together): institution, or institution|school (schools that share a
    part merged), or institution|?person"""
    comp = {c: su.components({int(m_) for c2, s2, m_ in zip(cid, s, k) if c2 == c and s2 >= 2}) for c in set(cid) if c and c in SC.multi}
    u = np.full(len(cid), "", object)
    for i, (c, s_, m_, x) in enumerate(zip(cid, s, k, per)):
        if not c:
            continue
        if c not in SC.multi:
            u[i] = c
        elif s_ >= 2:
            u[i] = f"{c}|{su.name(next(g_ for g_ in comp[c] if g_ & int(m_)))}"
        else:
            u[i] = f"{c}|?{x}"
    return u

# ---------------------------------------------------------------- the reviewers of every application, and gates on the plumbing
SETUP, bad_act, bad_uid, bad_cid, n_rows, tmp_due, st_pairs = {}, 0, 0, 0, 0, 0, []
g0 = Counter()
ht_stored = widen("home_tie", False, bool)
for p in AP.index:
    z = app_setup(p, SC, N); SETUP[p] = z
    oc, so, ko = z["obs"]
    ap = AP.loc[p]
    bad_cid += int(oc != TMo.at[(p, int(ap["copi"])), "cid"])
    st_pairs.append((int(TMo.at[(p, int(ap["copi"])), "st"]), so, int(int(TMo.at[(p, int(ap["copi"])), "mk"]) == ko)))
    for nm in ("m", "d"):
        rr = z[nm]
        t_ = tied(oc, so, ko, z["cid_" + nm], z["s_" + nm], z["k_" + nm])
        bad_act += int((t_ != observed[rr]).sum()); n_rows += len(rr)
    rr = np.concatenate([z["m"], z["d"]])
    u_ = unit_ids(SC, np.concatenate([z["cid_m"], z["cid_d"]]), np.concatenate([z["s_m"], z["s_d"]]), np.concatenate([z["k_m"], z["k_d"]]), pn.per_[rr])
    bad_uid += int((u_ != uid[rr]).sum())
    tmp_due += int(pn.tmp_[z["d"]].sum())
    # the flags at the applicant's own institution and the eligibility that follows from them
    m, d, h = z["m"], z["d"], z["home"]
    g0["applicant_institution_differs_between_tables"] += int(h != (home.get(p, "") or ""))
    am, ad = (cidb[m] != "") & (cidb[m] == h), (cidb[d] != "") & (cidb[d] == h)
    g0["home_tie_meeting_differs"] += int((z["ht_m"][am] != pn.tie_[m][am]).sum()); g0["meeting_rows_at_home"] += int(am.sum())
    g0["home_tie_earlier_differs"] += int((z["ht_d"][ad] != ht_stored[d][ad]).sum()); g0["earlier_rows_at_home"] += int(ad.sum())
    g0["home_flag_differs"] += int((pn.home_[m] != am).sum()) + int((pn.home_[d] != ad).sum())
    g0["eligibility_meeting_differs"] += int((z["fm"] != free[m]).sum()); g0["eligibility_earlier_differs"] += int((z["fd"] != el_due[d]).sum())
    g0["eligibility_away_from_home_depends_on_schools"] += int((pn.el_[m][~am] != IXel[m][~am]).sum()) + int((pn.el_[d][~ad] != IXel[d][~ad]).sum())
    for i, role, st_, mk_ in z["team"]:
        x = TMk.loc[(p, i)]
        g0["team_school_differs"] += int((int(x["st"]), int(x["mk"])) != (st_, mk_)); g0["team_members_at_home"] += 1
    g0["person_twice_on_a_roster"] += int(len(set(pn.per_[m])) != len(m)) + int(len(set(pn.per_[d])) != len(d))
say(f"GATE schools: reviewer rows {n_rows} | tie to the observed co-PI differs from the stored flag: {bad_act} | unit id differs from the stored one: {bad_uid} | observed co-PI's institution differs from the team table: {bad_cid}")
say("GATE applicant's own institution, recomputed with the statements of the existing program:", json.dumps(dict(g0)))
sp = pd.DataFrame(st_pairs, columns=["at_meeting", "before_due", "same_schools"])
say("observed co-PI's school, status in the team table (read at the meeting, records on both sides of it) by status from records before the due date (the reading of the existing program, used here):")
print(pd.crosstab(sp.at_meeting, sp.before_due).to_string())
say(f"  school not known (status below 2): read at the meeting {int((sp.at_meeting < 2).sum())} | from records before the due date {int((sp.before_due < 2).sum())} | status or schools differ {int(((sp.at_meeting != sp.before_due) | (sp.same_schools == 0)).sum())}")
say(f"GATE pool: temporary reviewers among the rows of the earlier rosters: {tmp_due}")

def meeting(p, j, a, b):
    z = SETUP[p]; m = z["m"]
    sel, mea = z["Sm"][:, a, j], z["Sm"][:, b, j]
    fin = np.isfinite(sel) & np.isfinite(mea)
    st = fin & ~pn.tmp_[m]
    e = np.flatnonzero(st & z["fm"])
    o = e[np.argsort(-sel[e], kind="stable")]
    return st, o, mea, float(mea[o][:K3].mean()), float(mea[st].mean())
def earlier(p, j, a):
    z = SETUP[p]; d = z["d"]
    ds = z["Sd"][:, a, j]
    sc = np.isfinite(ds) & ~pn.tmp_[d]
    e = np.flatnonzero(sc & z["fd"])
    return sc, e[np.argsort(-ds[e], kind="stable")], ds
EV = [(j, a, b) for j in range(pn.K) for a, b in ((pn.IA, pn.IB), (pn.IB, pn.IA))]
assert len(EV) == 40
def most_at_one(cids):
    """the largest number of reviewers that share one institution (reviewers without an institution share none)"""
    c = [x for x in cids if x]
    return max((c.count(x) for x in set(c)), default=0)
def minimum_panel():
    """evaluations that fail Section 3.7 on the pools in use: fewer than five scored or four eligible standing reviewers at the meeting or on the earlier rosters;
    fewer than three eligible reviewers left when the institution with the most of them leaves"""
    small_m = small_d = inst = 0
    for p in AP.index:
        z = SETUP[p]
        for j, a, b in EV:
            st, o_, *_ = meeting(p, j, a, b)
            sc, od_, _ = earlier(p, j, a)
            small_m += int(st.sum() < 5 or len(o_) < K3 + 1); small_d += int(sc.sum() < 5 or len(od_) < K3 + 1)
            inst += int(len(o_) - most_at_one(z["cid_m"][o_].tolist()) < K3) + int(len(od_) - most_at_one(z["cid_d"][od_].tolist()) < K3)
    return small_m, small_d, inst
g_small, g_due, g_inst = minimum_panel()
say(f"GATE meeting: evaluations with fewer than five scored or four eligible standing reviewers: {g_small}")
say(f"GATE earlier rosters: evaluations with fewer than five scored or four eligible standing reviewers: {g_due}")
say(f"GATE three eligible reviewers remain whichever institution leaves, so that every member of any comparable set leaves three: evaluations where they do not: {g_inst}")
G0_ZERO = ("applicant_institution_differs_between_tables", "home_tie_meeting_differs", "home_tie_earlier_differs", "eligibility_meeting_differs", "eligibility_earlier_differs",
           "eligibility_away_from_home_depends_on_schools", "team_school_differs", "person_twice_on_a_roster", "home_flag_differs")
GATE = {"tie_flags_differ": bad_act, "unit_ids_differ": bad_uid, "copi_institution_differs": bad_cid, "temporary_on_earlier_rosters": tmp_due, "meeting_small": g_small,
        "earlier_small": g_due, "fewer_than_three_after_an_institution_leaves": g_inst, "applicant_institution": dict(g0)}
GATE_OK = g_inst == bad_act == bad_uid == bad_cid == tmp_due == g_small == g_due == 0 and all(g0[k] == 0 for k in G0_ZERO)
say("GATES of the plumbing all pass:", GATE_OK)
if GATES:
    say("gates only: no comparable set was read and no loss of this design was computed"); sys.exit(0 if GATE_OK else 1)
assert GATE_OK, "a gate of the plumbing failed: nothing of the new design is computed"

# ================================================================ the run (after the freeze)
import choice_rules as cr
FRZ = json.load(open(f"{T}/freeze/freeze.json"))
assert hashlib.sha256(open(SFILE, "rb").read()).hexdigest() == FRZ["S_sha256_file"], "the comparable sets are not the frozen ones"
assert FRZ["school_table"]["rows_sha256"] == E_ROWS and FRZ["programs"]["outcome.py"] == hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "not the frozen program or school table"
assert FRZ["programs"]["choice_rules.py"] == hashlib.sha256(open(cr.__file__, "rb").read()).hexdigest(), "not the frozen rules"
SS = pd.read_parquet(SFILE).sort_values(["project_num", "m"]).reset_index(drop=True)
assert set(SS.project_num) == set(AP.index)
SG = {p: g for p, g in SS.groupby("project_num", sort=False)}
TEAM = TM.groupby("project_num")["pi_id"].agg(lambda s_: set(int(x) for x in s_ if x == x)).to_dict()
bad, note = defaultdict(int), defaultdict(int)
for p in AP.index:                                    # the structure of the sets; no reviewer is involved
    g, ap = SG[p], AP.loc[p]
    oc, so, ko = SETUP[p]["obs"]
    mi, pid, cidm, ps, cp, sv = g.m.to_numpy(), g.pi_id.to_numpy(), g.cid.to_numpy(), g.pos.to_numpy(), g.cpos.to_numpy(), g.s.to_numpy()
    bad["copi_row"] += int(mi[0] != 0 or (mi[1:] == 0).any() or int(pid[0]) != int(ap["copi"]) or cidm[0] != oc or (int(g.st.iloc[0]), int(g.mk.iloc[0])) != (so, ko))
    bad["member_at_applicant_institution"] += int((cidm[1:] == (ap["app_cid"] or "~")).sum()) + int((cidm[1:] == "").sum())
    bad["member_on_team"] += int(sum(int(x) in TEAM.get(p, set()) for x in pid[1:]))
    bad["member_twice"] += int(len(set(pid.tolist())) != len(pid))
    q, qc = np.sort(ps[ps > 0]), np.sort(cp[cp > 0])
    bad["positions"] += int(not np.array_equal(q, np.arange(1, len(q) + 1)) or not np.array_equal(qc, np.arange(1, len(qc) + 1)) or len(q) > 50 or len(qc) > 10
                            or ((ps[1:] == 0) & (cp[1:] == 0)).any() or ps[0] != 0 or cp[0] != 0)
    by = np.argsort(ps[ps > 0], kind="stable")
    bad["positions_not_by_similarity"] += int((np.diff(sv[ps > 0][by]) > 0).any())
    # the school of each substitute against the same table read without the rule on undated records (the statement that reads the observed co-PI): the two differ
    # only where a record without a notice date, in a fiscal year that ends after the due date, decides the school
    stm_, mkm_ = g.st.to_numpy(), g.mk.to_numpy()
    dif_ = np.array([N["pi_before"](int(x), c, SETUP[p]["before"]) != (int(s_), int(k_)) for x, c, s_, k_ in zip(pid[1:], cidm[1:], stm_[1:], mkm_[1:])], bool)
    note["substitute_school_differs_from_the_reading_that_keeps_undated_records"] += int(dif_.sum()); note["of_them_among_the_first_ten"] += int((dif_ & (ps[1:] >= 1) & (ps[1:] <= 10)).sum())
    bad["one_unit_institution_not_read_as_one_unit"] += int(sum((c not in SC.multi) != (int(s_) == 3) for c, s_ in zip(cidm[1:], stm_[1:])))
say("structure of the sets:", json.dumps(dict(bad)), "| rows", len(SS), "| applications", len(SG), "| for the record (not a gate):", json.dumps(dict(note)))
APPS = list(AP.index)
ALLK = set(cr.KEYS) | set(cr.DKEYS)
ROWS = []
for p in APPS:
    z, g = SETUP[p], SG[p]
    m, d = z["m"], z["d"]
    mi, cidm, stm, mkm = g.m.to_numpy(), g.cid.to_numpy(), g.st.to_numpy(), g.mk.to_numpy()
    ap = AP.loc[p]
    Td = np.stack([tied(c, int(s_), int(k_), z["cid_d"], z["s_d"], z["k_d"]) for c, s_, k_ in zip(cidm, stm, mkm)])
    Tm = np.stack([tied(c, int(s_), int(k_), z["cid_m"], z["s_m"], z["k_m"]) for c, s_, k_ in zip(cidm, stm, mkm)])
    bad["copi_ties"] += int((Td[0] != observed[d]).sum() + (Tm[0] != observed[m]).sum())      # the observed co-PI's ties are the stored flags
    sets = cr.member_sets(mi, g.pos.to_numpy(), g.cpos.to_numpy())
    ukey = [(c, int(k_)) if s_ >= 2 else (c, "?", int(i)) for i, (c, s_, k_) in enumerate(zip(cidm, stm, mkm))]
    unk_d, noinst_d = (z["s_d"] < 2) & (z["cid_d"] != ""), z["cid_d"] == ""
    # the designated targets: the row of each earlier-roster reviewer on the meeting roster, by person
    where_m = {x: i for i, x in enumerate(pn.per_[m])}
    t_d = np.array([where_m.get(x, -1) for x in pn.per_[d]], dtype=np.int64)
    tmp_m, fm = pn.tmp_[m].astype(bool), z["fm"]
    acc, advs, obss = defaultdict(float), [], []
    for j, a, b in EV:
        st, o, mea, before, mean = meeting(p, j, a, b)
        sc, od, ds = earlier(p, j, a)
        tg = cr.target_arrays(t_d[od], fm, tmp_m, Tm, o)
        tg["adv"] = before - mean
        o0, inc, bd = cr.evaluation(mea[o], Tm[:, o], ds[od], Td[:, od], sets, ukey, unk_d[od], noinst_d[od], tgt=tg)
        advs.append(before - mean); obss.append(o0)
        for k, x in inc.items():
            acc[k] += x
        for k, x in bd.items():
            bad[k] += x
    assert set(acc) <= ALLK, sorted(set(acc) - ALLK)
    row_ = {"project_num": p, "code": ap["code"], "members_k10": len(sets["k10"]), "subs_k10": len(sets["nocopi"]), "adv": float(np.mean(advs)), "obs": float(np.mean(obss)),
            "n_units": float(len({ukey[i] for i in sets["k10"]}))}
    row_.update({k: acc[k] / 40 for k in cr.KEYS})       # a quantity that never occurred is zero; a missing value stays missing and stops the run below
    for b_, _, _ in cr.BANDS:                             # a band of targets: the mean over the evaluations of the application that hold a target of the band
        ne = acc[f"dth_{b_}"]
        row_[f"dtn_{b_}"], row_[f"dth_{b_}"] = float(ne), float(ne > 0)
        for qn in cr.DTQ:
            row_[f"dt_{b_}_{qn}"] = acc[f"dt_{b_}_{qn}"] / ne if ne else 0.0
    ROWS.append(row_)
RES = pd.DataFrame(ROWS)
bad = dict(bad)
z0 = lambda k: bad.get(k, 0) == 0
none = RES.subs_k10 == 0
pairs_dt = (("loss", "rb"), ("inel", "inel_rb"), ("disp", "disp_rb"), ("oth", "oth_rb"), ("tot", "tot_rb"), ("loss_tgt", "rb_tgt"), ("loss_oth", "rb_oth"))
chk = {"class_shares_sum_to_one": bool(np.allclose(RES.cN + RES.cZ + RES.cP, 1.0)), "t1_equals_blind_where_no_member_removes_one_of_three": z0("t1_not_blind_outside_P"),
       "t2_equals_t1_outside_Z": z0("t2_not_t1_outside_Z") and float(RES.zdiff_out.abs().max()) == 0.0,
       "reach_any_of_three_equals_P": z0("reach_any_not_P") and bool(np.allclose(RES.d1_any, RES.cP)) and bool(np.allclose(RES.P_k10, RES.cP)),
       "three_reviewers_always_left": z0("three_left_meeting") and z0("three_left_earlier"),
       "observed_copi_as_in_existing_program": z0("copi_row") and z0("copi_ties"),
       "no_member_at_applicant_institution_or_on_team": z0("member_at_applicant_institution") and z0("member_on_team") and z0("member_twice"),
       "positions_in_order": z0("positions") and z0("positions_not_by_similarity"), "one_unit_institutions_read_as_one_unit": z0("one_unit_institution_not_read_as_one_unit"),
       "layer_one_agrees_by_definition": z0("layer1_disagrees"), "no_missing_value": bool(np.isfinite(RES.select_dtypes("number").to_numpy()).all()),
       "sets_without_substitutes": int(none.sum()),
       # the designated-target strategy
       "designated_loss_splits_add_up": z0("dt_split"), "designated_shares_nested": z0("dt_order"),
       "designated_roster_blind_is_that_of_the_main_analysis": z0("dt_blind") and float((RES.dt_all_rb - RES.rb_k10).abs().max()) == 0.0,
       "designated_reach_at_ranks_1_to_3_is_the_mean_of_D1": z0("dt_reach_not_d1") and float((RES.dt_r1_3_av - (RES.d1_1 + RES.d1_2 + RES.d1_3) / 3).abs().max()) <= 1e-12,
       "designated_every_evaluation_has_targets": bool((RES.dtn_all == 40).all()),
       "designated_fit_advantage_is_that_of_the_main_analysis": float((RES.dt_all_adv - RES.adv).abs().max()) <= 1e-12,
       "designated_equals_roster_blind_without_substitutes": bool(all(float((RES[f"dt_{b_}_{x}"] - RES[f"dt_{b_}_{y}"])[none].abs().max() if none.any() else 0.0) <= 1e-12
                                                                       for b_, _, _ in cr.BANDS for x, y in pairs_dt)),
       "designated_bands": {b_: {"applications_with_a_target": int((RES[f"dth_{b_}"] > 0).sum()), "in_all_40_evaluations": int((RES[f"dtn_{b_}"] == 40).sum()),
                                 "in_some": int(((RES[f"dtn_{b_}"] > 0) & (RES[f"dtn_{b_}"] < 40)).sum()), "evaluations": int(RES[f"dtn_{b_}"].sum())} for b_, _, _ in cr.BANDS}}
OKRUN = all(v for k, v in chk.items() if isinstance(v, bool))
say("GATES of the run:", json.dumps(chk), "| counts", json.dumps(bad))
os.makedirs(RES_DIR, exist_ok=True)
json.dump({"plumbing": GATE, "run": chk, "counts": bad, "for_the_record": dict(note), "ok": bool(GATE_OK and OKRUN), "S_sha256_file": FRZ["S_sha256_file"],
           "school_table_rows_sha256": E_ROWS}, open(f"{RES_DIR}/gates.json", "w"), indent=1)
assert OKRUN, "a gate of the run failed: no estimate is written"
RES.to_parquet(f"{RES_DIR}/app_level.parquet", index=False)
rng = np.random.default_rng(42)
code = {c: i for i, c in enumerate(rng.permutation(sorted(RES.code.unique())))}
out = RES.drop(columns=["project_num", "code"]).copy()
out.insert(0, "cluster", RES.code.map(code).to_numpy())
out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
out.insert(0, "app", np.arange(len(out)))
out.to_csv(f"{RES_DIR}/app_coded.csv", index=False, float_format="%.17g")
say("written: application-level table", RES.shape, "| coded copy without keys", out.shape, "| no estimate is printed by this program")
