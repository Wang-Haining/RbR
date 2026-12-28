"""Half scores with only the common team's papers left out, and institutions, schools and candidates read before the due date (NIH).

    uv run python -I src/supplementary/outside_co_pis/common_team.py        # after ties.py; embeddings, 180 GB, 15 minutes

Uses the set-up of build/strategic_full.py and the scoring of split_scores.py. Applications whose outside co-PIs share one institution. The
common team is every PI except the outside co-PIs. Writes to work/out/supplementary/outside_co_pis/ (person keys):

common_team_index.parquet    one row per pair of application and reviewer in the index of split_scores.py: its row there; `changed`, whether leaving
                             out only the common team's papers changes the profile; the institution counted by school (uid), whether an
                             outside co-PI is tied to it (act) and whether a recruitable PI is there (cand); for reviewers of the earlier
                             rosters whether the applicant's own institution ties them (home_tie), with schools read before the due date
common_team_scores.npy       half scores with the common team's papers left out, row for row, in the layout of split_scores.py
co_pis_common_team.parquet   per application: whether an outside co-PI meets the rule for a recruitable PI

Gate: with the papers of all PIs left out, the half scores of a random tenth of the applications equal those of split_scores.py."""

import os
import sys
from pathlib import Path

# ruff: noqa: E741, F821  (F821: the names below come from the exec-loaded set-up)
os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1", USE_SYM="0")
SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
O = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "supplementary" / "outside_co_pis"
O.mkdir(parents=True, exist_ok=True)
__file__ = str(SRC / "build" / "strategic_full.py")
text = (SRC / "build" / "strategic_full.py").read_text()
exec(text.split("stand_cnt = ")[0])  # set-up only
import school_units as su  # noqa: E402
from paths import IN as INP  # noqa: E402
from paths import OUT as OUTP  # noqa: E402
from split_eval import halves  # noqa: E402

K, Q = 20, 5
D64 = "datetime64[D]"
a = a.drop_duplicates("project_num").reset_index(drop=True)
rev_ids = cc.load_people(a)
w, by_person, by_aid = cc.load_works(rev_ids, set().union(*a["pi_oa"].values))
W, have, Aemb = cc.load_embeddings("specter2", w, a)
row_of = pd.Series(np.arange(len(a)), index=a["project_num"].values)
wdate, wprof = w["date"].values, w["prof_ok"].values
empty = np.array([], dtype=int)
V = np.random.default_rng(42).random((K, len(w)), dtype=np.float32)
say(f"works {len(w)}")
PI_OA = pd.read_csv(INP / "pi_oa.csv", dtype=str).groupby("pi_id")["oa_id"].agg(set).to_dict()
TM = pd.read_parquet(O / "team.parquet")
out_ = TM[TM["role"] == "outside"]
n_inst = out_.groupby("project_num")["cid"].nunique()
ONE = set(n_inst.index[n_inst == 1])
rest = {
    k: v["pi_id"].astype(int).tolist()
    for k, v in TM[(TM["role"] != "outside") & TM["project_num"].isin(ONE)].groupby("project_num")
}
outside = {
    k: (v["cid"].iloc[0], v["pi_id"].astype(int).tolist())
    for k, v in out_[out_["project_num"].isin(ONE)].groupby("project_num")
}
ai2 = a.set_index("project_num")
bad = [
    p
    for p in ONE
    if set().union(*[PI_OA.get(str(i), set()) for i in rest[p] + outside[p][1]]) != set(ai2.at[p, "pi_oa"])
]
say(f"applications {len(ONE)} | OpenAlex records by PI do not add up to the application's: {len(bad)}")
assert not bad

IX = pd.read_parquet(OUTP / "split_B" / "index.parquet")
S0 = np.load(OUTP / "split_B" / "scores.npy", mmap_mode="r")
sel = np.flatnonzero(IX["project_num"].isin(ONE).to_numpy())
X = IX.iloc[sel].reset_index(drop=True)
X["row"] = sel
five = np.timedelta64(5 * 365 + 1, "D")


def score(person: str, lo, hi, leave: np.ndarray, av: np.ndarray) -> tuple:
    """score() of split_scores.py: the papers used and the half scores."""
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= lo) & (wdate[v] < hi)] if len(v) else empty
    prof = v[wprof[v] & ~np.isin(v, leave)] if len(v) else empty
    prof = prof[have[prof]]
    return prof, (
        halves(W[prof].astype(np.float32) @ av, V[:, prof], Q)
        if len(prof) >= 3
        else np.full((4, K), np.nan, dtype=np.float32)
    )


# ---- half scores
S1 = np.array(S0[sel])
changed, gate_n, gate_d, gate_m = np.zeros(len(X), bool), 0, 0.0, 0
tenth = set(np.random.default_rng(42).choice(sorted(ONE), size=len(ONE) // 10, replace=False).tolist())
mday = {p: np.datetime64(d, "D") for p, d in zip(P["project_num"], P["mdate"], strict=True)}
per, kind = X["person"].to_numpy(), X["kind"].to_numpy()
for p, idx in X.groupby("project_num", sort=False).indices.items():
    ap = ai2.loc[p]
    md, due = mday[p], np.datetime64(ap["due"], "D")
    every = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    common = np.unique(
        np.concatenate([by_aid.get(x, empty) for i in rest[p] for x in PI_OA.get(str(i), set())] + [empty])
    )
    assert np.isin(common, every).all()
    only = np.setdiff1d(every, common)
    av = Aemb[row_of[p]].astype(np.float32)
    for i in idx:
        hi = md if kind[i] == "meet" else due
        v = by_person.get(per[i], empty)
        v = v[(wdate[v] >= hi - five) & (wdate[v] < hi)] if len(v) else empty
        hit = len(v) and np.isin(v, only).any()
        if hit:
            new, h = score(per[i], hi - five, hi, common, av)
            changed[i] = len(new) != int(X["n_papers"].iat[i])
            S1[i] = h
        if hit or p in tenth:
            _, h0 = score(per[i], hi - five, hi, every, av)
            s0 = np.asarray(S0[sel[i]])
            gate_n += 1
            gate_m += int((np.isfinite(h0) != np.isfinite(s0)).any())
            d = np.abs(h0 - s0)
            gate_d = max(gate_d, float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
X["changed"] = changed
say(
    f"gate: {gate_n} pairs rescored with all PIs' papers left out | largest difference from split_scores.py {gate_d:.2e} | scored in one only {gate_m}"
)
assert gate_n and gate_d < 1e-5 and not gate_m
say(
    f"pairs {len(X)} | with a paper shared only with an outside co-PI {int(changed.sum())}, applications {X.loc[changed, 'project_num'].nunique()}"
)
fin0, fin1 = np.isfinite(np.asarray(S0[sel])[:, 2:, :]).all(1).any(1), np.isfinite(S1[:, 2:, :]).all(1).any(1)
say(f"half scores: before {int(fin0.sum())}, after {int(fin1.sum())}, gained {int((fin1 & ~fin0).sum())}")

# ---- units, ties of the outside co-PIs and candidates, from records before the due date
SC = su.Schools(pd.read_parquet(OUTP / "dept_rule" / "pi_dept.parquet"))
rm_ = pd.read_csv(OUTP / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk_ = pd.read_csv(INP / "pi_links_all.csv", dtype=str)
rv_ = rm_.merge(lk_, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rv_["pi_id"] = rv_["pi_id"].astype(float).astype("int64")
SC.set_rosters(r, rv_.groupby("person")["pi_id"].agg(list).to_dict())
text2 = (SRC / "build" / "use_members.py").read_text()
exec(
    text2[text2.index("def award_before") : text2.index("\n\n\n", text2.index("def pi_before"))]
)  # award_before, rev_before, pi_before
rs = r[~r["temp"]]
seats = {k: (v["date"].values.astype(D64), v["last_first"].values) for k, v in rs.groupby("code")}
YEAR1, YEAR5 = np.timedelta64(365, "D"), np.timedelta64(5 * 365, "D")
uid_, act_, cand_, home_ = (
    np.full(len(X), "", object),
    np.zeros(len(X), bool),
    np.zeros(len(X), bool),
    np.zeros(len(X), bool),
)
cid = X["cid"].to_numpy(dtype=object)
cand_rows = []
for p, idx in X.groupby("project_num", sort=False).indices.items():
    ap = ai2.loc[p]
    due = np.datetime64(ap["due"], "D")
    day_due, day_meet = int(due.astype(np.int64)), int(mday[p].astype(np.int64))
    before = day_due - 1
    info = {}
    for i in idx:
        c = cid[i]
        if c:
            info[i] = (
                rev_before(per[i], c, before)
                if kind[i] == "due"
                else SC.rev_unit(ap["agenda"], per[i], c, day_meet)
            )
    comp = {
        c: su.components({m for i, (s, m) in info.items() if cid[i] == c and s >= 2})
        for c in {cid[i] for i in info if cid[i] in SC.multi}
    }
    oc, opis = outside[p]
    ou = [pi_before(i, oc, before) for i in opis]
    d_, lf_ = seats.get(ap["code"], (np.array([], dtype=D64), np.array([])))
    names = set(lf_[(d_ >= due - YEAR1) & (d_ < due)])
    own = set(rest[p])
    cc_ = {}
    for i in idx:
        c = cid[i]
        if not c:
            continue
        s, m = info[i]
        if c not in SC.multi:
            u, um = c, su.ALL
        elif s >= 2:
            um = next(g_ for g_ in comp[c] if g_ & m)
            u = f"{c}|{su.name(um)}"
        else:
            u, um = f"{c}|?{per[i]}", 0
        uid_[i] = u
        act_[i] = c == oc and any(not (s >= 2 and x[0] >= 2 and (m & x[1]) == 0) for x in ou)
        if (c, um) not in cc_:
            v = cred_pool.get((c, ap["code"]))
            ok = False
            if v is not None:
                k_ = (v[0] < due) & (v[0] >= due - YEAR5)
                ids = {
                    int(q)
                    for q, lf in zip(v[1][k_], v[2][k_], strict=True)
                    if int(q) not in own and lf not in names
                }
                if c not in SC.multi or not um:
                    ok = bool(ids)
                else:
                    ok = any(y[0] < 2 or (y[1] & um) for y in (pi_before(q, c, before) for q in ids))
            cc_[(c, um)] = ok
        cand_[i] = cc_[(c, um)]
    # does an outside co-PI meet the rule for a recruitable PI?
    v = cred_pool.get((oc, ap["code"]))
    ok = False
    if v is not None:
        k_ = (v[0] < due) & (v[0] >= due - YEAR5)
        ok = any(int(q) in set(opis) and lf not in names for q, lf in zip(v[1][k_], v[2][k_], strict=True))
    cand_rows.append((p, ok, any(x[0] < 2 for x in ou), len(opis)))
X["uid"], X["act"], X["cand"] = uid_, act_, cand_
# the applicant's own institution, schools before the due date
hm = {
    k: v
    for k, v in TM[TM["role"].isin(["contact PI", "inside"]) & TM["project_num"].isin(ONE)].groupby(
        "project_num"
    )
}
for p, idx in X[X["kind"] == "due"].groupby("project_num", sort=False).groups.items():
    ap = ai2.loc[p]
    if not ap["cid"]:
        continue
    before = int(np.datetime64(ap["due"], "D").astype(np.int64)) - 1
    mem = [pi_before(int(i), ap["cid"], before) for i in hm[p]["pi_id"]]
    m0 = su.AWARD_MASK.get(str(ap["org_type"]).strip().upper(), 0) if isinstance(ap["org_type"], str) else 0
    if ap["cid"] in SC.multi and m0:  # the contact PI's school is that of the application's own award
        mem = [(6, m0)] + [
            pi_before(int(i), ap["cid"], before) for i in hm[p].loc[hm[p]["role"] == "inside", "pi_id"]
        ]
    for i in idx:
        if cid[i] == ap["cid"]:
            s, m = rev_before(per[i], cid[i], before)
            home_[i] = any(not (s >= 2 and x[0] >= 2 and (m & x[1]) == 0) for x in mem)
X["home_tie"] = home_
X.to_parquet(O / "common_team_index.parquet", index=False)
np.save(O / "common_team_scores.npy", S1)
pd.DataFrame(
    cand_rows, columns=["project_num", "co_pi_is_candidate", "co_pi_school_unknown", "n_outside_co_pis"]
).to_parquet(O / "co_pis_common_team.parquet", index=False)
say("done")
