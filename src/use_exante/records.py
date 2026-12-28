"""Records dated before the due date T that describe the institutions of both tests, and who of an institution was on the rosters.

    uv run python -I src/use_exante/records.py        # reads the raw tables; minutes on 8 processes, 60 GB

Uses the set-up of build/strategic_full.py (rosters, awards, institutions, schools), the member tables of build/use_members.py and the
units of units.py. Applications with a co-PI at another institution only. Writes to work/out/use_exante/records/ (application-level):

unit_records.parquet   per application and unit: PIs at the institution and at the unit funded through the same study
                       section in the five years before T, award records of the unit in the three fiscal years before T,
                       earlier awards with PIs at both institutions in the five years before T, same state
seats.parquet          per application and standing reviewer of the three years before T: first seat, seats before T, and
                       the institution of the reviewer's latest own award in the five years before T
rosters.parquet        per application and institution: people on the rosters of the year before T and at the meeting,
                       standing and temporary
meeting_people.parquet per application: everyone at the meeting with role, institution and school (person keys)
cycles.parquet         per application: the meeting of the cycle read from the application number
"""

import os
import sys
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "build")]
WORK = Path(os.environ.get("COI_WORK", SRC.parent / "work"))
# ruff: noqa: B007, E741, F821  (F821: the names below come from the exec-loaded set-up)
text = (SRC / "build" / "strategic_full.py").read_text()
A_MARK = "# ---------------------------------------------------------------- A: loophole size"
B_MARK = "# ---------------------------------------------------------------- B: use"
WORKS = "\nrev_ids = cc.load_people(a)"
assert text.count(A_MARK) == text.count(B_MARK) == text.count(WORKS) == 1
__file__ = str(SRC / "build" / "strategic_full.py")
exec(text.split(A_MARK)[0])
exec(text.split(B_MARK)[1].split(WORKS)[0])
O = WORK / "out" / "use_exante" / "records"
O.mkdir(parents=True, exist_ok=True)
MEM = WORK / "out" / "use_members"
D1, Y = np.timedelta64(1, "D"), np.timedelta64(365, "D")
U = pd.concat(
    [
        pd.read_parquet(WORK / "out" / "use_exante" / f"{k}.parquet", columns=["project_num", "cid", "um"])
        for k in ("main", "due")
    ]
).drop_duplicates()
AP = pd.read_parquet(
    MEM / "apps.parquet", columns=["project_num", "code", "agenda", "due", "mdate", "cid", "ext"]
)
AP = AP[AP["ext"].map(len) > 0].drop(columns="ext").reset_index(drop=True)
AP["T"] = AP["due"].values.astype("datetime64[D]")
ai3 = a.drop_duplicates("project_num").set_index("project_num")
AP["pi"] = AP["project_num"].map(ai3["pi_id"]).astype("int64")
AP["state"] = AP["project_num"].map(ai3["org_state"]).fillna("")
info = AP.set_index("project_num")
say(f"applications {len(AP)} | units {len(U)}")

# ---- units
pool = {
    k: (v["when"].values.astype("datetime64[D]"), v["pi_id"].values) for k, v in pos.groupby(["cid", "srg"])
}
recs = {c: (v["fy"].values, v["m"].values) for c, v in SC.records.groupby("cid")}
state_of = (
    pos.groupby("cid")["org_state"].agg(lambda s: s.mode().iloc[0] if len(s.dropna()) else "").to_dict()
)


def school_before(pi: int, cid: str, day: int) -> int:
    v = SC.idx.get((pi, cid))
    if v is None:
        return 0
    ok = (v[0] <= day) & (v[1] > 0)
    return int(v[1][ok][-1]) if ok.any() else 0


pairs = {}
pid_cid = {}


def at_time(p: int, s: np.datetime64) -> str:
    k = (p, s)
    if k not in pid_cid:
        pid_cid[k] = ci.org_at(p, s + np.timedelta64(60, "D"))
    return pid_cid[k]


for ids, s0 in zip(_mp["all_pi_ids"], _mp["s0"], strict=True):
    if pd.isna(s0):
        continue
    s0 = np.datetime64(s0, "D")
    cs = sorted({at_time(int(i), s0) for i in ids if i is not None and not pd.isna(i)} - {""})
    for x, y in itertools.permutations(cs, 2):
        pairs.setdefault((x, y), []).append(s0)
pairs = {k: np.array(v, dtype="datetime64[D]") for k, v in pairs.items()}
say(f"institution pairs with a joint award {len(pairs)}")
rows = []
for pn, cid, um in zip(U["project_num"], U["cid"], U["um"], strict=True):
    x = info.loc[pn]
    T = np.datetime64(x["T"], "D")
    day = int((T - D1).astype(np.int64))
    v = pool.get((cid, x["code"]))
    n_inst = n_unit = 0
    if v is not None:
        m = (v[0] < T) & (v[0] >= T - 5 * Y)
        who = {int(p) for p in v[1][m]} - {int(x["pi"])}
        n_inst = len(who)
        n_unit = (
            n_inst
            if (cid not in SC.multi or not um)
            else sum(bool(school_before(p, cid, day) & um) for p in who)
        )
    q = recs.get(cid)
    n_aw = 0
    if q is not None:
        t_ = pd.Timestamp(T)
        last = t_.year if (t_.month, t_.day) >= (10, 1) else t_.year - 1
        w = (q[0] >= last - 2) & (q[0] <= last)
        if um and um != su.ALL:
            w &= (q[1] & um) > 0
        n_aw = int(w.sum())
    j = pairs.get((x["cid"], cid))
    n_joint = int(((j < T) & (j >= T - 5 * Y)).sum()) if j is not None else 0
    rows.append(
        (pn, cid, um, n_inst, n_unit, n_aw, n_joint, bool(x["state"]) and state_of.get(cid, "") == x["state"])
    )
pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "cid",
        "um",
        "section_pis_inst",
        "section_pis_unit",
        "awards_3y",
        "joint_awards",
        "same_state",
    ],
).to_parquet(O / "unit_records.parquet", index=False)
say("unit records written")

# ---- reviewers
rev_pi = _rev.groupby("person")["pi_id"].agg(set).to_dict()
MD = pd.read_parquet(MEM / "members_due.parquet", columns=["project_num", "person", "cid"])
MD = MD[MD["project_num"].isin(set(AP["project_num"]))]
rows = []
for pn, p, cid in zip(MD["project_num"], MD["person"], MD["cid"], strict=True):
    x = info.loc[pn]
    T = np.datetime64(x["T"], "D")
    hs = hist_std[(x["code"], p)]
    hs = hs[hs < T]
    best = (np.datetime64("NaT", "D"), "")
    for i in rev_pi.get(p, ()):
        v = ci._by_pi.get(int(i))
        if v is None:
            continue
        w = v[0].astype("datetime64[D]")
        ok = (w < T) & (w >= T - 5 * Y)
        if ok.any() and (np.isnat(best[0]) or w[ok][-1] > best[0]):
            best = (w[ok][-1], v[1][ok][-1])
    rows.append((pn, p, hs[0], len(hs), p in rev_pi, best[0], best[1]))
pd.DataFrame(
    rows,
    columns=["project_num", "person", "first_seat", "seats", "has_pi_id", "latest_award", "latest_award_cid"],
).to_parquet(O / "seats.parquet", index=False)
say("seats written")

# ---- who of an institution was on the rosters
by_code = {
    k: v
    for k, v in r[["code", "date", "cid", "person", "temp"]]
    .assign(d=r["date"].values.astype("datetime64[D]"))
    .groupby("code")
}
by_ag = {k: v for k, v in r[["agenda", "cid", "person", "temp"]].groupby("agenda")}
rows, people = [], []
for t in AP.itertuples():
    T = np.datetime64(t.T, "D")
    g_ = by_code.get(t.code)
    c1 = {}
    if g_ is not None:
        w = g_[(g_["d"].values >= T - Y) & (g_["d"].values < T) & (g_["cid"] != "")]
        for tmp, name in ((False, "year_standing"), (True, "year_temporary")):
            for c, n in w[w["temp"] == tmp].groupby("cid")["person"].nunique().items():
                c1.setdefault(c, {})[name] = int(n)
    m = by_ag.get(t.agenda)
    if m is not None:
        for tmp, name in ((False, "meeting_standing"), (True, "meeting_temporary")):
            for c, n in m[(m["temp"] == tmp) & (m["cid"] != "")].groupby("cid")["person"].nunique().items():
                c1.setdefault(c, {})[name] = int(n)
        day = int(np.datetime64(t.mdate, "D").astype(np.int64))
        for p, c, tmp in zip(m["person"], m["cid"], m["temp"], strict=True):
            st_, mk_ = SC.rev_unit_before(p, c, day)
            people.append((t.project_num, p, c, bool(tmp), int(st_), int(mk_)))
    rows += [
        (
            t.project_num,
            c,
            *(
                v.get(k, 0)
                for k in ("year_standing", "year_temporary", "meeting_standing", "meeting_temporary")
            ),
        )
        for c, v in c1.items()
    ]
pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "cid",
        "year_standing",
        "year_temporary",
        "meeting_standing",
        "meeting_temporary",
    ],
).to_parquet(O / "rosters.parquet", index=False)
pd.DataFrame(people, columns=["project_num", "person", "cid", "temp", "st", "mk"]).to_parquet(
    O / "meeting_people.parquet", index=False
)
say("roster roles written")

# ---- the cycle read from the application number
C = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "cycles.parquet")
C = C[C["project_num"].isin(set(AP["project_num"]))]
mt = meetings.copy()
mt["d"] = pd.to_datetime(mt["date"])
mt = (
    mt[~mt["ambiguous"]]
    .drop_duplicates(["code", "cyc", "cyc_year"])
    .set_index(["code", "cyc", "cyc_year"])["d"]
)
all_d = {
    k: np.unique(pd.to_datetime(v["date"]).values.astype("datetime64[D]"))
    for k, v in meetings.groupby("code")
}
rows = []
for pn, bd, bn in zip(C["project_num"], C["by_dates"], C["by_number"], strict=True):
    x = info.loc[pn]
    cyc, yr = {0: 2, 1: 6, 2: 10}[int(bn) % 3], int(bn) // 3
    d_ = mt.get((x["code"], cyc, yr), pd.NaT)
    T = pd.Timestamp(x["T"])
    late_ = T.month - {0: 2, 1: 6, 2: 10}[int(bd) % 3]
    Tn = pd.Timestamp(year=yr, month=cyc + late_, day=5)
    dd = all_d.get(x["code"], np.array([], dtype="datetime64[D]"))
    between = int(((dd >= np.datetime64(Tn, "D")) & (dd < np.datetime64(T, "D"))).sum())
    rows.append((pn, int(bd), int(bn), Tn, d_, bool(pd.notna(d_) and d_ < T), between))
pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "by_dates",
        "by_number",
        "due_by_number",
        "meeting_by_number",
        "meeting_before_T",
        "meetings_between",
    ],
).to_parquet(O / "cycles.parquet", index=False)
say("cycles written; done")
