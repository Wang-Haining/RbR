"""Who at each review meeting is tied to which PI of the application, and how often a co-PI's institution would have had somebody at the
meeting of another study section (NIH).

    uv run python -I src/supplementary/outside_co_pis/ties.py        # raw tables; 10 minutes, 60 GB

Uses the set-up of build/strategic_full.py (rosters, awards, institutions, schools) without running its analyses. All 48,852 applications.
Writes to work/out/supplementary/outside_co_pis/ (application-level, person keys):

apps_all.parquet       one row per application: meeting, section, cycle, dates, applicant institution, number of PIs
team.parquet           one row per PI: role, institution and school at the meeting, whether the institution is known and linked to the
                       rosters, whether the high-confidence label set agrees, whether the PI has an OpenAlex record
seats.parquet          applications with an outside co-PI: every seat at the meeting with the ties of the main analysis
seat_pi.parquet        every seat at the institution of a co-PI, one row per co-PI: same school (hi, lo), both school look-ups
mail.parquet           mail reviewers of the meeting at the institution of an outside co-PI
base_rate.parquet      per application and kind of member (outside co-PI, applicant institution): somebody of the institution at the
                       meeting (hi rule), and the share of the other sections' meetings of the same cycle where that is so
collab_by_pi.parquet   seats with a collaborative tie in applications with an outside co-PI, one row per PI: paper, shared award
Gate: over the PIs of an application the collaborative ties add up to those of the main analysis."""

import os
import sys
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
O = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "supplementary" / "outside_co_pis"
O.mkdir(parents=True, exist_ok=True)
# ruff: noqa: E741, F821  (F821: the names below come from the exec-loaded set-up)
text = (SRC / "build" / "strategic_full.py").read_text()
A_MARK = "# ---------------------------------------------------------------- A: loophole size"
B_MARK = "# ---------------------------------------------------------------- B: use"
WORKS = "\nrev_ids = cc.load_people(a)"
assert text.count(A_MARK) == text.count(B_MARK) == text.count(WORKS) == 1
__file__ = str(SRC / "build" / "strategic_full.py")
exec(text.split(A_MARK)[0])
exec(text.split(B_MARK)[1].split(WORKS)[0])
D64 = "datetime64[D]"
a = a.drop_duplicates("project_num").reset_index(drop=True)
say(f"applications {len(a)}")
a["n_pi"] = [len([i for i in x if i is not None and not pd.isna(i)]) for x in a["all_pi_ids"]]
keep = [
    c
    for c in (
        "project_num",
        "agenda",
        "code",
        "srg",
        "fy",
        "cyc",
        "cyc_year",
        "mdate",
        "due",
        "cid",
        "org_ror",
        "n_pi",
        "n_co",
        "n_co_known",
        "n_co_any",
    )
    if c in a.columns
]
a[keep].to_parquet(O / "apps_all.parquet", index=False)

# ---- the team, as in school_rule.py
L = pd.read_parquet(IN / "copi_labels.parquet")
high = {
    (int(i), np.datetime64(d, "D")): bool(k) and x == y
    for i, d, x, y, k in zip(L["copi_id"], L["due"], L["cid_A"], L["cid_B"], L["known_A"], strict=True)
}
linked = set(r.loc[r["cid"] != "", "cid"])
rows, team = [], {}
for t in a.itertuples():
    day = int(np.datetime64(t.mdate, "D").astype(np.int64))
    m0 = su.AWARD_MASK.get(str(t.org_type).strip().upper(), 0) if isinstance(t.org_type, str) else 0
    mem = []
    if t.cid:
        u = (
            (3, su.ALL)
            if t.cid not in SC.multi
            else ((6, m0) if m0 else SC.pi_unit(int(t.pi_id), t.cid, day))
        )
        mem.append((int(t.pi_id), "contact PI", t.cid, u[0], u[1], True, True))
    else:
        mem.append((int(t.pi_id), "contact PI", "", -2, 0, True, True))
    for i in t.all_pi_ids:
        if i is None or pd.isna(i) or int(i) == t.pi_id:
            continue
        c, any_ = ci.inst_at(int(i), np.datetime64(t.due))
        u = SC.pi_unit(int(i), c, day) if c else (-2, 0)
        role = (
            ("institution unknown" if not any_ else "institution not linked")
            if not c
            else (
                "applicant institution not linked" if not t.cid else ("inside" if c == t.cid else "outside")
            )
        )
        mem.append(
            (int(i), role, c, u[0], u[1], bool(any_), high.get((int(i), np.datetime64(t.due, "D")), False))
        )
    team[t.project_num] = mem
    rows += [(t.project_num, *x, x[2] in linked, str(x[0]) in PI_OA) for x in mem]
TM = pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "pi_id",
        "role",
        "cid",
        "st",
        "mk",
        "known",
        "high",
        "on_rosters",
        "has_openalex",
    ],
)
TM.to_parquet(O / "team.parquet", index=False)
say("co-PI appearances by role: " + str(TM["role"].value_counts().to_dict()))
OUTS = set(TM.loc[TM["role"] == "outside", "project_num"])
say(f"applications with an outside co-PI {len(OUTS)}")

# ---- seats at the meeting
cols = [
    "project_num",
    "person",
    "agenda",
    "temp",
    "cid",
    "matched",
    "co20",
    "c_co",
    "c_grant",
    "pi_is_reviewer",
    "c_inst_org",
    "c_inst_canon",
    "untied_A",
    "sim_specter2",
    "rev_ror_rule",
]
Q = P[P["project_num"].isin(OUTS)][[c for c in cols if c in P.columns]].reset_index(drop=True)
Q.to_parquet(O / "seats.parquet", index=False)
say(f"seats of these applications {len(Q)} | standing {int((~Q['temp']).sum())}")
mday = dict(zip(a["project_num"], a["mdate"].values.astype(D64).astype(np.int64), strict=True))
co_mem = {
    pn: [x for x in m if x[1] in ("outside", "inside", "applicant institution not linked") and x[2]]
    for pn, m in team.items()
}
rows = []
X = P[P["project_num"].isin({p for p, m in co_mem.items() if m})]
for pn, person, agenda, temp, cid in zip(
    X["project_num"], X["person"], X["agenda"], X["temp"], X["cid"], strict=True
):
    if not cid:
        continue
    for pid, role, c, st_, mk_, _, _ in co_mem[pn]:
        if c != cid:
            continue
        day = mday[pn]
        rs, rk = SC.rev_unit(agenda, person, cid, day)
        rs2, rk2 = SC.rev_unit_before(person, cid, day)
        rows.append((pn, person, bool(temp), cid, pid, role, st_, mk_, rs, rk, rs2, rk2, cid in SC.multi))
SP = pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "person",
        "temp",
        "cid",
        "pi_id",
        "role",
        "pi_st",
        "pi_mk",
        "st",
        "mk",
        "st_b",
        "mk_b",
        "multi",
    ],
)
for s_, m_, x in (("st", "mk", ""), ("st_b", "mk_b", "_b")):
    k_ = (SP[s_] >= 2) & (SP["pi_st"] >= 2)
    o_ = (SP[m_] & SP["pi_mk"]) > 0
    SP["hi" + x], SP["lo" + x] = ~k_ | o_, k_ & o_
SP.to_parquet(O / "seat_pi.parquet", index=False)
say("seats at a co-PI's institution by role: " + str(SP.groupby(["role", "temp"]).size().to_dict()))

# ---- mail reviewers
rr = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("")
rr = rr[rr["section"] == "MAIL REVIEWER"].copy()
rr["rkey"] = (rr["institution"] + ", " + rr["city"] + ", " + rr["state"]).str.replace(
    r"(, )+$", "", regex=True
)
rr["cid"] = rr["rkey"].map(lambda k: CANON.get("R:" + k, ""))
ml = rr[rr["cid"] != ""][["agenda", "person", "cid"]].drop_duplicates()
o1 = (
    TM[TM["role"] == "outside"][["project_num", "cid"]]
    .drop_duplicates()
    .merge(a[["project_num", "agenda"]], on="project_num")
)
o1.merge(ml, on=["agenda", "cid"])[["project_num", "cid", "person"]].to_parquet(
    O / "mail.parquet", index=False
)

# ---- base rate: the same institutions against the meetings of other sections in the same cycle
mt = r[r["agenda"].isin(set(a["agenda"]))]
info = a.drop_duplicates("agenda").set_index("agenda")[["code", "cyc", "cyc_year"]]
mt = mt.join(info.rename(columns={"code": "code_"}), on="agenda")
mt = mt[mt["cid"] != ""]
irg = pd.read_csv(IN / "section_irg.csv", dtype=str)
grp_ = dict(zip(irg["code"].str.strip(), irg["irg"].fillna("").str.strip(), strict=True))
by_cyc = {}
for (y, c), g in info.groupby(["cyc_year", "cyc"]):
    ag = {x: i for i, x in enumerate(g.index)}
    s = mt[mt["agenda"].isin(ag)]
    dd = s["date"].values.astype(D64).astype(np.int64)
    un = [
        SC.rev_unit(x, p, q, int(d))
        for x, p, q, d in zip(s["agenda"], s["person"], s["cid"], dd, strict=True)
    ]
    f = pd.DataFrame(
        {
            "i": s["agenda"].map(ag).to_numpy(),
            "cid": s["cid"].to_numpy(),
            "temp": s["temp"].to_numpy(bool),
            "st": [u[0] for u in un],
            "mk": [u[1] for u in un],
        }
    )
    codes = g["code"].to_numpy()
    by_cyc[(y, c)] = (
        ag,
        codes,
        np.array([grp_.get(str(x), "") for x in codes]),
        {k: v for k, v in f.groupby("cid")},
    )
rows = []
for t in a.itertuples():
    ag, codes, irgs, tab = by_cyc[(t.cyc_year, t.cyc)]
    me = ag[t.agenda]
    other = codes != t.code
    same = other & (irgs == irgs[me]) & (irgs[me] != "")
    for kind, mem in (
        ("outside co-PI", [x for x in team[t.project_num] if x[1] == "outside"]),
        (
            "applicant institution",
            [x for x in team[t.project_num] if x[1] in ("contact PI", "inside") and x[2]],
        ),
    ):
        if not mem:
            continue
        hit, std = np.zeros(len(codes), int), np.zeros(len(codes), int)
        seen = []
        for _, _, c, st_, mk_, _, _ in mem:
            g = tab.get(c)
            if g is None:
                continue
            ok = ~((g["st"].to_numpy() >= 2) & (st_ >= 2) & ((g["mk"].to_numpy() & mk_) == 0))
            seen.append(g[ok])
        if seen:
            s = pd.concat(seen)
            s = s[~s.index.duplicated()]
            np.add.at(hit, s["i"].to_numpy(), 1)
            np.add.at(std, s.loc[~s["temp"], "i"].to_numpy(), 1)
        rows.append(
            (
                t.project_num,
                kind,
                hit[me],
                std[me],
                int(other.sum()),
                (hit[other] > 0).mean(),
                (std[other] > 0).mean(),
                hit[other].mean(),
                std[other].mean(),
                int(same.sum()),
                (hit[same] > 0).mean() if same.any() else np.nan,
                (std[same] > 0).mean() if same.any() else np.nan,
            )
        )
pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "kind",
        "seats",
        "standing_seats",
        "other_meetings",
        "base_any",
        "base_standing",
        "base_seats",
        "base_standing_seats",
        "same_irg_meetings",
        "irg_any",
        "irg_standing",
    ],
).to_parquet(O / "base_rate.parquet", index=False)
say("base rates written")

# ---- collaborative ties by PI
rev_ids = cc.load_people(a)
w, by_person, by_aid = cc.load_works(rev_ids, set().union(*a["pi_oa"].values))
wdate, wres, wn = w["date"].values, w["research"].values, w["authors_count"].fillna(0).values
empty = np.array([], dtype=int)
gt = GT.groupby(["project_num", "person"])["b"].agg(lambda s: {int(x) for x in s}).to_dict()
Z = Q[Q["co20"] | Q["c_grant"]]
ai_ = a.set_index("project_num")
rows, works_of = [], {}
for pn, person, temp, cid, co20, cg in zip(
    Z["project_num"], Z["person"], Z["temp"], Z["cid"], Z["co20"], Z["c_grant"], strict=True
):
    md = np.datetime64(ai_.at[pn, "mdate"], "D")
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= md - np.timedelta64(3 * 365 + 1, "D")) & (wdate[v] < md)] if len(v) else empty
    v = v[wres[v] & (wn[v] > 0) & (wn[v] <= 20)] if len(v) else empty
    for pid, role, c, *_ in team[pn]:
        if pid not in works_of:
            works_of[pid] = np.unique(
                np.concatenate([by_aid.get(x, empty) for x in PI_OA.get(str(pid), set())] + [empty])
            )
        rows.append(
            (
                pn,
                person,
                bool(temp),
                cid,
                pid,
                role,
                c,
                bool(np.isin(v, works_of[pid]).any()),
                pid in gt.get((pn, person), ()),
                bool(co20),
                bool(cg),
            )
        )
CP = pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "person",
        "temp",
        "cid",
        "pi_id",
        "role",
        "pi_cid",
        "paper",
        "award",
        "co20",
        "c_grant",
    ],
)
CP.to_parquet(O / "collab_by_pi.parquet", index=False)
g = CP.groupby(["project_num", "person"])[["paper", "award", "co20", "c_grant"]].any()
say(
    f"seats with a collaborative tie {len(g)} | papers: stored {int(g['co20'].sum())}, by PI {int(g['paper'].sum())}, differ {int((g['co20'] != g['paper']).sum())} | "
    f"awards: stored {int(g['c_grant'].sum())}, by PI {int(g['award'].sum())}, differ {int((g['c_grant'] != g['award']).sum())}"
)
say("done")
