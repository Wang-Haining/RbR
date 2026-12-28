"""The institutional tie counted by school, as NIH's guidance counts it.

    COPI=B uv run python -I src/school_rule.py                  # everything
    SCHOOL_CHECK=1 COPI=B uv run python -I src/school_rule.py   # school sources on the standing rosters only
    SCHOOL_UNITS=1 COPI=B uv run python -I src/school_rule.py   # stop after the units for the panel-fit run

NIH treats the schools of a multi-school university as separate for the same-institution conflict: a reviewer
in one school can review an application from another (NOT-OD-13-010, II.B.7). Here a person's unit is the
canonical institution (in/canon.json) and, inside a multi-school institution, the school.

Schools. The type of school on an award record (ExPORTER ED_INST_TYPE, out/dept_rule/pi_dept.parquet from
dept_base.py) names the school; types that name none (organized research units, graduate schools,
university-wide, hospitals and the like) are unknown. A reviewer's school is the one named on the roster line
of the meeting, else on another of the reviewer's roster lines at the institution, else the school of the
reviewer's own awards at the institution. A PI's school is that of their own awards at the institution: the
most frequent within three years of the meeting, else the nearest in time; for the contact PI the school of
the application's own award comes first. An institution whose award records carry fewer than two schools is
one unit.

Rules for two people at one institution. `hi`: they share a unit unless both schools are known and differ, so
an unknown school keeps the institution rule. `lo`: they share a unit only when both are resolved and the
schools agree. `inst` is the institution rule.

Reads the set-up of build/strategic_full.py and build/collab_distance.py, out/collab{SFX}/ and
out/dept_rule/pi_dept.parquet; writes out/school_rule/: summary.txt, types.csv, agreement.csv, coverage_*.csv,
ties.parquet (every seat at an institution of the applicant team; read by build/analysis_nih.py with
UNIT=school), new_reviewers.parquet, units.parquet (read by panelfit_nih.py with UNIT=school), rows.parquet,
opportunity.csv, price_rows.parquet. The lookups of schools are in school_units.py."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BUILD = Path(__file__).resolve().parent / "build"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(BUILD)]
from paths import IN, OUT  # noqa: E402
from school_units import ALL, AWARD_MASK, STATUS, Schools, components, name  # noqa: E402

os.environ["USE_SYM"] = "0"
SFX = {"B": "_B", "A": "_A"}.get(os.environ.get("COPI", ""), "")
CHECK = os.environ.get("SCHOOL_CHECK", "") == "1"
OD = OUT / "school_rule"
OD.mkdir(parents=True, exist_ok=True)
OC = OUT / ("collab" + SFX)
log = []


def say(s: str) -> None:
    print(s, flush=True)
    log.append(s)


# ---------------------------------------------------------------- schools
D = pd.read_parquet(OUT / "dept_rule" / "pi_dept.parquet")
tab = D["school"].fillna("(blank)").value_counts().rename("records").to_frame()
tab["school"] = [name(AWARD_MASK.get(k, 0)) for k in tab.index]
tab["pct"] = (100 * tab["records"] / len(D)).round(2)
tab.to_csv(OD / "types.csv")
say(
    f"award records {len(D)} | types of school {len(tab) - 1} | records whose type names a school "
    f"{100 * (tab.loc[tab['school'] != '', 'records'].sum() / len(D)):.1f}% | blank "
    f"{tab['pct'].get('(blank)', 0)}% | a type that names no school "
    f"{100 * tab.loc[(tab['school'] == '') & (tab.index != '(blank)'), 'records'].sum() / len(D):.1f}%"
)
say(
    "types that name no school: "
    + "; ".join(f"{k} {v}%" for k, v in tab.loc[(tab["school"] == "") & (tab["pct"] >= 0.05), "pct"].items())
)
SC = Schools(D)
D, n_sch, MULTI = SC.records, SC.n_schools, SC.multi
say(
    f"canonical institutions with award records {len(n_sch)} | with two or more schools {len(MULTI)} | "
    f"records "
    f"at these {100 * D['cid'].isin(MULTI).mean():.1f}% | records at a multi-school institution that name a "
    f"school {100 * (D.loc[D['cid'].isin(MULTI), 'm'] > 0).mean():.1f}%"
)
award_school, pi_unit = SC.award_school, SC.pi_unit

rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)[["person", "author_id"]]
lk = pd.read_csv(IN / "pi_links_all.csv", dtype=str)
rev = rm.merge(lk, left_on="author_id", right_on="oa_id")[["person", "pi_id"]].drop_duplicates()
rev["pi_id"] = rev["pi_id"].astype(float).astype("int64")
rev_pis = rev.groupby("person")["pi_id"].agg(list).to_dict()

# ---------------------------------------------------------------- rosters
if CHECK:
    import coi_common as cc

    CANON = json.loads((IN / "canon.json").read_text())
    r = cc.load_rosters(cc.load_ror())
    r["rkey"] = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(
        r"(, )+$", "", regex=True
    )
    r["cid"] = r["rkey"].map(lambda k: CANON.get("R:" + k, ""))
else:
    ns = {"__file__": str(BUILD / "strategic_full.py"), "__name__": "setup"}
    exec((BUILD / "strategic_full.py").read_text().split("stand_cnt = ")[0], ns)
    r, a, P, tgt, ai, ci = ns["r"], ns["a"], ns["P"], ns["tgt"], ns["ai"], ns["ci"]
SC.set_rosters(r, rev_pis)
RM, RM_ANY, rev_award, rev_unit = SC.rm, SC.rm_any, SC.rev_award, SC.rev_unit


def cover(df: pd.DataFrame, label: str) -> None:
    t = df["st"].map(STATUS).value_counts().rename("n").to_frame()
    t["pct"] = (100 * t["n"] / len(df)).round(1)
    t.to_csv(OD / f"coverage_{label.replace(' ', '_').replace(',', '')}.csv")
    res = (df["st"] >= 2).mean()
    multi = df["cid"].isin(MULTI)
    say(
        f"\n{label}: n {len(df)} | unit resolved {100 * res:.1f}% | at a multi-school institution "
        f"{100 * multi.mean():.1f}%, of these with a school {100 * (df.loc[multi, 'st'] >= 2).mean():.1f}%\n"
        + t.to_string()
    )


# ---------------------------------------------------------------- 1. the standing rosters: sources, agreement
seats = r[~r["temp"]].copy() if CHECK else r[~r["temp"] & r["agenda"].isin(set(a["agenda"]))].copy()
seats["day"] = seats["date"].values.astype("datetime64[D]").astype(np.int64)
res = [
    rev_unit(g, p, c, d)
    for g, p, c, d in zip(seats["agenda"], seats["person"], seats["cid"], seats["day"], strict=False)
]
seats["st"], seats["mask"] = [x[0] for x in res], [x[1] for x in res]
cover(seats, "standing seats")
aw = [
    rev_award(p, c, d) if c in MULTI else (9, 0)
    for p, c, d in zip(seats["person"], seats["cid"], seats["day"], strict=False)
]
seats["aw_st"], seats["aw"] = [x[0] for x in aw], [x[1] for x in aw]
seats["ro"] = [
    RM.get((g, p), 0) or RM_ANY.get((p, c), 0)
    for g, p, c in zip(seats["agenda"], seats["person"], seats["cid"], strict=False)
]
mu = seats[seats["cid"].isin(MULTI)]
both = mu[(mu["ro"] > 0) & (mu["aw"] > 0)].copy()
both["agree"] = (both["ro"].values & both["aw"].values) > 0
both["roster"] = both["ro"].map(name)
ag = both.groupby("roster").agg(
    seats=("agree", "size"), people=("person", "nunique"), agree_pct=("agree", lambda s: 100 * s.mean())
)
ag = ag.sort_values("seats", ascending=False).round(1)
ag.to_csv(OD / "agreement.csv")
bp = both.groupby("person")["agree"].mean()
say(
    f"\nseats at a multi-school institution {len(mu)} | school on the roster "
    f"{100 * (mu['ro'] > 0).mean():.1f}% | school from own awards {100 * (mu['aw'] > 0).mean():.1f}% | "
    f"either "
    f"{100 * ((mu['ro'] > 0) | (mu['aw'] > 0)).mean():.1f}% | both {len(both)}\n"
    f"roster and awards name the same school: {100 * both['agree'].mean():.1f}% of {len(both)} seats; "
    f"{100 * (bp >= 0.5).mean():.1f}% of {len(bp)} reviewers\n" + ag.head(16).to_string()
)
dis = both[~both["agree"]]
dd = (dis["ro"].map(name) + " | awards " + dis["aw"].map(name)).value_counts().head(12)
say("most frequent disagreements (roster | awards)\n" + dd.to_string())
if CHECK:
    (OD / "summary_check.txt").write_text("\n".join(log) + "\n")
    sys.exit(0)

# ---------------------------------------------------------------- 2. the applicant team
mday = dict(zip(ai.index, ai["mdate"].values.astype("datetime64[D]").astype(np.int64), strict=False))
team, trows = {}, []
for t in a.itertuples():
    day = mday.get(t.project_num)
    if day is None:
        continue
    mem = []
    if t.cid:
        m0 = AWARD_MASK.get(str(t.org_type).strip().upper(), 0) if isinstance(t.org_type, str) else 0
        u = (3, ALL) if t.cid not in MULTI else ((6, m0) if m0 else pi_unit(int(t.pi_id), t.cid, day))
        mem.append((t.cid, u[0], u[1], "contact PI"))
    for i in t.all_pi_ids:
        if i is None or pd.isna(i) or int(i) == t.pi_id:
            continue
        c = ci.inst_at(int(i), np.datetime64(t.due))[0]
        if c:
            u = pi_unit(int(i), c, day)
            mem.append(
                (c, u[0], u[1], "co-PI, applicant institution" if c == t.cid else "co-PI, other institution")
            )
    team[t.project_num] = mem
    trows += [(t.project_num, *x) for x in mem]
T = pd.DataFrame(trows, columns=["project_num", "cid", "st", "mask", "role"])
pc = pd.read_parquet(IN / f"app_inst{SFX}.parquet", columns=["project_num", "pi_cids"])
pc = {k: {c for c in v if c} for k, v in zip(pc["project_num"], pc["pi_cids"], strict=False)}
say(
    f"institutions of the applicant team against in/app_inst{SFX}.parquet: missing here "
    f"{sum(len(pc.get(k, set()) - {m[0] for m in v}) for k, v in team.items())}, only here "
    f"{sum(len({m[0] for m in v} - pc.get(k, set())) for k, v in team.items())}"
)
for role, X in T.groupby("role"):
    cover(X, role)
x = T[(T["role"] == "co-PI, applicant institution") & T["cid"].isin(MULTI)].merge(
    T[T["role"] == "contact PI"][["project_num", "st", "mask"]], on="project_num", suffixes=("", "_c")
)
kn = x[(x["st"] >= 2) & (x["st_c"] >= 2)]
say(
    f"\nco-PIs at the applicant institution (multi-school) {len(x)} | both schools known {len(kn)} | in "
    f"another "
    f"school than the contact PI {int(((kn['mask'].values & kn['mask_c'].values) == 0).sum())} "
    f"({100 * ((kn['mask'].values & kn['mask_c'].values) == 0).mean():.1f}%)"
)

# ---------------------------------------------------------------- 3. the ties of today's rule
P["collab"] = P["co20"] | P["c_grant"]
Pst = P[~P["temp"]].copy()
pairs = []
for pn, X in P.groupby("project_num", sort=False):
    mem, day = team.get(pn), mday.get(pn)
    if not mem or day is None:
        continue
    cids = {m[0] for m in mem}
    for person, rc, agenda in zip(X["person"].values, X["cid"].values, X["agenda"].values, strict=False):
        if not rc or rc not in cids:
            continue
        rs, rmk = rev_unit(agenda, person, rc, day)
        here = [m for m in mem if m[0] == rc]
        same = [rs >= 2 and m[1] >= 2 and (rmk & m[2]) > 0 for m in here]
        diff = [rs >= 2 and m[1] >= 2 and (rmk & m[2]) == 0 for m in here]
        con = [m[3] == "contact PI" for m in here]
        pairs.append(
            (
                pn, person, rc, mem[0][0] == rc and mem[0][3] == "contact PI", rc in MULTI, rs,
                any(m[1] >= 2 for m in here), not all(diff), any(same),
                (not all(d for d, c in zip(diff, con, strict=False) if c)) if any(con) else False,
            )
        )  # fmt: skip
K = pd.DataFrame(
    pairs,
    columns=[
        "project_num",
        "person",
        "cid",
        "applicant_inst",
        "multi",
        "rs",
        "member_known",
        "hi",
        "lo",
        "hi_contact",
    ],
)
K = K.merge(
    P[["project_num", "person", "temp", "collab", "pi_is_reviewer", "c_inst_org", "sim_specter2"]],
    on=["project_num", "person"],
)
K["known"] = (K["rs"] >= 2) & K["member_known"]
K["only_inst"] = ~K["collab"] & ~K["pi_is_reviewer"]
K["where"] = np.where(K["applicant_inst"], "applicant institution", "co-PI institution")
K.to_parquet(OD / "ties.parquet", index=False)  # every seat; the tables below are standing reviewers
say(
    f"\nseats at an institution of the applicant team: standing {int((~K['temp']).sum())}, temporary "
    f"{int(K['temp'].sum())}, of the temporary ones not tied by school {int((K['temp'] & ~K['hi']).sum())}"
)
K = K[~K["temp"]].drop(columns="temp")


def tie_table(X: pd.DataFrame, label: str) -> None:
    g = X.groupby("where")
    t = g.agg(
        pairs=("hi", "size"), one_unit=("multi", lambda s: int((~s).sum())), both_known=("known", "sum"),
        tie_hi=("hi", "sum"),
        tie_lo=("lo", "sum"),
    )  # fmt: skip
    t.loc["all"] = t.sum()
    t["known_pct"] = 100 * t["both_known"] / t["pairs"]
    t["hi_pct"] = 100 * t["tie_hi"] / t["pairs"]
    t["lo_pct"] = 100 * t["tie_lo"] / t["pairs"]
    t["lo_pct_of_known"] = 100 * t["tie_lo"] / t["both_known"]
    t.round(1).to_csv(OD / f"ties_{label.replace(' ', '_').replace(',', '')}.csv")
    say(f"\nstanding reviewers at an institution of the applicant team, {label}\n" + t.round(1).to_string())


tie_table(K, "all pairs")
tie_table(K[K["only_inst"]], "tied by the institution alone")
tie_table(K[K["only_inst"] & K["sim_specter2"].notna()], "tied by the institution alone, with a fit score")
# applications where a standing reviewer is recused for the institution alone
oth = Pst[Pst["c_inst_org"] & ~Pst["collab"] & ~Pst["pi_is_reviewer"]].merge(
    K[["project_num", "person"]].assign(k=True), on=["project_num", "person"], how="left"
)
oth = set(
    oth.loc[oth["k"].isna(), "project_num"]
)  # tied through the organization identifier, no canonical match
for lab, X in [
    ("all standing reviewers", K[K["only_inst"]]),
    ("with a fit score", K[K["only_inst"] & K["sim_specter2"].notna()]),
]:
    n0 = set(X["project_num"]) | oth
    say(
        f"applications with a standing reviewer recused for the institution alone ({lab}): today {len(n0)} | "
        f"hi {len(set(X.loc[X['hi'], 'project_num']) | oth)} | "
        f"lo {len(set(X.loc[X['lo'], 'project_num']) | oth)} | contact PI's school alone, hi "
        f"{len(set(X.loc[X['hi_contact'] | ~X['applicant_inst'] & X['hi'], 'project_num']) | oth)}"
    )
say(f"applications tied through the organization identifier without a canonical match: {len(oth)}")

# ---------------------------------------------------------------- 4. reviewers the school rule frees
ap_code, ap_due, ap_ag = ai["code"].to_dict(), ai["due"].to_dict(), ai["agenda"].to_dict()
cred_pool, focal_lf = ns["cred_pool"], ns["focal_lf"]


def cands_at(pn: str, cid: str) -> np.ndarray:
    """PI ids that count as candidate team members at an institution, as reachable() of the set-up."""
    v = cred_pool.get((cid, ap_code[pn]))
    if v is None:
        return np.array([], dtype=np.int64)
    due = np.datetime64(ap_due[pn])
    m = (v[0] < due) & (v[0] >= due - np.timedelta64(5 * 365, "D"))
    own = {int(i) for i in ai.at[pn, "all_pi_ids"] if i is not None and not pd.isna(i)}
    focal = focal_lf.get(ap_ag[pn], set())
    return np.unique(
        [int(p) for p, lf in zip(v[1][m], v[2][m], strict=False) if int(p) not in own and lf not in focal]
    )


def school_flags(rs: int, rmk: int, cand: np.ndarray, cid: str, day: int) -> tuple:
    """(lo, hi) masks over candidates of a reviewer's institution."""
    n = len(cand)
    if cid not in MULTI:
        return np.ones(n, bool), np.ones(n, bool)
    cu = [pi_unit(int(c), cid, day) for c in cand]
    known = np.array([u[0] >= 2 for u in cu], dtype=bool)
    hit = np.array([(u[1] & rmk) > 0 for u in cu], dtype=bool)
    if rs < 2:
        return np.zeros(n, bool), np.ones(n, bool)
    return known & hit, ~known | hit


F = K[K["only_inst"] & ~K["hi"] & K["sim_specter2"].notna()].copy()
rows = []
for t in F.itertuples():
    day = mday[t.project_num]
    rs, rmk = rev_unit(ap_ag[t.project_num], t.person, t.cid, day)
    cand = cands_at(t.project_num, t.cid)
    lo, hi = school_flags(rs, rmk, cand, t.cid, day)
    rows.append((len(cand), bool(lo.any()), bool(hi.any())))
F["n_cand"], F["cand_lo"], F["cand_hi"] = [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows]
F["target_sim"] = F["project_num"].map(tgt["sim_specter2"])
F["above"] = F["target_sim"].notna() & (F["sim_specter2"] > F["target_sim"])
F.to_parquet(OD / "new_reviewers.parquet", index=False)
top = F[F["above"]].sort_values("sim_specter2", ascending=False).drop_duplicates("project_num")
say(
    f"\nreviewers recused today for the institution alone whom the school rule (hi) frees: {len(F)} in "
    f"{F['project_num'].nunique()} applications ({int(F['applicant_inst'].sum())} at the applicant "
    f"institution) | with a candidate in their school: lo {100 * F['cand_lo'].mean():.1f}%, "
    f"hi {100 * F['cand_hi'].mean():.1f}% | "
    f"applications where one of them fits better than today's highest-fit reviewer: {len(top)} of {len(tgt)} "
    f"({100 * len(top) / len(tgt):.2f}%), of these with a candidate: lo {100 * top['cand_lo'].mean():.1f}%, "
    f"hi {100 * top['cand_hi'].mean():.1f}%"
)

# ---------------------------------------------------------------- 5. units for the panel-fit run
# One row per pair of the split-score index: the unit, whether the school rule (hi) ties the reviewer to the
# applicant team, and whether the unit has a candidate. A reviewer of unknown school at a multi-school
# institution is a unit of their own that any candidate of the institution can tie.
IX = pd.read_parquet(
    OUT / ("split" + SFX) / "index.parquet", columns=["project_num", "person", "kind", "cid"]
)
urows, n_chk, n_bad = [], 0, 0
C0 = pd.read_parquet(OC / "candidates.parquet", columns=["project_num", "cid", "cand"])
have = dict(zip(zip(C0["project_num"], C0["cid"], strict=False), C0["cand"].map(len) > 0, strict=False))
for pn, X in IX.groupby("project_num", sort=False):
    day, agenda = mday[pn], ap_ag[pn]
    here = {}
    for m in team.get(pn, []):
        here.setdefault(m[0], []).append(m)
    info = {
        (p, c): rev_unit(agenda, p, c, day) for p, c in set(zip(X["person"], X["cid"], strict=False)) if c
    }
    comp = {}
    for c in {c for _, c in info if c in MULTI}:
        comp[c] = components({u[1] for (_, c2), u in info.items() if c2 == c and u[0] >= 2})
    cc = {}
    for person, kd, cid in zip(X["person"].values, X["kind"].values, X["cid"].values, strict=False):
        if not cid:
            urows.append((pn, person, kd, "", False, False))
            continue
        rs, rmk = info[(person, cid)]
        if cid not in MULTI:
            uid, um = cid, ALL
        elif rs >= 2:
            um = next(g for g in comp[cid] if g & rmk)
            uid = f"{cid}|{name(um)}"
        else:
            uid, um = f"{cid}|?{person}", 0
        tie = any(not (rs >= 2 and m[1] >= 2 and (rmk & m[2]) == 0) for m in here.get(cid, []))
        if cid not in cc:
            cc[cid] = cands_at(pn, cid)
            if (pn, cid) in have:
                n_chk += 1
                n_bad += have[(pn, cid)] != (len(cc[cid]) > 0)
        urows.append((pn, person, kd, uid, tie, bool(school_flags(rs, um, cc[cid], cid, day)[1].any())))
U = pd.DataFrame(urows, columns=["project_num", "person", "kind", "uid", "tie", "cand"])
U.to_parquet(OD / "units.parquet", index=False)
mt = U[(U["kind"] == "meet") & (U["uid"] != "")]
n_units = mt.groupby(["project_num", mt["uid"].str.split("|").str[0]])["uid"].nunique()
say(
    f"\nunits for the panel-fit run: pairs {len(U)} | at the meeting on a canonical institution {len(mt)} | "
    f"units per application and institution above one: {100 * (n_units > 1).mean():.2f}% "
    f"| unit with a candidate {100 * mt['cand'].mean():.1f}% | candidate lists checked against "
    f"out/collab{SFX}/candidates.parquet: {n_chk} institutions of applications, {int(n_bad)} differ"
)
if os.environ.get("SCHOOL_UNITS", "") == "1":
    (OD / "summary_units.txt").write_text("\n".join(log) + "\n")
    sys.exit(0)

# ---------------------------------------------------------------- 6. opportunity under the rules
dn = {"__file__": str(BUILD / "collab_distance.py"), "__name__": "setup"}
exec((BUILD / "collab_distance.py").read_text().split("A = pd.read_parquet(OC")[0], dn)
dist, own_side, linked, rev_aids, EMPTY = (dn[k] for k in ["dist", "own_side", "linked", "rev_aids", "EMPTY"])
A = pd.read_parquet(OC / "apps.parquet").set_index("project_num")
C = pd.read_parquet(OC / "candidates.parquet")
RULES = ["inst", "lo", "hi"]
MEAS = ["any", "d1", "d2"]
flags = np.zeros((len(C), len(RULES) * len(MEAS)), dtype=bool)
meta = np.zeros(
    (len(C), 4), dtype=np.int64
)  # reviewer status, candidates, with a school, reviewers leaving (hi)
own_cache = {}
for i, (pn, person, cid, cand) in enumerate(
    zip(C["project_num"].values, C["person"].values, C["cid"].values, C["cand"].values, strict=False)
):
    if pn not in own_cache:
        ap = A.loc[pn]
        due = np.datetime64(ap["due"], "D")
        own = [int(p) for p in ap["own"]]
        own_cache[pn] = (due, any(p in linked for p in own), *own_side(own, due))
    due, app_l, own_ids, own_nb = own_cache[pn]
    day = mday[pn]
    rs, rmk = rev_unit(ap_ag[pn], person, cid, day)
    n = len(cand)
    meta[i, :2] = rs, n
    if not n:
        continue
    cand = np.asarray([int(c) for c in cand])
    lo, hi = school_flags(rs, rmk, cand, cid, day)
    meta[i, 2] = sum(pi_unit(int(c), cid, day)[0] >= 2 for c in cand)
    masks = [np.ones(n, dtype=bool), lo, hi]
    d1, d2 = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if app_l:
        block = rev_aids.get(person, EMPTY)
        for j, c in enumerate(cand):
            if int(c) in linked:
                d1[j], d2[j], _ = dist(own_ids, own_nb, int(c), due, block)
    flags[i] = [(m & x).any() for x in (np.ones(n, dtype=bool), d1, d2) for m in masks]
    if i % 100000 == 0:
        print("rows", i, flush=True)
cols = [f"{x}_{m}" for x in MEAS for m in RULES]
for j, k in enumerate(cols):
    C[k] = flags[:, j]
for j, k in enumerate(["st", "n_cand", "n_cand_school"]):
    C[k] = meta[:, j]
C = C.drop(columns=["cand"]).merge(A[["fy", "code"]], left_on="project_num", right_index=True)
C["multi"] = C["cid"].isin(MULTI)
C.to_parquet(OD / "rows.parquet", index=False)
cover(C[C["target"]], "highest-fit reviewers")
cover(C[~C["target"]], "other standing reviewers with no fixed tie")
for label, X in [("highest-fit reviewers", C[C["target"]]), ("all rows", C)]:
    tot = X.loc[X["multi"], ["n_cand", "n_cand_school"]].sum()
    say(
        f"candidate appearances at multi-school institutions, {label}: {int(tot['n_cand'])} | with a school "
        f"{100 * tot['n_cand_school'] / max(tot['n_cand'], 1):.1f}%"
    )
rng = np.random.default_rng(42)


def boot(X: pd.DataFrame, cs: list) -> pd.DataFrame:
    """Mean of each column over applications, with study-section bootstrap intervals (500 draws)."""
    s = X.groupby("code")[cs].sum().values
    n = X.groupby("code").size().values
    draws = rng.integers(0, len(n), size=(500, len(n)))
    b = 100 * s[draws].sum(1) / n[draws].sum(1)[:, None]
    out = pd.DataFrame({"pct": 100 * s.sum(0) / n.sum()}, index=cs)
    out["lo95"], out["hi95"] = np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
    out["n"] = n.sum()
    return out


def two(X: pd.DataFrame, label: str) -> pd.DataFrame:
    Tg = boot(X[X["target"]], cols)
    R = boot(X[~X["target"]].groupby("project_num")[cols].mean().join(A["code"]), cols)
    out = Tg.add_prefix("target_").join(R.add_prefix("random_"))
    out.insert(0, "sample", label)
    return out


res = pd.concat(
    [
        two(C, "all applications"),
        two(C[C["st"] >= 2], "reviewer's unit resolved"),
        two(C[C["multi"] & (C["st"] >= 2)], "reviewer at a multi-school institution, school known"),
    ]
)
res.round(2).to_csv(OD / "opportunity.csv")
say(
    "\nshare of applications with a candidate, by rule (inst, lo, hi) and measure\n"
    + res.round(2).to_string()
)
# the highest-fit reviewer under the school rule (hi): a freed reviewer who fits better takes the place
Tg = C[C["target"]].set_index("project_num")
opp = Tg["any_hi"].copy()
opp.loc[top["project_num"].values] = top["cand_hi"].values
say(
    f"\nopportunity with the highest-fit reviewer of the school rule (hi): {100 * opp.mean():.2f}% of "
    f"{len(opp)} applications (institution rule {100 * Tg['any_inst'].mean():.2f}%; hi with today's "
    f"highest-fit reviewer "
    f"{100 * Tg['any_hi'].mean():.2f}%)"
)

# ---------------------------------------------------------------- 7. who leaves with the highest-fit reviewer
by_pc = {k: list(zip(v["person"], v["agenda"], strict=False)) for k, v in Pst.groupby(["project_num", "cid"])}
rows = []
for pn, t in tgt.iterrows():
    if not t["cid"]:
        rows.append((pn, 0, 0, 0))
        continue
    day = mday[pn]
    ts, tm = rev_unit(ap_ag[pn], t["person"], t["cid"], day)
    oth_ = [rev_unit(g, p, t["cid"], day) for p, g in by_pc.get((pn, t["cid"]), []) if p != t["person"]]
    hi = sum(not (ts >= 2 and o[0] >= 2 and (o[1] & tm) == 0) for o in oth_)
    lo = sum(ts >= 2 and o[0] >= 2 and (o[1] & tm) > 0 for o in oth_)
    rows.append((pn, len(oth_), hi, lo))
Q = pd.DataFrame(rows, columns=["project_num", "extra_inst", "extra_hi", "extra_lo"])
Q.to_parquet(OD / "price_rows.parquet", index=False)
say(
    f"\nother standing reviewers who leave with the highest-fit reviewer: institution rule "
    f"{int(Q['extra_inst'].sum())} "
    f"in {int((Q['extra_inst'] > 0).sum())} applications ({100 * (Q['extra_inst'] > 0).mean():.2f}%) | hi "
    f"{int(Q['extra_hi'].sum())} in {int((Q['extra_hi'] > 0).sum())} | lo {int(Q['extra_lo'].sum())} in "
    f"{int((Q['extra_lo'] > 0).sum())}"
)
(OD / "summary.txt").write_text("\n".join(log) + "\n")
