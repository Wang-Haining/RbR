"""The comparable sets S of protocol v1.0, from stored tables: the stored 150 most similar scientists per application, the stored floor, the award records and
the ExPORTER files on disk. No similarity is recomputed; no roster and no review outcome is read.

    UNDATED=strict|asis   strict: an award record without a notice date counts as before the due date only if its fiscal year ended before the due date
    OUT=<folder under base.T>                default freeze_try (a trial); the freeze itself writes to freeze

    uv run python -I build_S.py   -> OUT/S.parquet (person keys and application numbers; not distributed), OUT/S_summary.json (counts and hashes only)"""
import glob, hashlib, json, os, sys, zipfile
import numpy as np, pandas as pd, duckdb
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import E, E_ROWS, EXPORTER, EXPORTER_ADDED, F, T, W, school_rows
sys.path.insert(0, f"{F}/src")
import school_units as su
UNDATED = os.environ.get("UNDATED", "asis")
assert UNDATED in ("strict", "asis")
assert school_rows() == E_ROWS, "not the school table of the paper"
OUT = f"{T}/{os.environ.get('OUT', 'freeze_try')}"
os.makedirs(OUT, exist_ok=True)
BROAD = ["R01", "R37", "RF1", "R35", "RM1", "RL1", "R21", "R33", "R61", "R03", "R15", "R16", "R34", "R56", "R18", "RC1", "RC2", "RC4"]   # the 18 codes of the protocol
CORE = ["R01", "R37"]
KS, KMAX, KCORE = (1, 3, 5, 10, 20, 50), 50, 10
print(f"UNDATED={UNDATED} OUT={OUT}", flush=True)

# ---------------------------------------------------------------- award records, with the exact flag "no notice date" from the files
A = pd.read_parquet(f"{T}/tab/awards.parquet")
A["cid"] = A["cid"].fillna("")
CANON = json.load(open(f"{W}/in/canon.json"))
ALIAS = dict(A.loc[A.alias, ["akey", "cid"]].drop_duplicates().itertuples(index=False))
assert len(ALIAS) == 4 and len(set(ALIAS.values())) == 4
def contact(s):
    parts = [p.strip() for p in str(s).split(";") if p.strip()]
    hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
    return hit[0].split()[0] if hit else ""
WANT = {"ACTIVITY", "APPLICATION_TYPE", "AWARD_NOTICE_DATE", "ED_INST_TYPE", "FY", "ORG_NAME", "ORG_STATE", "PI_IDS", "SUBPROJECT_ID"}
FILES = sorted(glob.glob(f"{EXPORTER}/projects_*.zip") + glob.glob(f"{EXPORTER_ADDED}/projects_*.zip"), key=lambda f: f.split("/")[-1])
rows = []
for f in FILES:
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c.upper() in WANT, dtype=str, encoding="latin-1")
    d.columns = [c.upper() for c in d.columns]
    d = d[d["SUBPROJECT_ID"].isna()].copy()
    d["pi_id"] = pd.to_numeric(d["PI_IDS"].map(contact), errors="coerce")
    d = d.dropna(subset=["pi_id"])
    d["fy"] = d["FY"].astype(int)
    nd = pd.to_datetime(d["AWARD_NOTICE_DATE"], errors="coerce")
    lo = pd.to_datetime((d["fy"] - 1).astype(str) + "-10-01")
    key = (d["ORG_NAME"].fillna("") + ", " + d["ORG_STATE"].fillna("")).str.strip(", ")
    rows.append(pd.DataFrame({"pi_id": d["pi_id"].astype("int64").values, "fy": d["fy"].values, "when": nd.fillna(lo).values.astype("datetime64[ns]"), "undated": nd.isna().values,
        "first_day": (nd.notna() & (nd == lo)).values, "activity": d["ACTIVITY"].fillna("").str.strip().values, "akey": key.values,
        "school": d["ED_INST_TYPE"].str.strip().str.upper().values, "file": f.split("/")[-1]}))
X = pd.concat(rows, ignore_index=True)
ax = A[A.src == "x"].reset_index(drop=True)
same = len(X) == len(ax) and bool((X.pi_id.values == ax.pi_id.values).all() and (X.fy.values == ax.fy.values).all() and (X.when.values == ax["when"].values).all()
                                   and (X.activity.values == ax.activity.values).all() and (X.akey.values == ax.akey.values).all())
print("gate: the ExPORTER records read again equal those of the award table row for row:", same, "| records", len(X), "| without a notice date", int(X.undated.sum()),
      f"({X.undated.mean():.4f}) | with a notice date on the first day of the fiscal year", int(X.first_day.sum()), flush=True)
assert same
po = pd.read_parquet(f"{W}/in/pi_org.parquet", columns=["notice"])
p_und = pd.to_datetime(po["notice"], errors="coerce").isna().values
assert len(po) == int((A.src == "p").sum())
print("RePORTER table: records", len(po), "| without a notice date", int(p_und.sum()))
A["undated"] = False
A.loc[A.src == "x", "undated"] = X.undated.values
A.loc[A.src == "p", "undated"] = p_und
A["w"] = A["when"].values.astype("datetime64[D]")
assert int((A.comp & A.activity.eq("RL2")).sum()) == 0

con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='40GB'")
con.register("Adf", A[["pi_id", "w", "fy", "activity", "comp", "akey", "cid", "undated"]])
con.execute("CREATE TABLE A AS SELECT pi_id, CAST(w AS DATE) w, CAST(fy AS INTEGER) fy, activity, comp, akey, cid, undated FROM Adf")
con.execute(f"CREATE TABLE C AS SELECT CAST(due AS DATE) due, pi_id, coalesce(cid, '') cid0, core core0, st st0, mk mk0 FROM read_parquet('{T}/tab/cands.parquet')")
# every record in a candidate row's window; risky = no notice date and its fiscal year ends after the due date
con.execute("""CREATE TABLE J AS SELECT C.due, C.pi_id, A.w, A.akey, A.cid, A.activity, A.comp, (A.undated AND make_date(A.fy, 10, 1) > C.due) risky
               FROM C JOIN A USING (pi_id) WHERE A.w < C.due AND A.w >= C.due - 1825""")
broad, core = ", ".join(f"'{x}'" for x in BROAD), ", ".join(f"'{x}'" for x in CORE)
con.execute(f"""CREATE TABLE E AS SELECT due, pi_id,
      max((comp AND activity IN ({broad}) AND NOT risky)::INT) broad_alt, max((comp AND activity IN ({core}) AND NOT risky)::INT) core_alt,
      max((comp AND activity IN ({broad}))::INT) broad_now, max((comp AND activity IN ({core}))::INT) core_now FROM J GROUP BY 1, 2""")
con.execute("""CREATE TABLE P AS
  WITH r AS (SELECT *, rank() OVER (PARTITION BY due, pi_id ORDER BY w DESC) k FROM J),
       top AS (SELECT due, pi_id, bool_or(risky) any_risky FROM r WHERE k = 1 GROUP BY 1, 2),
       now_ AS (SELECT due, pi_id, cid, row_number() OVER (PARTITION BY due, pi_id ORDER BY (cid <> '') DESC, akey, cid) n FROM r WHERE k = 1),
       s AS (SELECT *, rank() OVER (PARTITION BY due, pi_id ORDER BY w DESC) k2 FROM J WHERE NOT risky),
       alt AS (SELECT due, pi_id, cid, row_number() OVER (PARTITION BY due, pi_id ORDER BY (cid <> '') DESC, akey, cid) n FROM s WHERE k2 = 1)
  SELECT top.due, top.pi_id, top.any_risky, now_.cid cid_now, alt.cid cid_alt, (alt.cid IS NULL) no_alt
  FROM top JOIN now_ ON now_.due = top.due AND now_.pi_id = top.pi_id AND now_.n = 1 LEFT JOIN alt ON alt.due = top.due AND alt.pi_id = top.pi_id AND alt.n = 1""")
R = con.execute("""SELECT C.*, P.any_risky, P.cid_now, coalesce(P.cid_alt, '') cid_alt, P.no_alt, E.broad_alt, E.core_alt, E.broad_now, E.core_now
                   FROM C JOIN P USING (due, pi_id) JOIN E USING (due, pi_id)""").df()
assert len(R) == con.execute("SELECT count(*) FROM C").fetchone()[0]
ok_now = bool((R.broad_now == 1).all() and (R.core_now == R.core0).all() and (R.cid_now == R.cid0).all())
print("gate: eligibility, R01/R37 flag and placement of every candidate row are reproduced from the award records:", ok_now, "| candidate rows", len(R),
      "| not reproduced: eligibility", int((R.broad_now != 1).sum()), "R01/R37 flag", int((R.core_now != R.core0).sum()), "placement", int((R.cid_now != R.cid0).sum()), flush=True)
assert ok_now
R["dday"] = pd.to_datetime(R.due).values.astype("datetime64[D]").astype(np.int64)
R["cid1"] = np.where(R.any_risky & ~R.no_alt, R.cid_alt, np.where(R.any_risky & R.no_alt, "", R.cid0))
print(f"candidate rows placed by an undated record whose fiscal year ends after the due date: {int(R.any_risky.sum())} | eligible only through such records: all codes {int((R.broad_alt == 0).sum())},"
      f" R01/R37 {int(((R.core0 == 1) & (R.core_alt == 0)).sum())} | institution would differ {int((R.cid1 != R.cid0).sum())}")

# ---------------------------------------------------------------- schools
PD = pd.read_parquet(E)
PD["cid"] = PD["cid"].fillna("")
XS = X[X.file.isin({f.split("/")[-1] for f in glob.glob(f"{EXPORTER}/projects_*.zip")})].reset_index(drop=True)   # the files of the study's school table
XS["cid"] = XS["akey"].map(lambda k: CANON.get("A:" + k, "") or ALIAS.get(k, ""))      # the names read as listed institutions are those of the award table
same = len(XS) == len(PD) and bool((XS.pi_id.values == PD.pi_id.values).all() and (XS.fy.values == PD.fy.values).all() and (XS.cid.values == PD.cid.values).all()
                                   and (XS["when"].values == PD["when"].values).all() and (XS.school.fillna("~").values == PD.school.fillna("~").values).all())
print("gate: the school table equals the same files read here with the names of the award table, row for row:", same, "| records", len(XS), flush=True)
assert same
PD["undated"] = XS.undated.values          # the flag "no notice date" of each record, by position (the rows are the same records in the same order)
def index(D):
    D = D[D["cid"] != ""].copy()
    D["m"] = D["school"].map(su.AWARD_MASK).fillna(0).astype(np.int64)
    D["day"] = D["when"].values.astype("datetime64[D]").astype(np.int64)
    D["fyend"] = pd.to_datetime(D.fy.astype(str) + "-10-01").values.astype("datetime64[D]").astype(np.int64)
    return {k: (v["day"].values, v["m"].values, v["undated"].values, v["fyend"].values) for k, v in D.groupby(["pi_id", "cid"])}
IDX_, MULTI = index(PD), su.Schools(pd.read_parquet(E)).multi
print("institutions split by school:", len(MULTI), flush=True)
def school(IDX, multi, pi, cid, due_day, strict):
    """award_before of the main analysis (pi_before for an institution with one unit); strict leaves out undated records whose fiscal year ends after the due date"""
    if not cid:
        return -2, 0
    if cid not in multi:
        return 3, su.ALL
    v = IDX.get((pi, cid)); day = due_day - 1
    if v is None:
        return 0, 0
    use = v[0] <= day
    if strict:
        use = use & ~(v[2] & (v[3] > due_day))
    if not use.any():
        return 0, 0
    ok = use & (v[1] > 0)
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

# ---------------------------------------------------------------- the lists
rd = lambda p: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{T}/simf/{p}-*.parquet"))], ignore_index=True)
TOP, APS = rd("top"), rd("apps")
TOP = TOP[TOP.measure == "mq"]
AP = pd.read_parquet(f"{T}/tab/apps.parquet").merge(APS, on="project_num", how="left")
FINP = set(pd.read_parquet(f"{T}/diag/final_apps.parquet").project_num)      # the sample (cluster/dcheck2.py and cluster/diagf.py)
FIN = AP[AP.project_num.isin(FINP)].drop_duplicates("project_num").sort_values("project_num").reset_index(drop=True)
assert len(FIN) == len(FINP) == 3274
BLAB, YLAB = ["5-9", "10-19", "20-49", "50-300"], ["2013-16", "2017-19", "2020-22", "2023-25"]
FIN["band"] = pd.cut(FIN.n_q, [4, 9, 19, 49, 300], labels=BLAB).astype(str)
FIN["yrg"] = pd.cut(pd.to_datetime(FIN.due).dt.year, [2012, 2016, 2019, 2022, 2026], labels=YLAB).astype(str)
FC = pd.read_csv(f"{T}/diag/floor_cells_mq.csv", float_precision="round_trip")
F75 = FC[FC.percentile == 75]
assert len(F75) == 16
FL = {(b, y): float(v) for b, y, v in F75[["band", "years", "value"]].itertuples(index=False)}
FIN["floor"] = [FL[(b, y)] for b, y in zip(FIN.band, FIN.yrg)]
t = TOP.merge(FIN[["project_num", "dday", "app_cid", "floor"]], on="project_num").merge(
    R[["dday", "pi_id", "cid0", "st0", "mk0", "core0", "any_risky", "cid1", "broad_alt", "core_alt"]], on=["dday", "pi_id"], how="left")
assert t.cid0.notna().all()
t = t.sort_values(["project_num", "rank"]).reset_index(drop=True)
strict = UNDATED == "strict"
t["cid"] = t.cid1 if strict else t.cid0
t["elig"] = (t.broad_alt == 1) if strict else True
t["core"] = ((t.core_alt == 1) if strict else (t.core0 == 1)).astype(int)
keep = (t.cid != "") & (t.cid != t.app_cid.fillna("~")) & t.elig & (t.s >= t.floor)
v = t[keep].copy()
v["pos"] = v.groupby("project_num").cumcount() + 1
v["cpos"] = 0
ci = v.core == 1
v.loc[ci, "cpos"] = v[ci].groupby("project_num").cumcount() + 1
S = v[(v.pos <= KMAX) | ((v.cpos >= 1) & (v.cpos <= KCORE))].copy()
S.loc[S.pos > KMAX, "pos"] = 0
S.loc[S.cpos > KCORE, "cpos"] = 0
# gate on the stored reading: the coverage found by cluster/diagf.py
v0 = t[(t.cid0 != "") & (t.s >= t.floor)]
cov0 = v0.groupby("project_num").head(10).groupby("project_num").size().reindex(FIN.project_num).fillna(0).astype(int)
c0 = pd.cut(cov0, [-1, 0, 1, 5, 9, 10**6]).value_counts().sort_index().tolist()
print("gate: stored lists and stored floor reproduce the coverage of the design report (0 / 1 / 2-5 / 6-9 / 10):", c0, "| slots", int(cov0.sum()), "|", c0 == [156, 34, 81, 64, 2939] and int(cov0.sum()) == 30161)
assert c0 == [156, 34, 81, 64, 2939] and int(cov0.sum()) == 30161
# what the stored 150 cannot settle under the strict reading: left out before ranking as the applicant's own institution, placed elsewhere by the strict reading
if strict:
    own = R[R.cid1 != R.cid0]
    pairs = FIN[["dday", "app_cid"]].merge(own[["dday", "pi_id", "cid0", "cid1"]], on="dday")
    pairs = pairs[(pairs.cid0 == pairs.app_cid) & (pairs.cid1 != pairs.app_cid) & (pairs.cid1 != "")]
    print("strict reading, pairs of application and scientist that the stored lists cannot settle (ranked out as the applicant's own institution, placed elsewhere now):", len(pairs))
    assert len(pairs) == 0
# completeness: a list shorter than k must be cut by the floor, not by the 150 stored rows
last = t.groupby("project_num").agg(n=("s", "size"), smin=("s", "min"), floor=("floor", "first"))
n_all = v.groupby("project_num").size().reindex(FIN.project_num).fillna(0).astype(int)
n_core = v[v.core == 1].groupby("project_num").size().reindex(FIN.project_num).fillna(0).astype(int)
for nm, n_, k in (("all codes, k = 50", n_all, KMAX), ("R01/R37, k = 10", n_core, KCORE)):
    short = n_.index[n_.values < k]
    cap = last.reindex(short)
    open_ = int(((cap.n >= 150) & (cap.smin >= cap.floor)).sum())
    print(f"completeness, {nm}: applications with fewer than k substitutes {len(short)} | of them the stored 150 end above the floor: {open_}")
    assert open_ == 0
# item D on the lists, with the exact flag: the lists under the two readings of undated records
def ranked(st_):
    cid_ = t.cid1 if st_ else t.cid0
    el_ = (t.broad_alt == 1) if st_ else True
    co_ = (t.core_alt == 1) if st_ else (t.core0 == 1)
    w = t[(cid_ != "") & (cid_ != t.app_cid.fillna("~")) & el_ & (t.s >= t.floor)].assign(core_=co_)
    return w
wa, ws = ranked(False), ranked(True)
dsum = {}
for nm, k, co_ in (("k10", 10, False), ("k20", 20, False), ("k50", 50, False), ("r01_r37_k10", 10, True)):
    la = (wa[wa.core_] if co_ else wa).groupby("project_num").head(k)
    ls = (ws[ws.core_] if co_ else ws).groupby("project_num").head(k)
    fa = la.groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num)
    fs = ls.groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num)
    e_ = frozenset()
    fa = [x if isinstance(x, frozenset) else e_ for x in fa.values]; fs = [x if isinstance(x, frozenset) else e_ for x in fs.values]
    dsum[nm] = {"slots": int(len(la)), "slots_placed_by_such_a_record": int(la.any_risky.sum()), "applications_with_such_a_slot": int(la[la.any_risky].project_num.nunique()),
                "of_them_institution_differs": int((la.any_risky & (la.cid1 != la.cid0)).sum()), "eligible_only_through_such_a_record": int(((la.core_alt == 0) if co_ else (la.broad_alt == 0)).sum()),
                "applications_whose_list_differs": int(sum(x != y for x, y in zip(fa, fs))), "entering": int(sum(len(y - x) for x, y in zip(fa, fs))), "leaving": int(sum(len(x - y) for x, y in zip(fa, fs))),
                "same_number_of_substitutes": bool(all(len(x) == len(y) for x, y in zip(fa, fs)))}
print("item D on the lists (exact flag):", json.dumps(dsum))
# schools of the substitutes
sch = [school(IDX_, MULTI, int(p), c, int(d), strict) for p, c, d in zip(S.pi_id.values, S.cid.values, S.dday.values)]
S["st"], S["mk"] = [a[0] for a in sch], [a[1] for a in sch]
sch0 = [school(IDX_, MULTI, int(p), c, int(d), False) for p, c, d in zip(S.pi_id.values, S.cid0.values, S.dday.values)]
okk = all(a == (int(s_), int(m_)) for a, s_, m_ in zip(sch0, S.st0.values, S.mk0.values))
print("gate: the school of every row of the lists in cands.parquet, which keeps undated records, is reproduced:", okk)
assert okk
m10 = (S.pos >= 1) & (S.pos <= 10)
chg = (S.st != S.st0) | (S.mk != S.mk0) | (S.cid != S.cid0)
print(f"k = 10 slots {int(m10.sum())} | school or institution differs from the reading that keeps undated records: {int((chg & m10).sum())} | school not known: with them {int((S.st0[m10] < 2).sum())}, here {int((S.st[m10] < 2).sum())}"
      f" ({100 * (S.st[m10] < 2).mean():.1f}%) | by status here {S.st[m10].value_counts().sort_index().to_dict()}")
# the observed co-PI: institution of the study's hand-checked assignment, school as the existing program reads it (records before the due date), from the school table of this build
co = FIN[["project_num", "dday", "copi", "copi_cid"]].copy()
cs = [school(IDX_, MULTI, int(p), c, int(d), False) for p, c, d in zip(co.copi.values, co.copi_cid.values, co.dday.values)]
co = pd.DataFrame({"project_num": co.project_num.values, "m": 0, "pi_id": co.copi.astype("int64").values, "cid": co.copi_cid.values, "st": [a[0] for a in cs], "mk": [a[1] for a in cs],
                   "rank": 0, "s": np.nan, "core": 0, "pos": 0, "cpos": 0})
S["m"] = S.groupby("project_num").cumcount() + 1
SS = pd.concat([co, S[["project_num", "m", "pi_id", "cid", "st", "mk", "rank", "s", "core", "pos", "cpos"]]], ignore_index=True).sort_values(["project_num", "m"]).reset_index(drop=True)
SS["pi_id"] = SS.pi_id.astype("int64"); SS["mk"] = SS.mk.astype("int64")
for c in ("m", "st", "rank", "core", "pos", "cpos"):
    SS[c] = SS[c].astype("int32")
assert not SS.duplicated(["project_num", "pi_id"]).any(), "a scientist twice in one set"
SS.to_parquet(f"{OUT}/S.parquet", index=False)
txt = "\n".join(f"{a}|{b}|{c}|{d}|{e}|{f_}|{g_}|{'' if h != h else format(h, '.17g')}|{i}|{j}|{k_}" for a, b, c, d, e, f_, g_, h, i, j, k_ in SS.itertuples(index=False))
h_rows = hashlib.sha256(txt.encode()).hexdigest()
h_file = hashlib.sha256(open(f"{OUT}/S.parquet", "rb").read()).hexdigest()

# ---------------------------------------------------------------- summary (counts only)
def cover(col, k):
    n = SS[(SS[col] >= 1) & (SS[col] <= k)].groupby("project_num").size().reindex(FIN.project_num).fillna(0).astype(int)
    return n
summ = {"UNDATED": UNDATED, "applications": int(len(FIN)), "study_sections": int(FIN.code.nunique()), "rows": int(len(SS)),
        "sha256_rows": h_rows, "sha256_file": h_file, "floor_sha256": hashlib.sha256(open(f"{T}/diag/floor_cells_mq.csv", "rb").read()).hexdigest(),
        "floor_values": {f"{b}|{y}": format(FL[(b, y)], ".17g") for b in BLAB for y in YLAB}, "lists": {}}
n10 = cover("pos", 10)
summ["coverage_k10"] = dict(zip(["0", "1", "2-5", "6-9", "10"], [int(x) for x in pd.cut(n10, [-1, 0, 1, 5, 9, 10**6]).value_counts().sort_index().tolist()]))
for k in KS:
    n = cover("pos", k)
    sub = SS[(SS.pos >= 1) & (SS.pos <= k)]
    summ["lists"][f"k{k}"] = {"slots": int(n.sum()), "applications_with_k": int((n == k).sum()), "applications_with_none": int((n == 0).sum()), "scientists": int(sub.pi_id.nunique()),
                               "institutions": int(sub.cid.nunique()), "school_not_known": int((sub.st < 2).sum())}
n = cover("cpos", KCORE); sub = SS[SS.cpos >= 1]
summ["lists"]["r01_r37_k10"] = {"slots": int(n.sum()), "applications_with_k": int((n == KCORE).sum()), "applications_with_none": int((n == 0).sum()), "scientists": int(sub.pi_id.nunique()),
                                 "institutions": int(sub.cid.nunique()), "school_not_known": int((sub.st < 2).sum())}
summ["observed_copi_school_not_known"] = int((co.st < 2).sum())
summ["school_table_rows_sha256"] = E_ROWS
summ["institutions_split_by_school"] = int(len(MULTI))
summ["k10_school_not_known_with_undated_records"] = int((S.st0[m10] < 2).sum())
summ["undated_records"] = {"candidate_rows": int(len(R)), "placed_by_such_a_record": int(R.any_risky.sum()), "eligible_only_through_such_records": int((R.broad_alt == 0).sum()),
                           "institution_would_differ": int((R.cid1 != R.cid0).sum()), "lists": dsum}
summ["k10_school_reading_differs_with_undated_records"] = int((chg & m10).sum())
summ["k10_school_not_known_by_status"] = {str(k): int(v_) for k, v_ in S.st[m10].value_counts().sort_index().items()}
# difference from the lists under the stored reading
a = v0.groupby("project_num").head(10).groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num)
b = SS[(SS.pos >= 1) & (SS.pos <= 10)].groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num)
e = frozenset()
a = [x if isinstance(x, frozenset) else e for x in a.values]; b = [x if isinstance(x, frozenset) else e for x in b.values]
summ["k10_vs_design_report"] = {"applications_whose_list_differs": int(sum(x != y for x, y in zip(a, b))), "entering": int(sum(len(y - x) for x, y in zip(a, b))), "leaving": int(sum(len(x - y) for x, y in zip(a, b)))}
# two descriptions of the sets that were withheld until the sets were frozen (k = 10); computed in the freeze run only
if os.environ.get("FREEZE") == "1":
    s10 = SS[(SS.pos >= 1) & (SS.pos <= 10)].merge(FIN[["project_num", "copi_cid"]], on="project_num")
    ninst = s10.groupby("project_num").cid.nunique()
    full = ninst[n10.reindex(ninst.index) == 10]
    summ["k10_description"] = {"institutions_among_ten_substitutes_median": float(full.median()), "p25": float(full.quantile(0.25)), "p75": float(full.quantile(0.75)), "min": int(full.min()),
                               "share_of_slots_at_observed_copi_institution": float((s10.cid == s10.copi_cid).mean()),
                               "applications_with_a_substitute_at_observed_copi_institution": int(s10[s10.cid == s10.copi_cid].project_num.nunique())}
json.dump(summ, open(f"{OUT}/S_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "floor_values"}, indent=1))
