"""Design tables for the paired counterfactual recruitment comparison (ExPORTER FY2009-2025 and the RePORTER table). Reads no review outcome; rosters are read only for the names
listed on a study section in the year before a due date.

    uv run python -I tables.py   ->  tab/{awards,papers,apps,cands}.parquet and printed aggregates (no person keys)
"""
import glob, json, os, sys, time, zipfile
import duckdb, numpy as np, pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import E, EXPORTER, EXPORTER_ADDED, F, T, W
sys.path.insert(0, f"{F}/src")
import school_units as su

t0 = time.time()
def say(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)

import os
os.makedirs(f"{T}/tab", exist_ok=True)
CANON = json.load(open(f"{W}/in/canon.json"))
CORE = {"R01", "R37"}
R01EQ = CORE | {"RF1", "R35"}
BROAD = R01EQ | {"RL1", "RM1", "R21", "RL2", "R33", "R61", "R03", "R15", "R16", "R34", "R56", "R18", "RC1", "RC2", "RC4"}
D5, D1 = np.timedelta64(5 * 365, "D"), np.timedelta64(365, "D")

def lf_of(last, first):
    return f"{str(last).upper().strip()}|{(str(first).upper().split() or [''])[0]}"

def contact(s):
    parts = [p.strip() for p in str(s).split(";") if p.strip()]
    hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
    return hit[0].split()[0] if hit else ""

def cname(s):
    parts = [p.strip() for p in str(s).split(";") if p.strip()]
    hit = [p for p in parts if "contact" in p.lower()] or parts[:1]
    if not hit:
        return ""
    last, _, first = hit[0].replace("(contact)", "").strip().partition(",")
    return lf_of(last, first)

# ---------------------------------------------------------------- award records
WANT = {"ACTIVITY", "APPLICATION_TYPE", "AWARD_NOTICE_DATE", "ED_INST_TYPE", "FY", "ORG_NAME", "ORG_STATE", "PI_IDS", "PI_NAMES", "SUBPROJECT_ID"}
out = []
# ExPORTER project files: fiscal years 2010 to 2024 (EXPORTER) and 2009 and 2025 (EXPORTER_ADDED)
FILES = sorted(glob.glob(f"{EXPORTER}/projects_*.zip") + glob.glob(f"{EXPORTER_ADDED}/projects_*.zip"), key=lambda f: f.split("/")[-1])
for f in FILES:
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c.upper() in WANT, dtype=str, encoding="latin-1")
    d.columns = [c.upper() for c in d.columns]
    d = d[d["SUBPROJECT_ID"].isna()].copy()
    d["pi_id"] = pd.to_numeric(d["PI_IDS"].map(contact), errors="coerce")
    n0, n_id = len(d), int(d["pi_id"].notna().sum())
    d = d.dropna(subset=["pi_id"])
    d["fy"] = d["FY"].astype(int)
    nd = pd.to_datetime(d["AWARD_NOTICE_DATE"], errors="coerce")
    lo, hi = pd.to_datetime((d["fy"] - 1).astype(str) + "-10-01"), pd.to_datetime(d["fy"].astype(str) + "-10-01")
    print(f"  {f.split('/')[-1]}: fiscal years {sorted(int(x) for x in d['fy'].unique())} | records without a subproject {n0} | with a contact PI id {n_id / n0:.4f}"
          f" | notice date read {nd.notna().mean():.4f} | before its fiscal year {int((nd < lo).sum())} | after its fiscal year {int((nd >= hi).sum())}"
          f" | new or renewal {int(d['APPLICATION_TYPE'].fillna('').str.strip().isin(['1', '2']).sum())}", flush=True)
    d["when"] = nd.fillna(lo)
    d["akey"] = (d["ORG_NAME"].fillna("") + ", " + d["ORG_STATE"].fillna("")).str.strip(", ")
    d["lf"] = d["PI_NAMES"].map(cname)
    out.append(pd.DataFrame({"pi_id": d["pi_id"].astype("int64").values, "fy": d["fy"].values, "when": d["when"].values.astype("datetime64[ns]"),
        "activity": d["ACTIVITY"].fillna("").str.strip().values, "atype": d["APPLICATION_TYPE"].fillna("").str.strip().values, "akey": d["akey"].values, "lf": d["lf"].values, "src": "x"}))
X = pd.concat(out, ignore_index=True)
say("ExPORTER records", len(X), "| fiscal years", int(X.fy.min()), int(X.fy.max()), "| application types", X.atype.value_counts().head(8).to_dict())
po = pd.read_parquet(f"{W}/in/pi_org.parquet")
P = pd.DataFrame({"pi_id": po["pi_id"].astype("int64").values, "fy": po["fy"].astype(int).values,
    "when": pd.to_datetime(po["notice"], errors="coerce").fillna(pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")).values.astype("datetime64[ns]"),
    "activity": po["activity"].astype(str).values, "atype": po["award_type"].astype(str).values,
    "akey": (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ").values,
    "lf": [lf_of(x, y) for x, y in zip(po["pi_last"], po["pi_first"])], "src": "p"})
A = pd.concat([X, P], ignore_index=True)
A["cid"] = A["akey"].map(lambda k: CANON.get("A:" + k, ""))
# One institution under two names. The ExPORTER files and the RePORTER table do not always give an organization the same name string, and the study's map holds the
# RePORTER strings. An ExPORTER name that is not in the map is read as a listed institution when the awards recorded under that name in both sources (same person, notice
# date and activity code) carry that one institution in the RePORTER table: at least 20 such awards and at least 90% of the awards of that name found in both sources.
A["alias"] = False
if os.environ.get("ALIAS", "1") != "0":
    xx = A.loc[(A.src == "x") & (A.cid == ""), ["pi_id", "when", "activity", "akey"]].drop_duplicates()
    pp_ = A.loc[A.src == "p", ["pi_id", "when", "activity", "akey", "cid"]].drop_duplicates()
    mm = xx.merge(pp_, on=["pi_id", "when", "activity"], suffixes=("", "_p"))
    ALIAS = {}
    for nm in sorted(set(mm.akey)):
        g_ = mm[mm.akey == nm]
        vc = g_.cid[g_.cid != ""].value_counts()
        if len(vc) and int(vc.iloc[0]) >= 20 and vc.iloc[0] / len(g_) >= 0.9:
            ALIAS[nm] = str(vc.index[0])
    cand_names = int(mm.akey[mm.cid != ""].nunique())
    hit = A.akey.isin(ALIAS) & (A.cid == "")
    listed_as = {}
    for k_, v_ in CANON.items():
        if k_.startswith("A:"):
            listed_as.setdefault(v_, []).append(k_[2:])
    print("institution names read as a listed institution:", len(ALIAS), "of", cand_names, "ExPORTER names off the list that share an award with a listed institution | award records", int(hit.sum()))
    for nm in sorted(ALIAS):
        g_ = mm[mm.akey == nm]
        print(f"  {nm} -> listed as {sorted(listed_as[ALIAS[nm]])} | awards in both sources {len(g_)}, of them at that institution {int((g_.cid == ALIAS[nm]).sum())} | ExPORTER records under the name {int((A.akey == nm).sum())}")
    A.loc[hit, "alias"] = True
    A.loc[hit, "cid"] = A.loc[hit, "akey"].map(ALIAS)
A["comp"] = A["atype"].isin(["1", "2"])
A.to_parquet(f"{T}/tab/awards.parquet", index=False)
lk = pd.concat([pd.read_csv(f"{W}/in/pi_links_all.csv", dtype=str)[["pi_id", "oa_id"]], pd.read_csv(f"{W}/in/pi_oa.csv", dtype=str)[["pi_id", "oa_id"]]]).drop_duplicates()
if os.path.exists(f"{T}/link2/new_links.parquet"):   # links added for this analysis by the same rule (link3.py)
    nl = pd.read_parquet(f"{T}/link2/new_links.parquet")[["pi_id", "oa_id"]].astype(str)
    lk = pd.concat([lk, nl]).drop_duplicates()
    print("links added for this analysis:", len(nl), "| persons", nl.pi_id.nunique())
lk["pi_id"] = lk["pi_id"].astype("int64")
linked = set(lk["pi_id"])
sh = lk.groupby("oa_id").pi_id.nunique()
print("author records linked to two or more persons:", int((sh > 1).sum()), "| persons who share an author record with another person:", int(lk.pi_id[lk.oa_id.isin(sh.index[sh > 1])].nunique()))
say("award records", len(A), "| on an institution of the study's list", round(float((A.cid != "").mean()), 3), "| linked persons", len(linked))
# agreement of the two sources where both cover: competing R01 awards FY2014-2024, by person and fiscal year
kx = set(zip(X.pi_id[(X.activity == "R01") & X.atype.isin(["1", "2"]) & X.fy.between(2014, 2024)], X.fy[(X.activity == "R01") & X.atype.isin(["1", "2"]) & X.fy.between(2014, 2024)]))
kp = set(zip(P.pi_id[(P.activity == "R01") & P.fy.between(2014, 2024)], P.fy[(P.activity == "R01") & P.fy.between(2014, 2024)]))
say("competing R01, person-years FY2014-2024: ExPORTER", len(kx), "| RePORTER table", len(kp), "| both", len(kx & kp))
C = A[A.comp]
tab = C.groupby("activity").agg(awards=("pi_id", "size"), persons=("pi_id", "nunique"), linked=("pi_id", lambda s: len(set(s) & linked)), fy_min=("fy", "min"), fy_max=("fy", "max"),
    fy_min_exporter=("fy", lambda s: 0), ).sort_values("persons", ascending=False)
fx = C[C.src == "x"].groupby("activity")["fy"].agg(["min", "max"]); fp = C[C.src == "p"].groupby("activity")["fy"].agg(["min", "max"])
tab["exporter_fy"] = [f"{int(fx.loc[a, 'min'])}-{int(fx.loc[a, 'max'])}" if a in fx.index else "" for a in tab.index]
tab["reporter_fy"] = [f"{int(fp.loc[a, 'min'])}-{int(fp.loc[a, 'max'])}" if a in fp.index else "" for a in tab.index]
tab["list"] = ["core" if a in CORE else "r01eq" if a in R01EQ else "broad" if a in BROAD else "" for a in tab.index]
tab = tab.drop(columns=["fy_min_exporter"])
print("COMPETING AWARDS (new or renewal) BY ACTIVITY, contact PIs; 'awards' counts records of both sources")
print(tab[tab.index.str.match(r"^(R|DP|UG3|U01|UH|K99|K)")].to_string())
print("other activities with competing awards:", int((~tab.index.str.match(r'^(R|DP|UG3|U01|UH|K)')).sum()), "codes,", int(tab[~tab.index.str.match(r'^(R|DP|UG3|U01|UH|K)')].persons.sum()), "person-codes")
inpo = set(P.pi_id)
for nm, S in [("core", CORE), ("r01eq", R01EQ), ("broad", BROAD)]:
    ps = set(C.pi_id[C.activity.isin(S)])
    print(f"  list {nm}: not linked {len(ps - linked)}, of them absent from the award table the links were built for {len(ps - linked - inpo)}")
    say(f"persons with a competing award on list {nm}: {len(ps)}, linked {len(ps & linked)} ({len(ps & linked) / len(ps):.3f})")

# ---------------------------------------------------------------- papers
con = duckdb.connect(); con.execute(f"SET threads=16; SET memory_limit='100GB'; SET temp_directory='{T}/tmp/tab'")
con.register("lk", lk)
con.execute("CREATE TABLE L AS SELECT DISTINCT pi_id, oa_id FROM lk")
con.execute(f"""CREATE TABLE WK AS SELECT work_id, publication_date AS d, authors_count, author_ids,
    CASE WHEN length(regexp_replace(lower(coalesce(title, '')), '[^a-z0-9]', '', 'g')) >= 30 THEN regexp_replace(lower(title), '[^a-z0-9]', '', 'g') ELSE work_id END AS tkey,
    abstract_inverted_index IS NOT NULL AND length(abstract_inverted_index) > 5 AS has_abs
    FROM (SELECT * FROM read_parquet('{T}/works/part_*.parquet') QUALIFY row_number() OVER (PARTITION BY work_id ORDER BY publication_date) = 1)""")
say("works scanned (distinct)", con.execute("SELECT count(*), sum(has_abs::INT), min(d), max(d) FROM WK").fetchone())
con.execute("CREATE TABLE PP0 AS SELECT DISTINCT l.pi_id, w.work_id, w.d, w.tkey FROM (SELECT work_id, d, tkey, unnest(author_ids) AS a FROM WK) w JOIN L l ON w.a = l.oa_id")
con.execute("CREATE TABLE PP AS SELECT pi_id, work_id, d, tkey FROM PP0 QUALIFY row_number() OVER (PARTITION BY pi_id, tkey ORDER BY d, work_id) = 1")
say("person-paper rows", con.execute("SELECT count(*) FROM PP0").fetchone()[0], "| after counting versions of one paper once", con.execute("SELECT count(*) FROM PP").fetchone()[0],
    "| persons", con.execute("SELECT count(DISTINCT pi_id) FROM PP").fetchone()[0], "| distinct works", con.execute("SELECT count(DISTINCT work_id) FROM PP").fetchone()[0])
con.execute(f"COPY (SELECT * FROM PP WHERE d >= DATE '2008-10-01' AND d <= DATE '2025-11-05') TO '{T}/tab/papers.parquet' (FORMAT parquet)")
q = con.execute("SELECT quantile_cont(n, [0.5, 0.9, 0.99, 0.999, 0.9999]), max(n), sum((n > 1000)::INT), sum((n > 2000)::INT), count(*) FROM (SELECT pi_id, count(*) n FROM PP GROUP BY 1)").fetchone()
say("papers per person 2008-2025: quantiles 50/90/99/99.9/99.99", [round(x) for x in q[0]], "| max", q[1], "| persons over 1,000:", q[2], "| over 2,000:", q[3], "| persons", q[4])
q = con.execute("SELECT quantile_cont(n, [0.5, 0.9, 0.99, 0.999]), max(n), sum((n > 1000)::INT) FROM (SELECT a, count(*) n FROM (SELECT unnest(author_ids) a FROM WK) WHERE a IN (SELECT oa_id FROM L) GROUP BY 1)").fetchall()[0]
say("works per linked author record: quantiles 50/90/99/99.9", [round(x) for x in q[0]], "| max", q[1], "| records over 1,000:", q[2])

# ---------------------------------------------------------------- applications with exactly one outside co-PI
cp = pd.read_parquet(f"{W}/out/supplementary/outside_co_pis/team.parquet", columns=["project_num", "pi_id", "role"])
cp = cp.loc[cp["role"] == "outside", ["project_num", "pi_id"]].drop_duplicates().reset_index(drop=True)      # every outside co-PI of the 4,456 applications
n_all = cp.project_num.nunique()
one = cp[cp.groupby("project_num")["pi_id"].transform("size") == 1].rename(columns={"pi_id": "copi"})
ap = pd.read_parquet(f"{W}/out/collab_B/apps.parquet", columns=["project_num", "due", "code"]).drop_duplicates("project_num")
tm = pd.read_parquet(f"{W}/out/supplementary/outside_co_pis/team.parquet")
ai = pd.read_parquet(f"{W}/in/app_inst_B.parquet", columns=["project_num", "cid"]).drop_duplicates("project_num").rename(columns={"cid": "app_cid"})
S = one.merge(ap, on="project_num", how="left").merge(ai, on="project_num", how="left")
S["copi"] = S["copi"].astype("int64")
say("applications with an outside co-PI", n_all, "| exactly one", len(S), "| with a due date", int(S.due.notna().sum()), "| in the team table", int(S.project_num.isin(set(tm.project_num)).sum()))
S = S[S.due.notna()].copy()
S["due"] = S["due"].values.astype("datetime64[D]")
to = tm[tm.role == "outside"].drop_duplicates(["project_num", "pi_id"]).set_index(["project_num", "pi_id"])
key = pd.MultiIndex.from_frame(S[["project_num", "copi"]])
for c in ["cid", "st", "mk", "known", "high", "on_rosters", "has_openalex"]:
    S["copi_" + c] = to[c].reindex(key).values
ret = tm[tm.role != "outside"].groupby("project_num")["pi_id"].agg(lambda s: sorted(set(int(x) for x in s)))
S["team"] = S.project_num.map(ret)
say("co-PI row found in the team table", int(S.copi_cid.notna().sum()), "| co-PI institution on the list", int((S.copi_cid.fillna("") != "").sum()), "| applicant institution on the list", int((S.app_cid.fillna("") != "").sum()),
    "| co-PI institution equals applicant institution", int((S.copi_cid == S.app_cid).sum()), "| retained team known", int(S.team.notna().sum()))
r = pd.read_csv(f"{W}/in/rosters.csv", dtype=str).fillna("")
r = r[r["section"].isin(["CHAIRPERSON", "MEMBERS"]) & (r["temp"] != "True")].copy()
r["date"] = pd.to_datetime(r["date"]).values.astype("datetime64[D]")
r["lf"] = r["last"].str.upper().str.strip() + "|" + r["first"].str.upper().str.split().str[0].fillna("")
seats = {k: (v["date"].values, v["lf"].values) for k, v in r.groupby("code")}
listed = []
for code, due in zip(S.code, S.due.values):
    d_, lf_ = seats.get(code, (np.array([], dtype="datetime64[D]"), np.array([])))
    listed.append(sorted(set(lf_[(d_ >= due - D1) & (d_ < due)])))
S["listed"] = listed
S["n_listed"] = S["listed"].map(len)
say("applications whose study section lists standing reviewers in the year before the due date", int((S.n_listed > 0).sum()), "| study sections", S.code.nunique(), "| due dates", S.due.nunique())
lab = pd.read_parquet(f"{W}/in/copi_labels.parquet")
lab["due"] = pd.to_datetime(lab["due"]).values.astype("datetime64[D]")
lab = lab.drop_duplicates(["copi_id", "due"]).set_index(["copi_id", "due"])
k2 = pd.MultiIndex.from_frame(S[["copi", "due"]])
for c in ["rule_cid", "cid_B", "source_B", "confidence", "verdict"]:
    S["lab_" + c] = lab[c].reindex(k2).values

# ---------------------------------------------------------------- candidates by due date
dues = np.sort(S.due.unique())
con.register("dues", pd.DataFrame({"due": dues.astype("datetime64[us]")}))
con.register("awdf", A[["pi_id", "when", "activity", "comp", "akey", "cid", "fy", "src"]])
con.execute("CREATE TABLE AW AS SELECT pi_id, CAST(\"when\" AS DATE) w, activity, comp, akey, cid, src FROM awdf")
core, r01eq, broad = [", ".join(f"'{x}'" for x in sorted(s)) for s in (CORE, R01EQ, BROAD)]
con.execute(f"""CREATE TABLE CD AS SELECT CAST(d.due AS DATE) due, a.pi_id, max((a.activity IN ({core}))::INT) core, max((a.activity IN ({r01eq}))::INT) r01eq, 1 AS broad
    FROM AW a JOIN dues d ON a.w < CAST(d.due AS DATE) AND a.w >= CAST(d.due AS DATE) - 1825 WHERE a.comp AND a.activity IN ({broad}) GROUP BY 1, 2""")
# placement: the person's most recent project record in the five years before the due date. When several records carry that date, the choice is fixed:
# a record at an institution of the study's list first, then by institution name (institution name and list entry come from the same record)
con.execute("""CREATE TABLE PL1 AS SELECT due, pi_id, akey, cid, w, src FROM (SELECT c.due, c.pi_id, a.akey, a.cid, a.w, a.src, rank() OVER (PARTITION BY c.due, c.pi_id ORDER BY a.w DESC) rk
    FROM CD c JOIN AW a ON a.pi_id = c.pi_id AND a.w < c.due AND a.w >= c.due - 1825) WHERE rk = 1""")
con.execute("""CREATE TABLE PL AS SELECT due, pi_id, akey, cid, w AS last_record FROM (SELECT *, row_number() OVER (PARTITION BY due, pi_id ORDER BY (cid <> '') DESC, akey, cid) rn FROM PL1) WHERE rn = 1""")
tie = con.execute("""SELECT count(*), sum((nk > 1)::INT), sum((nk > 1 AND nc <= 1 AND e = 1)::INT), sum((nc > 1)::INT), sum((nk > 1 AND ns > 1)::INT), sum((nk > 1 AND nc <= 1 AND e = 1 AND ns > 1)::INT)
    FROM (SELECT due, pi_id, count(DISTINCT akey) nk, count(DISTINCT CASE WHEN cid <> '' THEN cid END) nc, max((cid = '')::INT) e, count(DISTINCT src) ns FROM PL1 GROUP BY 1, 2)""").fetchone()
say("placement: candidate rows", tie[0], "| most recent date carries more than one institution name", tie[1], "| of them one on the study's list and the other not", tie[2], "| two different institutions of the list", tie[3],
    "| the two names come one from each source", tie[4], "| among 'one on the list and the other not'", tie[5])
con.execute("CREATE TABLE NP AS SELECT c.due, c.pi_id, count(*) n FROM CD c JOIN PP p ON p.pi_id = c.pi_id AND p.d < c.due AND p.d >= c.due - 1825 GROUP BY 1, 2")
cd = con.execute("SELECT c.due, c.pi_id, c.core, c.r01eq, pl.akey, pl.cid, pl.last_record, coalesce(np.n, 0) n_pap FROM CD c JOIN PL pl USING (due, pi_id) LEFT JOIN NP np USING (due, pi_id)").df()
cd["linked"] = cd.pi_id.isin(linked)
names = A.sort_values(["when", "src", "akey", "lf"], kind="mergesort").drop_duplicates("pi_id", keep="last").set_index("pi_id")["lf"]
pn = P.sort_values(["when", "akey", "lf"], kind="mergesort").drop_duplicates("pi_id", keep="last").set_index("pi_id")["lf"]
cd["lf"] = cd.pi_id.map(pn).fillna(cd.pi_id.map(names)).fillna("")
SC = su.Schools(pd.read_parquet(E))
def award_before(pi, cid, day):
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
dd = pd.to_datetime(cd.due).values.astype("datetime64[D]").astype(np.int64) - 1
st, mk = [], []
for pi, c, day in zip(cd.pi_id.values, cd.cid.values, dd):
    if not c:
        s_, m_ = -2, 0
    elif c not in SC.multi:
        s_, m_ = 3, su.ALL
    else:
        s_, m_ = award_before(int(pi), c, int(day))
    st.append(s_); mk.append(m_)
cd["st"], cd["mk"] = st, mk
# study sections of the study (codes with rosters) that reviewed the person's competing R01 or R37 in the window
po["skey"] = po["srg"].fillna("").str.replace(r"\s+", "", regex=True)
pr = po[po.activity.isin(["R01", "R37"]) & po.skey.isin(set(r["code"]))].copy()
pr["w"] = pd.to_datetime(pr["notice"], errors="coerce").fillna(pd.to_datetime((pr["fy"] - 1).astype(str) + "-10-01")).values.astype("datetime64[us]")
con.register("pr", pr[["pi_id", "w", "skey"]])
sec = con.execute("SELECT CAST(d.due AS DATE) due, p.pi_id, list(DISTINCT p.skey) secs FROM pr p JOIN dues d ON CAST(p.w AS DATE) < CAST(d.due AS DATE) AND CAST(p.w AS DATE) >= CAST(d.due AS DATE) - 1825 GROUP BY 1, 2").df()
cd = cd.merge(sec, on=["due", "pi_id"], how="left")
cd = cd.sort_values(["due", "pi_id"], kind="mergesort").reset_index(drop=True)      # a fixed row order, so that equal similarities are ranked the same way in every run
cd.to_parquet(f"{T}/tab/cands.parquet", index=False)
say("candidate rows (due date x person)", len(cd), "| persons", cd.pi_id.nunique())
cd["yr"] = pd.to_datetime(cd.due).dt.year
cd["ok"] = cd.linked & (cd.n_pap >= 5)
g = cd.groupby("due").agg(yr=("yr", "first"), broad=("pi_id", "size"), core=("core", "sum"), r01eq=("r01eq", "sum"), linked=("linked", "sum"), pap5=("ok", "sum"),
    pap5_core=("ok", lambda s: int((s & (cd.loc[s.index, "core"] == 1)).sum())), on_list=("cid", lambda s: int((s != "").sum())),
    school_known=("st", lambda s: int((s >= 2).sum())), multi_unknown=("st", lambda s: int(s.isin([0, 1]).sum())))
print("AWARD-ELIGIBLE PERSONS PER DUE DATE, mean over the due dates of a calendar year")
print(g.groupby("yr").mean(numeric_only=True).round(0).astype(int).to_string())
print("share linked:", round(float(cd.linked.mean()), 3), "| of linked, at least 5 papers in the window:", round(float((cd.n_pap[cd.linked] >= 5).mean()), 3),
      "| institution on the study's list:", round(float((cd.cid != "").mean()), 3), "| school status:", cd.st.value_counts().sort_index().to_dict())
print("papers in the window, linked candidate rows: quantiles 5/25/50/75/95/99/99.9", [int(x) for x in np.quantile(cd.n_pap[cd.linked], [.05, .25, .5, .75, .95, .99, .999])], "| max", int(cd.n_pap.max()),
      "| rows over 300:", int((cd.n_pap > 300).sum()), "| over 500:", int((cd.n_pap > 500).sum()))

# ---------------------------------------------------------------- co-PIs
S["copi_linked"] = S.copi.isin(linked)
con.register("Sx", S[["project_num", "copi", "due"]].assign(due=S.due.values.astype("datetime64[us]")))
n = con.execute("SELECT s.project_num, count(p.work_id) n FROM Sx s LEFT JOIN PP p ON p.pi_id = s.copi AND p.d < CAST(s.due AS DATE) AND p.d >= CAST(s.due AS DATE) - 1825 GROUP BY 1").df().set_index("project_num")["n"]
S["copi_npap"] = S.project_num.map(n).fillna(0).astype(int)
el = cd.set_index(["due", "pi_id"])
k3 = pd.MultiIndex.from_arrays([pd.to_datetime(S.due).dt.date.values, S.copi.values])
el.index = pd.MultiIndex.from_arrays([pd.to_datetime(el.index.get_level_values(0)).date, el.index.get_level_values(1)])
S["copi_broad"] = k3.isin(el.index)
S["copi_core"] = (el["core"].reindex(k3).fillna(0).values == 1)
S["copi_r01eq"] = (el["r01eq"].reindex(k3).fillna(0).values == 1)
S.to_parquet(f"{T}/tab/apps.parquet", index=False)
say("FLOW: one outside co-PI with a due date", len(S), "| co-PI linked", int(S.copi_linked.sum()), "| co-PI with papers in the window: >=1", int((S.copi_npap >= 1).sum()), ">=3", int((S.copi_npap >= 3).sum()), ">=5", int((S.copi_npap >= 5).sum()),
    ">=10", int((S.copi_npap >= 10).sum()), "| >=5 and section lists reviewers in the year before", int(((S.copi_npap >= 5) & (S.n_listed > 0)).sum()))
print("co-PI papers in the window (linked): quantiles 5/25/50/75/95/99", [int(x) for x in np.quantile(S.copi_npap[S.copi_linked], [.05, .25, .5, .75, .95, .99])], "| max", int(S.copi_npap.max()), "| over 300:", int((S.copi_npap > 300).sum()))
print("co-PI meets the funding rule: broad", int(S.copi_broad.sum()), "| r01eq", int(S.copi_r01eq.sum()), "| core", int(S.copi_core.sum()), "| of", len(S))
print("co-PI school status:", S.copi_st.value_counts(dropna=False).sort_index().to_dict(), "| high-confidence institution:", S.copi_high.value_counts(dropna=False).to_dict())
S["rule_same"] = (S.lab_rule_cid.fillna("") != "") & (S.lab_rule_cid == S.copi_cid)
print("TIME ZERO, co-PI institution: equals the pre-due award rule", int(S.rule_same.sum()), "| a label row exists", int(S.lab_cid_B.notna().sum()), "| no label row (baseline rule used)", int(S.lab_cid_B.isna().sum()))
print("  label source (rows with a label):", S.lab_source_B.value_counts(dropna=False).to_dict())
print("  label confidence:", S.lab_confidence.value_counts(dropna=False).to_dict())
print("  rule institution present but differs from the label:", int(((S.lab_rule_cid.fillna("") != "") & (S.lab_rule_cid != S.copi_cid)).sum()), "| rule institution absent:", int((S.lab_rule_cid.fillna("") == "").sum()))
S["yr"] = pd.to_datetime(S.due).dt.year
print("by due year: applications, co-PI linked, >=5 papers, section listed the year before")
print(S.groupby("yr").agg(n=("copi", "size"), linked=("copi_linked", "sum"), pap5=("copi_npap", lambda s: int((s >= 5).sum())), listed=("n_listed", lambda s: int((s > 0).sum())), copi_broad=("copi_broad", "sum"), copi_core=("copi_core", "sum")).to_string())
say("done")
