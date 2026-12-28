"""Design diagnostics from the final similarity run: comparison of the similarity definitions, A (validation), B (coverage), C (time zero).
Aggregates only; no roster outcome or review outcome is read.

    MAIN=mq,top3,m10 uv run python -I diagf.py   ->  printed tables, diag/*.csv and diag/final_apps.parquet (the sample)
"""
import glob, os
import numpy as np, pandas as pd

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 60)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T, W
MAIN = os.environ.get("MAIN", "mq,top3,m10").split(",")
os.makedirs(f"{T}/diag", exist_ok=True)
rd = lambda p: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{T}/simf/{p}-*.parquet"))], ignore_index=True)
TOP, APS, REF = rd("top"), rd("apps"), rd("ref")
NAMES = [c[5:] for c in APS.columns if c.startswith("rank_")]
CD = pd.read_parquet(f"{T}/tab/cands.parquet")
CD["dday"] = pd.to_datetime(CD["due"]).values.astype("datetime64[D]").astype(np.int64)
NEW = set(pd.read_parquet(f"{T}/link2/new_links.parquet").pi_id.astype("int64")) if os.path.exists(f"{T}/link2/new_links.parquet") else set()
AP = pd.read_parquet(f"{T}/tab/apps.parquet").merge(pd.read_parquet(f"{T}/tab/panel3.parquet"), on="project_num", how="left").merge(APS, on="project_num", how="left")
Q = [.05, .25, .5, .75, .95]
qq = lambda x, q=Q: [round(float(v), 3) for v in np.quantile(np.asarray(x, dtype=float), q)] if len(x) else []
pct = lambda x: round(100 * float(x), 1)
RK = [1, 3, 5, 10, 20, 50]
BANDS, BLAB = [4, 9, 19, 49, 300], ["5-9", "10-19", "20-49", "50-300"]

print("=" * 30, "FLOW")
steps = [("exactly one outside co-PI, with a due date", np.ones(len(AP), bool)), ("co-PI linked to an author record", AP.copi_linked.values),
         ("co-PI has at least 5 papers in the five years before", (AP.copi_npap >= 5).values), ("co-PI record not over 300 papers in the window", (AP.copi_npap <= 300).values),
         ("study section lists standing reviewers in the year before", (AP.n_listed > 0).values),
         ("at least three reviewers left on both rosters whichever institution is removed, in every split", AP.ok3.fillna(False).values.astype(bool))]
m = np.ones(len(AP), bool)
for name, s in steps:
    m &= s
    print(f"  {int(m.sum()):>5}  {name}")
AP["final"] = m
sc = AP.scored.fillna(False).astype(bool)
print("  scored in the similarity run among them:", int((AP.final & sc).sum()), "| study sections", AP.code[AP.final].nunique(), "| due dates", AP.due[AP.final].nunique(),
      "| co-PIs linked through the links added for this analysis: all", int(AP.copi.isin(NEW).sum()), "final", int((AP.final & AP.copi.isin(NEW)).sum()))
print("  alternative for the last step (the condition holds in at least one split):", int((m | (AP.copi_linked & (AP.copi_npap >= 5) & (AP.copi_npap <= 300) & (AP.n_listed > 0) & AP.ok3_any.fillna(False).astype(bool))).sum()))
FIN = AP[AP.final & sc].copy()
FIN["band"] = pd.cut(FIN.n_q, BANDS, labels=BLAB)
FIN["yrg"] = pd.cut(pd.to_datetime(FIN.due).dt.year, [2012, 2016, 2019, 2022, 2026], labels=["2013-16", "2017-19", "2020-22", "2023-25"])
print("  candidates per application (eligible, any institution): quantiles", qq(FIN.n_elig), "| on the study's institution list", qq(FIN.n_elig_canon), "| removed by team, own institution or listed name", qq(FIN.n_excluded),
      "| undefined after removing joint papers", qq(FIN.n_undefined), "| candidates sharing a paper with the co-PI", qq(FIN.n_shared_cands))
print("  final applications by co-PI papers:", FIN.band.value_counts().sort_index().to_dict(), "| by due years:", FIN.yrg.value_counts().sort_index().to_dict())
dd = pd.to_datetime(FIN.due)
print("  final applications by due year:", dd.dt.year.value_counts().sort_index().to_dict(), "| due before 2014-10-01 (five-year window reaches into FY2009):", int((dd < "2014-10-01").sum()), "| due from 2024-10-01 (FY2025 on):", int((dd >= "2024-10-01").sum()))
print("  earliest due date", str(dd.min())[:10], "| latest", str(dd.max())[:10], "| due from 2025-10-01 (after the last annual ExPORTER file, FY2025):", int((dd >= "2025-10-01").sum()),
      "| days of their windows after 2025-09-30, largest:", int((dd.max() - pd.Timestamp("2025-09-30")).days) - 1)
print("  distinct observed co-PIs in the final applications:", FIN.copi.nunique())

pool = CD[CD.linked & (CD.n_pap >= 5) & (CD.n_pap <= 300)]
dec = float(np.quantile(pool.n_pap, .9))
REF["band"] = pd.cut(REF.n_q, BANDS, labels=BLAB)
REF["yr"] = (REF.dday.values.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970)
REF["yrg"] = pd.cut(REF.yr, [2012, 2016, 2019, 2022, 2026], labels=["2013-16", "2017-19", "2020-22", "2023-25"])
SAME, RAND = REF[REF.kind == "same"], REF[REF.kind == "rand"]
print("  reference pairs: same study section", len(SAME), "| any two scientists", len(RAND), "| query scientists", REF.q.nunique(), "| query scientists by papers", REF.drop_duplicates(["dday", "q"]).band.value_counts().sort_index().to_dict())
key = FIN[["project_num", "dday", "copi_cid", "app_cid", "n_q", "band", "yrg"]]
t = TOP.merge(key, on="project_num").merge(CD[["dday", "pi_id", "core", "cid", "st", "mk"]], on=["dday", "pi_id"], how="left")
t["canon"] = t.cid.fillna("") != ""

def ranked(meas, core=False, canon=True):
    v = t[(t.measure == meas) & (t.canon if canon else True) & ((t.core == 1) if core else True)].sort_values(["project_num", "rank"]).copy()
    v["r"] = v.groupby("project_num").cumcount() + 1
    return v
V = {(k, c): ranked(k, c) for k in NAMES for c in (False, True) if c is False or k in MAIN}
cal = {k: {p: float(np.quantile(SAME[k].dropna(), p / 100)) for p in (50, 75, 90, 95, 99)} for k in NAMES}
calb = {k: {p: SAME.groupby("band", observed=True)[k].quantile(p / 100).to_dict() for p in (50, 75, 90, 95)} for k in NAMES}

print("=" * 30, "COMPARISON OF THE SIMILARITY DEFINITIONS (", len(FIN), "final applications )")
print("-- split halves: the other half of the same scientist among all candidates (percent of applications)")
rows = []
for k in NAMES:
    r = FIN[f"rank_{k}"]
    rows.append((k, *(pct((r <= x).mean()) for x in (1, 3, 10, 50)), *(pct((r[FIN.band == b] == 1).mean()) for b in BLAB), *(pct((r[FIN.band == b] <= 10).mean()) for b in BLAB)))
print(pd.DataFrame(rows, columns=["measure", "rank1", "top3", "top10", "top50", *(f"rank1 {b}" for b in BLAB), *(f"top10 {b}" for b in BLAB)]).to_string(index=False))
print("-- dependence on the number of papers (reference pairs): Spearman with the candidate's papers and with the query scientist's papers; mean by candidate papers")
rows = []
nb = pd.cut(REF.n_c, [4, 9, 19, 49, 99, 300], labels=["5-9", "10-19", "20-49", "50-99", "100-300"])
for k in NAMES:
    for kind, x in (("any two", RAND), ("same section", SAME)):
        mm = x.groupby(nb[x.index], observed=True)[k].mean()
        rows.append((k, kind, round(float(x[[k, "n_c"]].corr(method="spearman").iloc[0, 1]), 3), round(float(x[[k, "n_q"]].corr(method="spearman").iloc[0, 1]), 3), round(float(x[k].std()), 4), round(float((mm.iloc[-1] - mm.iloc[0]) / x[k].std()), 2), *mm.round(4).values))
print(pd.DataFrame(rows, columns=["measure", "pairs", "rho candidate papers", "rho query papers", "sd", "gap in sd", "5-9", "10-19", "20-49", "50-99", "100-300"]).to_string(index=False))
print("-- the ten most similar scientists on the institution list")
base = {p: set(d.pi_id) for p, d in V[("top3", False)][V[("top3", False)].r <= 10].groupby("project_num")}
rows = []
for k in NAMES:
    x = V[(k, False)]; x = x[x.r <= 10]
    ratio = x.n_cand / x.n_q
    cnt = {p: (x.s >= cal[k][p]).groupby(x.project_num).sum().reindex(FIN.project_num.values).fillna(0) for p in (50, 75, 90, 95)}
    rows.append((k, int(x.n_cand.quantile(.25)), int(x.n_cand.median()), int(x.n_cand.quantile(.75)), pct((x.n_cand > dec).mean()), round(float(ratio.median()), 2), pct(ratio.between(0.5, 2).mean()),
                 x.pi_id.nunique(), x.cid.nunique(), pct(np.mean([len(set(d.pi_id) & base[p]) / 10 for p, d in x.groupby("project_num")])),
                 *(pct((cnt[p] >= 10).mean()) for p in (50, 75, 90, 95)), *(pct((cnt[p] == 0).mean()) for p in (50, 75, 90, 95)), *(pct((FIN[f"self_{k}"] >= cal[k][p]).mean()) for p in (50, 75, 90, 95))))
cols = ["measure", "papers p25", "papers median", "papers p75", "% from the top tenth of the pool", "papers relative to the co-PI (median)", "% within half to double", "scientists", "institutions", "overlap with top3 %",
        *(f"ten above p{p}" for p in (50, 75, 90, 95)), *(f"none above p{p}" for p in (50, 75, 90, 95)), *(f"own other half above p{p}" for p in (50, 75, 90, 95))]
print(pd.DataFrame(rows, columns=cols).set_index("measure").T.to_string())
print("  pool: median papers", float(pool.n_pap.median()), "| top tenth over", dec, "| observed co-PIs: median", float(FIN.n_q.median()), "| share over the pool's top-tenth cut", pct((FIN.n_q > dec).mean()), "%")

for k in MAIN:
    print("\n" + "#" * 40, "MEASURE", k)
    v, vc = V[(k, False)], V[(k, True)]
    same, rand = SAME[k].dropna().values, RAND[k].dropna().values
    print("=" * 30, f"[{k}] A1 split halves by the co-PI's number of papers")
    FIN["b5"] = pd.cut(FIN.n_q, [4, 5, 9, 19, 49, 300], labels=["5", "6-9", "10-19", "20-49", "50-300"])
    rk = f"rank_{k}"
    g = FIN.groupby("b5", observed=True).agg(n=(rk, "size"), query_papers=("n_qh", "median"), profile_papers=("n_ph", "median"), rank1=(rk, lambda s: pct((s == 1).mean())), top3=(rk, lambda s: pct((s <= 3).mean())),
        top5=(rk, lambda s: pct((s <= 5).mean())), top10=(rk, lambda s: pct((s <= 10).mean())), top50=(rk, lambda s: pct((s <= 50).mean())), median_rank=(rk, "median"), competitors=("n_elig", "median"))
    print(g.to_string())
    print("  all:", len(FIN), "| rank 1:", pct((FIN[rk] == 1).mean()), "| top 3:", pct((FIN[rk] <= 3).mean()), "| top 5:", pct((FIN[rk] <= 5).mean()), "| top 10:", pct((FIN[rk] <= 10).mean()), "| top 50:", pct((FIN[rk] <= 50).mean()),
          "| competitors (median):", int(FIN.n_elig.median()))
    g.to_csv(f"{T}/diag/split_half_{k}.csv")
    print("=" * 30, f"[{k}] A2 similarity of the k-th candidate and reference distributions")
    rows = [("own other half (split halves)", qq(FIN[f"self_{k}"])), ("scientist funded through the same study section", qq(same)), ("any other funded scientist", qq(rand))]
    for lab, vv in (("broad list", v), ("core list", vc)):
        for r_ in RK:
            rows.append((f"{lab}: candidate ranked {r_}", qq(vv.s[vv.r == r_])))
    rows += [("half of the co-PI's papers as the query: the most similar other scientist", qq(FIN[f"h1_{k}"])), ("same query: the 10th most similar other scientist", qq(FIN[f"h10_{k}"])), ("same query: the median scientist", qq(FIN[f"hmed_{k}"]))]
    R = pd.DataFrame([(a, *b) for a, b in rows], columns=["similarity of", "p5", "p25", "p50", "p75", "p95"])
    print(R.to_string(index=False)); R.to_csv(f"{T}/diag/similarity_levels_{k}.csv", index=False)
    print("  own other half beats the most similar other scientist:", pct((FIN[f"self_{k}"] > FIN[f"h1_{k}"]).mean()), "% | beats the 10th:", pct((FIN[f"self_{k}"] > FIN[f"h10_{k}"]).mean()), "%")
    print("  same-section percentiles 50/75/90/95/99:", {p: round(x, 4) for p, x in cal[k].items()}, "| any two:", {p: round(float(np.quantile(rand, p / 100)), 4) for p in (50, 75, 90, 95, 99)})
    print("  same-section 75th and 95th percentile by due years:", {str(a): (round(float(d[k].quantile(.75)), 4), round(float(d[k].quantile(.95)), 4)) for a, d in SAME.groupby("yrg", observed=True)})
    print("  same-section 75th and 95th percentile by the query scientist's papers:", {str(a): (round(float(d[k].quantile(.75)), 4), round(float(d[k].quantile(.95)), 4)) for a, d in SAME.groupby("band", observed=True)})
    srt = np.sort(same)
    print("  position of the k-th candidate among same-section pairs (median percentile, 5th percentile of that position):", {r_: (pct(np.median(np.searchsorted(srt, v.s[v.r == r_]) / len(srt))), pct(np.quantile(np.searchsorted(srt, v.s[v.r == r_]) / len(srt), .05))) for r_ in RK})
    for p in (75, 90, 95):
        print(f"  share of applications whose k-th candidate reaches the {p}th percentile of same-section pairs:", {r_: pct((v.s[v.r == r_] >= cal[k][p]).sum() / len(FIN)) for r_ in RK}, "| own other half reaches it:", pct((FIN[f"self_{k}"] >= cal[k][p]).mean()))
    print("=" * 30, f"[{k}] A3 papers of the substitutes")
    print("  papers in the window: observed co-PIs", qq(FIN.n_q), "| all candidates", qq(pool.n_pap), "| substitutes ranked 1-10 (broad)", qq(v.n_cand[v.r <= 10]), "| ranked 1-10 (core)", qq(vc.n_cand[vc.r <= 10]))
    print(f"  top tenth of candidates by papers (over {dec:.0f}): share among substitutes ranked 1-10:", pct((v.n_cand[v.r <= 10] > dec).mean()), "% | ranked 1:", pct((v.n_cand[v.r == 1] > dec).mean()), "% | observed co-PIs:", pct((FIN.n_q > dec).mean()), "%")
    x10 = v[v.r <= 10]
    print("  substitute's papers relative to the co-PI's, by the co-PI's papers (median ratio; % within half to double):", {b: (round(float((d.n_cand / d.n_q).median()), 2), pct((d.n_cand / d.n_q).between(.5, 2).mean())) for b, d in x10.groupby("band", observed=True)})
    print("  joint papers: share of substitute pairs ranked 1-10 in which the co-PI loses at least one paper:", pct((x10.n_copi_used < x10.n_q).mean()), "% | in which the candidate loses at least one:", pct((x10.n_cand_used < x10.n_cand).mean()), "%")
    print("=" * 30, f"[{k}] A4 what a prefilter on mean vectors would have missed (none is used)")
    for K in (10, 50):
        x = v[v.r <= K]
        print(f"  exact top {K}:", {M: (pct((x.cen_rank <= M).mean()), pct((x.groupby('project_num').cen_rank.max() <= M).mean())) for M in (50, 100, 200, 500, 1000, 2000)}, "(prefilter size: % of substitutes kept, % of applications with all kept)")
    print("=" * 30, f"[{k}] B coverage")
    def count(vv, thr):   # thr: None, a number, or a dict band -> number
        if thr is None:
            w = vv
        elif isinstance(thr, dict):
            w = vv[vv.s.values >= vv.band.map(thr).astype(float).values]
        else:
            w = vv[vv.s >= thr]
        return w, w.groupby("project_num").size().reindex(FIN.project_num.values).fillna(0).astype(int)
    specs = [("no threshold", None)] + [(f"p{p} of same-section pairs", cal[k][p]) for p in (50, 75, 90, 95)] + [(f"p{p}, within the band of the co-PI's papers", calb[k][p]) for p in (75, 90, 95)]
    for lab, vv in (("broad", v), ("core", vc)):
        rows = []
        for sl, thr in specs:
            w, n = count(vv, thr)
            c = pd.cut(n, [-1, 0, 1, 5, 9, 10**6], labels=["0", "1", "2-5", "6-9", "10 or more"]).value_counts().reindex(["0", "1", "2-5", "6-9", "10 or more"])
            rows.append((sl, *c.values, pct((n == 0).mean()), pct((n >= 10).mean())))
        print(f"  {lab} list: applications by number of eligible substitutes")
        print(pd.DataFrame(rows, columns=["threshold", "0", "1", "2-5", "6-9", "10 or more", "% none", "% ten"]).to_string(index=False))
    print("  scale across applications (broad): % with no substitute | % with ten, by the co-PI's papers and by due years")
    rows = []
    for sl, thr in specs[1:]:
        w, n = count(v, thr)
        n = pd.Series(n.values, index=FIN.index)
        rows.append((sl, *(f"{pct((n[FIN.band == b] == 0).mean())} | {pct((n[FIN.band == b] >= 10).mean())}" for b in BLAB), *(f"{pct((n[FIN.yrg == y] == 0).mean())} | {pct((n[FIN.yrg == y] >= 10).mean())}" for y in ["2013-16", "2017-19", "2020-22", "2023-25"])))
    print(pd.DataFrame(rows, columns=["threshold", *BLAB, "2013-16", "2017-19", "2020-22", "2023-25"]).to_string(index=False))
    for sl, thr in [("no threshold", None), ("p75", cal[k][75]), ("p95", cal[k][95])]:
        for lab, vv in (("broad", v), ("core", vc)):
            w, n = count(vv, thr)
            w = w.copy(); w["r2"] = w.groupby("project_num").cumcount() + 1
            w["unit"] = w.cid + "|" + w.mk.astype(str)
            print(f"  {lab}, {sl}: k -> distinct scientists, institutions, units; slots:", {r_: (int(w.pi_id[w.r2 <= r_].nunique()), int(w.cid[w.r2 <= r_].nunique()), int(w.unit[w.r2 <= r_].nunique()), int((w.r2 <= r_).sum())) for r_ in RK})
            if lab == "broad":
                w10 = w[w.r2 <= 10]
                si = w10.cid == w10.copi_cid
                per = w10.assign(si=si).groupby("project_num").agg(n=("si", "size"), n_same=("si", "sum")).reindex(FIN.project_num.values)
                print(f"    top 10: no substitute {int(per.n.isna().sum())} | substitutes but none at an institution other than the observed co-PI's {int((per.n_same == per.n).sum())} | at least one elsewhere {int((per.n_same < per.n).sum())}"
                      f" | school: one-unit institution {pct((w10.st == 3).mean())}%, from own records {pct((w10.st == 2).mean())}%, not known {pct(w10.st.isin([0, 1]).mean())}%")
    pd.Series({f"c{p}": x for p, x in cal[k].items()}).to_csv(f"{T}/diag/caliper_{k}.csv")

print("\n" + "=" * 30, "B the observed co-PI and the funding rule (final applications)")
print("  meets the broad list", int(FIN.copi_broad.sum()), "| the R01-equivalent list", int(FIN.copi_r01eq.sum()), "| the core list", int(FIN.copi_core.sum()), "| neither", int((~FIN.copi_broad.astype(bool)).sum()), "| of", len(FIN))
print("=" * 30, "C time zero: where the observed co-PI's own award records fall, and what fixed the institution")
gp = pd.read_parquet(f"{W}/copi/copi_gap.parquet", columns=["project_num", "copi_id", "cat", "gap_days"]).drop_duplicates(["project_num", "copi_id"])
X = AP.merge(gp, left_on=["project_num", "copi"], right_on=["project_num", "copi_id"], how="left")
X["cat"] = X["cat"].fillna("(no row)")
X["rule_same"] = (X.lab_rule_cid.fillna("") != "") & (X.lab_rule_cid == X.copi_cid)
X["rule_other"] = (X.lab_rule_cid.fillna("") != "") & (X.lab_rule_cid != X.copi_cid)
for lab, d in (("all applications with one outside co-PI", X), ("final applications", X[X.project_num.isin(set(FIN.project_num))])):
    print(" ", lab, len(d))
    print(d.groupby("cat").agg(n=("copi", "size"), equals_pre_due_rule=("rule_same", "sum"), rule_gives_another=("rule_other", "sum"), high_confidence=("lab_confidence", lambda s: int((s == "high").sum())),
        medium=("lab_confidence", lambda s: int((s == "medium").sum())), reviewed_by_hand=("lab_source_B", lambda s: int(s.fillna("").str.contains("reviewed").sum())), gap_days_median=("gap_days", "median")).to_string())
    print("   institution equals the pre-due award rule:", int(d.rule_same.sum()), "| source:", d.lab_source_B.value_counts().to_dict(), "| confidence:", d.lab_confidence.value_counts().to_dict())
print("=" * 30, "C award-eligible scientists with and without an author record, by due year (percent of rows)")
CD["yr"] = pd.to_datetime(CD.due).dt.year
CD["added"] = CD.pi_id.isin(NEW)
z = CD.groupby("yr").agg(rows=("pi_id", "size"), linked=("linked", "mean"), added=("added", "mean"))
z["first_build"] = z.linked - z.added
z["not_linked"] = 1 - z.linked
z["linked_core"] = CD[CD.core == 1].groupby("yr").linked.mean()
z["linked_other"] = CD[CD.core == 0].groupby("yr").linked.mean()
z["share_other"] = CD.groupby("yr").core.apply(lambda s: (s == 0).mean())
z["usable"] = CD.assign(u=CD.linked & (CD.n_pap >= 5) & (CD.n_pap <= 300)).groupby("yr").u.mean()
print(pd.concat([z[["rows"]], (100 * z.drop(columns="rows")).round(1)], axis=1).to_string())
print("  all rows: linked", pct(CD.linked.mean()), "% | added", pct(CD.added.mean()), "% | persons", CD.pi_id.nunique(), "linked", CD.pi_id[CD.linked].nunique(), "added", CD.pi_id[CD.added].nunique(),
      "| of linked rows: at least 5 papers", pct((CD.n_pap[CD.linked] >= 5).mean()), "% | over 300 papers", pct((CD.n_pap[CD.linked] > 300).mean()), "% | institution on the list", pct((CD.cid[CD.linked].fillna("") != "").mean()), "%")
print("=" * 30, "C candidates' records before the due date, by due year")
CD["gap"] = (pd.to_datetime(CD.due) - pd.to_datetime(CD.last_record)).dt.days
u = CD[CD.linked & (CD.n_pap >= 5) & (CD.n_pap <= 300)]
print(u.groupby("yr").agg(rows=("pi_id", "size"), only_non_core=("core", lambda s: pct((s == 0).mean())), off_list=("cid", lambda s: pct((s.fillna("") == "").mean())), school_unknown=("st", lambda s: pct(s.isin([0, 1]).mean())),
    gap_median=("gap", "median"), gap_p90=("gap", lambda s: int(s.quantile(.9))), gap_over_2y=("gap", lambda s: pct((s > 730).mean())), papers_median=("n_pap", "median")).to_string())
FIN[["project_num"]].to_parquet(f"{T}/diag/final_apps.parquet", index=False)
