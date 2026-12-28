"""The similarity floor: percentiles of the similarity between two scientists funded through the same study section, by the number of papers of the
first and by due years (16 cells), stored at full precision; and coverage when the floor is applied as printed (four decimals).
Aggregates only; no roster outcome or review outcome is read.

    uv run python -I floor_round.py   ->  diag/floor_cells_mq.csv
"""
import glob, os
import numpy as np, pandas as pd

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 60)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T
rd = lambda p: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{T}/simf/{p}-*.parquet"))], ignore_index=True)
TOP, APS, REF = rd("top"), rd("apps"), rd("ref")
CD = pd.read_parquet(f"{T}/tab/cands.parquet")
CD["dday"] = pd.to_datetime(CD["due"]).values.astype("datetime64[D]").astype(np.int64)
AP = pd.read_parquet(f"{T}/tab/apps.parquet").merge(APS, on="project_num", how="left")
FINP = set(pd.read_parquet(f"{T}/diag/final_apps.parquet").project_num)
FIN = AP[AP.project_num.isin(FINP)].copy().reset_index(drop=True)
assert len(FIN) == len(FINP) and FIN.scored.all()
Q = [.05, .25, .5, .75, .95]
qq = lambda x, q=Q: [round(float(v), 3) for v in np.quantile(np.asarray(x, dtype=float), q)] if len(x) else []
pct = lambda x: round(100 * float(x), 1)
RK = [1, 3, 5, 10, 20, 50]
BANDS, BLAB = [4, 9, 19, 49, 300], ["5-9", "10-19", "20-49", "50-300"]
YB, YLAB = [2012, 2016, 2019, 2022, 2026], ["2013-16", "2017-19", "2020-22", "2023-25"]
FIN["band"] = pd.cut(FIN.n_q, BANDS, labels=BLAB).astype(str)
FIN["yrg"] = pd.cut(pd.to_datetime(FIN.due).dt.year, YB, labels=YLAB).astype(str)
REF["band"] = pd.cut(REF.n_q, BANDS, labels=BLAB).astype(str)
REF["yrg"] = pd.cut(REF.dday.values.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970, YB, labels=YLAB).astype(str)
SAME = REF[REF.kind == "same"]
print("final applications", len(FIN), "| same-section pairs", len(SAME))
print("pairs left with fewer than three papers on a side after joint papers are removed (per application): total", int(FIN.n_undefined.sum()), "| max", int(FIN.n_undefined.max()), "| applications with any", int((FIN.n_undefined > 0).sum()),
      "| candidates per application: min", int(FIN.n_elig.min()), "median", int(FIN.n_elig.median()), "| on the institution list: min", int(FIN.n_elig_canon.min()), "median", int(FIN.n_elig_canon.median()))
print("co-PI paper counts in the final applications: exactly 5:", int((FIN.n_q == 5).sum()), "| 6-9:", int(FIN.n_q.between(6, 9).sum()), "| quantiles", qq(FIN.n_q))
print("same-section pairs per cell (band x due years):")
print(SAME.groupby(["band", "yrg"]).size().unstack().reindex(BLAB)[YLAB].to_string())

key = FIN[["project_num", "dday", "copi_cid", "app_cid", "n_q", "band", "yrg"]]
t = TOP.merge(key, on="project_num").merge(CD[["dday", "pi_id", "core", "cid", "st", "mk", "n_pap"]], on=["dday", "pi_id"], how="left")
t["canon"] = t.cid.fillna("") != ""
pool = CD[CD.linked & (CD.n_pap >= 5) & (CD.n_pap <= 300)]
dec = float(np.quantile(pool.n_pap, .9))

def ranked(meas, core=False):
    v = t[(t.measure == meas) & t.canon & ((t.core == 1) if core else True)].sort_values(["project_num", "rank"]).copy()
    v["r"] = v.groupby("project_num").cumcount() + 1
    return v

def thr_of(meas, kind, p):
    if kind == "global":
        x = float(np.quantile(SAME[meas].dropna(), p / 100)); return lambda d: np.full(len(d), x)
    if kind == "band":
        m = SAME.groupby("band")[meas].quantile(p / 100).to_dict(); return lambda d: d.band.map(m).astype(float).values
    if kind == "band x years":
        m = SAME.groupby(["band", "yrg"])[meas].quantile(p / 100).to_dict(); return lambda d: np.array([m[(b, y)] for b, y in zip(d.band.values, d.yrg.values)], dtype=float)
    if kind == "years":
        m = SAME.groupby("yrg")[meas].quantile(p / 100).to_dict(); return lambda d: d.yrg.map(m).astype(float).values
    raise ValueError(kind)

def count(vv, f):
    w = vv[vv.s.values >= f(vv)] if f is not None else vv
    return w, w.groupby("project_num").size().reindex(FIN.project_num.values).fillna(0).astype(int)


# ---- the 16 cells of the recommended floor (mq, 75th percentile, band x due years) at full precision, and the other percentiles
rows = []
for p in (50, 75, 90, 95):
    m = SAME.groupby(["band", "yrg"])["mq"].quantile(p / 100)
    for (b, y), x in m.items():
        rows.append((p, b, y, float(x), round(float(x), 4)))
C = pd.DataFrame(rows, columns=["percentile", "band", "years", "value", "printed"])
C.to_csv(f"{T}/diag/floor_cells_mq.csv", index=False, float_format="%.17g")
B = pd.read_csv(f"{T}/diag/floor_cells_mq.csv")
print("stored values read back equal the computed ones exactly:", bool((B.value.values == C.value.values).all()))
print("floor cells written:", len(C), "| largest distance between a value and its four-decimal print:", f"{(C.value - C.printed).abs().max():.6f}")
vv = ranked("mq", False)
def buckets(n):
    c = pd.cut(n, [-1, 0, 1, 5, 9, 10**6], labels=["0", "1", "2-5", "6-9", "10 or more"]).value_counts().reindex(["0", "1", "2-5", "6-9", "10 or more"])
    return [int(x) for x in c.values]
for p in (75, 95):
    m = SAME.groupby(["band", "yrg"])["mq"].quantile(p / 100).to_dict()
    exact = lambda d, m=m: np.array([m[(b, y)] for b, y in zip(d.band.values, d.yrg.values)], dtype=float)
    shown = lambda d, m=m: np.array([round(float(m[(b, y)]), 4) for b, y in zip(d.band.values, d.yrg.values)], dtype=float)
    w0, n0 = count(vv, exact); w1, n1 = count(vv, shown)
    t0 = w0.groupby("project_num").head(10); t1 = w1.groupby("project_num").head(10)
    s0 = t0.groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num.values); s1 = t1.groupby("project_num").pi_id.apply(frozenset).reindex(FIN.project_num.values)
    e = frozenset()
    diff = sum(1 for a, b in zip(s0.values, s1.values) if (a if isinstance(a, frozenset) else e) != (b if isinstance(b, frozenset) else e))
    own0 = float((FIN["self_mq"].values >= exact(FIN)).mean()); own1 = float((FIN["self_mq"].values >= shown(FIN)).mean())
    print(f"percentile {p}: floor as computed {buckets(n0)} | floor as printed (four decimals) {buckets(n1)} | applications whose ten substitutes differ {diff} | slots {len(t0)} and {len(t1)} | own other half passes {100 * own0:.1f}% and {100 * own1:.1f}%")
    near = int(((vv.s.values >= np.minimum(exact(vv), shown(vv))) & (vv.s.values < np.maximum(exact(vv), shown(vv)))).sum())
    print(f"   candidate rows (among the stored most similar) between the two versions of the floor: {near}")
x = float(np.quantile(SAME["mq"].dropna(), .75))
print(f"one number: as computed {x:.10f} | printed {round(x, 4)}")
