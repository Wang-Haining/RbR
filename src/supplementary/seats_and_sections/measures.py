"""Funding and field measures of every institution in a table of units.

One row per application, institution and school unit (project_num, cid, um), measured before the due date T.

    uv run python -I src/supplementary/seats_and_sections/measures.py UNITS OUT SHARD SHARDS     # names of tables in TABLES; UNITS from section_units.py
    uv run python -I src/supplementary/seats_and_sections/measures.py                            # the institutions of the main comparison

The main comparison takes its measures from src/use_exante/history_measures.py."""

# ruff: noqa: B905, E402, E731, F403, F405, I001

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
import pyarrow.parquet as pq
import school_units as su

Y1, D1 = np.timedelta64(365, "D"), np.timedelta64(1, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")
U = M.compared(pd.read_parquet(OUT / "use_exante/records/due_all_funded.parquet"))
B = M.compared(pd.read_parquet(OUT / "use_exante/due.parquet"))
K = pd.concat([U, B])[["project_num", "cid", "um"]].drop_duplicates().reset_index(drop=True)
ARG = sys.argv[1:]
if ARG:
    K = (
        pd.read_parquet(TABLES / ARG[0], columns=["project_num", "cid", "um", "code2"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    K = K[pd.factorize(K["project_num"], sort=True)[0] % int(ARG[3]) == int(ARG[2])].reset_index(drop=True)
a = pd.read_parquet(
    TABLES / "apps.parquet", columns=["project_num", "core", "code", "due", "pi_id", "cid"]
).set_index("project_num")
a["T"] = day(a["due"])
G = groups()
K["T"], K["code"], K["pi"], K["core"] = (K["project_num"].map(a[c]) for c in ("T", "code", "pi_id", "core"))
K["T"] = day(K["T"])
K["g"] = K["code"].map(G)
print("units", len(K), "applications", K["project_num"].nunique())

# ---- award records with the school of the record
dept = pd.read_parquet(OUT / "dept_rule/pi_dept.parquet")
SC = su.Schools(dept)
multi = SC.multi
rec = SC.records[["pi_id", "cid", "fy", "m"]]
mask = (
    rec[rec["m"] > 0]
    .groupby(["pi_id", "cid", "fy"])["m"]
    .agg(lambda s: int(np.bitwise_or.reduce(s.to_numpy())))
)
X = pd.read_parquet(
    TABLES / "exporter.parquet", columns=["fy", "cid", "pi_id", "core", "type", "sub", "total_cost", "school"]
)
X = X[(X["cid"] != "") & ~X["sub"]].copy()
X["m"] = X["school"].str.upper().map(su.AWARD_MASK).fillna(0).astype(np.int64)
by = {
    c: (
        v["fy"].to_numpy(),
        v["m"].to_numpy(),
        v["core"].astype("category").cat.codes.to_numpy(),
        v["pi_id"].to_numpy(),
        v["total_cost"].fillna(0).to_numpy(),
        v["type"].isin(["1", "2"]).to_numpy(),
    )
    for c, v in X.groupby("cid")
}
ts = pd.DatetimeIndex(K["T"])
K["last"] = np.where(ts.month >= 10, ts.year, ts.year - 1)
sub = lambda c, um: c in multi and um and um != su.ALL
cache = {}


def strength(c, um, last):
    key = (c, um if sub(c, um) else 0, last)
    if key not in cache:
        v = by.get(c)
        if v is None:
            cache[key] = (0, 0, 0, 0.0, 0, 0)
            return cache[key]
        ok = (v[1] & um) > 0 if sub(c, um) else np.ones(len(v[0]), bool)
        w = lambda lo, hi: ok & (v[0] >= lo) & (v[0] <= hi)
        w1, w0 = w(last - 2, last), w(last - 5, last - 3)
        cache[key] = (
            len(np.unique(v[2][w1])),
            len(np.unique(v[2][w0])),
            len(np.unique(v[3][w1])),
            float(v[4][w1].sum()),
            len(np.unique(v[2][w1 & v[5]])),
            int(w1.sum()),
        )
    return cache[key]


Q = K[["cid", "um", "last"]].drop_duplicates()
S = np.array([strength(*q) for q in Q.itertuples(index=False)])
for i, n in enumerate(("projects", "projects_before", "pis", "cost", "new_projects", "records")):
    Q[n] = S[:, i]
K = K.merge(Q, on=["cid", "um", "last"], how="left")

# ---- investigators in the field: new and renewal awards through the section and through its review group
pos = pd.read_parquet(
    TABLES / "pos.parquet", columns=["pi_id", "fy", "when", "cid", "srg_key", "activity", "project_num"]
)
pos["d"] = day(pos["when"])
pos["g"] = pos["srg_key"].map(G)
pos["r01"] = pos["activity"].isin(["R01", "R37"])
pos["m"] = [mask.get(k, 0) for k in zip(pos["pi_id"], pos["cid"], pos["fy"])]
ros = pd.read_parquet(TABLES / "rosters.parquet")
ros = ros[~ros["temp"]].merge(pd.read_parquet(TABLES / "rev_pi.parquet"), on="person")
ros["d"] = day(ros["date"])
sat = {c: (v["d"].to_numpy(), v["pi_id"].to_numpy()) for c, v in ros.groupby("code")}


def members(c, T):
    v = sat.get(c)
    return set() if v is None else set(v[1][(v[0] < T) & (v[0] >= T - 3 * Y1)].tolist())


P = pos.dropna(subset=["g"])
pc = {k: v for k, v in P.groupby("srg_key")}
pg = {k: v for k, v in P.groupby("g")}
R = {
    n: np.zeros(len(K), int)
    for n in (
        "sec_pis",
        "sec_pis_x",
        "grp_pis",
        "grp_pis_x",
        "sec_r01",
        "grp_r01",
        "sec_r01_lag",
        "grp_r01_lag",
    )
}
for (c, T), ix in K.groupby(["code", "T"]).indices.items():
    T = np.datetime64(T, "D")
    mem = members(c, T)
    g = G[c]
    k = K.iloc[ix]
    for tab, pre in ((pc.get(c), "sec"), (pg.get(g), "grp")):
        if tab is None:
            continue
        w1 = tab[(tab["d"] < T) & (tab["d"] >= T - 5 * Y1)]
        w2 = tab[tab["r01"] & (tab["d"] < T - 3 * Y1) & (tab["d"] >= T - 8 * Y1)]
        A1 = {
            q: (v["pi_id"].to_numpy(), v["m"].to_numpy(), v["r01"].to_numpy()) for q, v in w1.groupby("cid")
        }
        A2 = {q: (v["pi_id"].to_numpy(), v["m"].to_numpy()) for q, v in w2.groupby("cid")}
        for i, q, um, pi in zip(ix, k["cid"], k["um"], k["pi"]):
            v = A1.get(q)
            if v is not None:
                ok = (v[0] != pi) & ((v[1] & um) > 0 if sub(q, um) else True)
                who = set(v[0][ok].tolist())
                R[f"{pre}_pis"][i] = len(who)
                R[f"{pre}_pis_x"][i] = len(who - mem)
                R[f"{pre}_r01"][i] = len(set(v[0][ok & v[2]].tolist()))
            v = A2.get(q)
            if v is not None:
                ok = (v[0] != pi) & ((v[1] & um) > 0 if sub(q, um) else True)
                R[f"{pre}_r01_lag"][i] = len(set(v[0][ok].tolist()))
for n, v in R.items():
    K[n] = v
if ARG:  # investigators funded through the second study section
    n2 = np.zeros(len(K), int)
    for (c, T), ix in K.groupby(["code2", "T"]).indices.items():
        tab = pc.get(c)
        T = np.datetime64(T, "D")
        if tab is None:
            continue
        w1 = tab[(tab["d"] < T) & (tab["d"] >= T - 5 * Y1)]
        A1 = {q: (v["pi_id"].to_numpy(), v["m"].to_numpy()) for q, v in w1.groupby("cid")}
        k = K.iloc[ix]
        for i, q, um, pi in zip(ix, k["cid"], k["um"], k["pi"]):
            v = A1.get(q)
            if v is not None:
                n2[i] = len(set(v[0][(v[0] != pi) & ((v[1] & um) > 0 if sub(q, um) else True)].tolist()))
    K["sec2_pis"] = n2
print("field counts done")

# ---- the 200 earlier R01 and R37 awards closest in text to the application, and how many are held at the institution
rows = pos[pos["r01"]].drop_duplicates("project_num").reset_index(drop=True)
rows["core"] = rows["project_num"].str.extract(r"([A-Z]\d\d[A-Z]{2}\d{6})", expand=False)


def near(E, idx_pool, idx_app, lagged, name, NN=200):
    """E: unit vectors (dense array or sparse matrix); idx_pool: row of E for each row of `rows`; idx_app: row of E for each application."""
    out, outx, depth = np.zeros(len(K), int), np.zeros(len(K), int), {}
    d, cid, pi, m, core = (
        rows["d"].to_numpy(),
        rows["cid"].to_numpy(),
        rows["pi_id"].to_numpy(),
        rows["m"].to_numpy(),
        rows["core"].to_numpy(),
    )
    for T, ix in K.groupby("T").indices.items():
        T = np.datetime64(T, "D")
        hi, lo = (T - 3 * Y1, T - 8 * Y1) if lagged else (T, T - 5 * Y1)
        pool = np.flatnonzero((d < hi) & (d >= lo) & (idx_pool >= 0))
        k = K.iloc[ix]
        ap = k["project_num"].unique()
        ap = [p for p in ap if idx_app.get(p, -1) >= 0]
        if not len(pool) or not ap:
            continue
        PV, AV = E[idx_pool[pool]], E[[idx_app[p] for p in ap]]
        sim = AV @ PV.T
        sim = np.asarray(sim.todense()) if hasattr(sim, "todense") else sim
        inv = k.groupby("project_num").indices
        for r_, p in enumerate(ap):
            s = sim[r_].copy()
            s[core[pool] == a.at[p, "core"]] = -9
            top = pool[np.argpartition(-s, min(NN, len(s) - 1))[:NN]]
            mem = members(a.at[p, "code"], T)
            depth[p] = len(pool)
            tc, tm, isx = cid[top], m[top], np.array([q in mem for q in pi[top]])
            for i in inv[p]:
                c, um = k["cid"].iat[i], k["um"].iat[i]
                ok = tc == c
                if sub(c, um):
                    ok &= (tm & um) > 0
                out[ix[i]] = ok.sum()
                outx[ix[i]] = (ok & ~isx).sum()
    K[name], K[name + "_x"], K[name + "_pool"] = out, outx, K["project_num"].map(depth).fillna(0).astype(int)
    print(name, "done", flush=True)


t = pq.read_table(TABLES / "app_vectors.parquet")
ids = t.column("id").to_pylist()
E = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
at = {p: i for i, p in enumerate(ids)}
E -= E.mean(0)
E /= np.linalg.norm(E, axis=1, keepdims=True)
near(E, np.array([at.get(p, -1) for p in rows["project_num"]]), at, False, "near200")
if ARG:
    K.drop(columns=["pi", "core", "T"]).to_parquet(TABLES / ARG[1], index=False)
    print("written", len(K))
    sys.exit()
from sklearn.feature_extraction.text import TfidfVectorizer

rc = pd.read_parquet(TABLES / "rcdc_terms.parquet")
rc["pref_terms"] = rc["pref_terms"].map(lambda v: v if isinstance(v, str) else "")
rc = (
    rc[rc["project_num"].isin(set(rows["project_num"]) | set(K["project_num"])) & (rc["pref_terms"] != "")]
    .drop_duplicates("project_num")
    .reset_index(drop=True)
)
V = (
    TfidfVectorizer(
        tokenizer=lambda s: [q.strip() for q in s.split(";") if q.strip()],
        token_pattern=None,
        lowercase=True,
        min_df=5,
        max_df=0.2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    .fit_transform(rc["pref_terms"])
    .tocsr()
)
at = {p: i for i, p in enumerate(rc["project_num"])}
print("terms", V.shape)
ip = np.array([at.get(p, -1) for p in rows["project_num"]])
near(V, ip, at, False, "terms200")
near(V, ip, at, True, "terms200_lag")
K["T"] = K["T"].astype("datetime64[s]")
K.drop(columns=["pi", "core"]).to_parquet(TABLES / "measures.parquet", index=False)
old = pd.read_parquet(OUT / "use_exante/records/unit_records.parquet").drop_duplicates(
    ["project_num", "cid", "um"]
)
z = K.merge(old, on=["project_num", "cid", "um"])
print(
    "against the stored columns of test B:",
    len(z),
    "| records equal",
    float((z["records"] == z["awards_3y"]).mean()),
    "| section investigators equal",
    float((z["sec_pis"] == z["section_pis_unit"]).mean()),
    "correlation",
    round(float(np.corrcoef(z["sec_pis"], z["section_pis_unit"])[0, 1]), 4),
)
