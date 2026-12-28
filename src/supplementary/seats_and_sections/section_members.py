"""Field measures of the table of institutions without the reviewers of either section.

    uv run python -I src/supplementary/seats_and_sections/section_members.py K [K ...]

The section measures of measures.py count awards held by the sections' own reviewers, which a listed institution has by construction. Here everyone
who held a standing seat on the actual or on the other section in the three years before the due date T is left out. Writes
tables/section_members_K.parquet (project_num, cid, um, sec_x, sec2_x, grp_x)."""

# ruff: noqa: B905, E731, F403, F405, I001

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
import school_units as su

Y1 = np.timedelta64(365, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")
G = groups()
a = pd.read_parquet(TABLES / "apps.parquet", columns=["project_num", "code", "due", "pi_id"]).set_index(
    "project_num"
)
dept = pd.read_parquet(OUT / "dept_rule/pi_dept.parquet")
SC = su.Schools(dept)
multi = SC.multi
rec = SC.records[["pi_id", "cid", "fy", "m"]]
mask = (
    rec[rec["m"] > 0]
    .groupby(["pi_id", "cid", "fy"])["m"]
    .agg(lambda s: int(np.bitwise_or.reduce(s.to_numpy())))
)
pos = pd.read_parquet(TABLES / "pos.parquet", columns=["pi_id", "fy", "when", "cid", "srg_key"])
pos["d"] = day(pos["when"])
pos["g"] = pos["srg_key"].map(G)
pos["m"] = [mask.get(k, 0) for k in zip(pos["pi_id"], pos["cid"], pos["fy"])]
pos = pos.dropna(subset=["g"])
ros = pd.read_parquet(TABLES / "rosters.parquet")
ros = ros[~ros["temp"]].merge(pd.read_parquet(TABLES / "rev_pi.parquet"), on="person")
ros["d"] = day(ros["date"])
sat = {c: (v["d"].to_numpy(), v["pi_id"].to_numpy()) for c, v in ros.groupby("code")}
arr = lambda v: (v["d"].to_numpy(), v["cid"].to_numpy(), v["pi_id"].to_numpy(), v["m"].to_numpy())
pc = {k: arr(v) for k, v in pos.groupby("srg_key")}
pg = {k: arr(v) for k, v in pos.groupby("g")}
sub = lambda c, um: c in multi and um and um != su.ALL


def members(c, T):
    v = sat.get(c)
    return np.array([]) if v is None else np.unique(v[1][(v[0] < T) & (v[0] >= T - 3 * Y1)])


for k in map(int, sys.argv[1:]):
    K = (
        pd.read_parquet(TABLES / f"section_units_{k}.parquet", columns=["project_num", "cid", "um", "code2"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    K["T"], K["code"], K["pi"] = (
        K["project_num"].map(a["due"]),
        K["project_num"].map(a["code"]),
        K["project_num"].map(a["pi_id"]),
    )
    K["T"] = day(K["T"])
    out = {n: np.zeros(len(K), int) for n in ("sec_x", "sec2_x", "grp_x")}
    cid, um, pi = K["cid"].to_numpy(), K["um"].to_numpy(), K["pi"].to_numpy()
    for (c, c2, T), ix in K.groupby(["code", "code2", "T"]).indices.items():
        T = np.datetime64(T, "D")
        mem = np.union1d(members(c, T), members(c2, T))
        for name, v in (("sec_x", pc.get(c)), ("sec2_x", pc.get(c2)), ("grp_x", pg.get(G.get(c)))):
            if v is None:
                continue
            w = (v[0] < T) & (v[0] >= T - 5 * Y1) & ~np.isin(v[2], mem)
            f = pd.DataFrame({"cid": v[1][w], "p": v[2][w], "m": v[3][w]})
            q = {i: (z["p"].to_numpy(), z["m"].to_numpy()) for i, z in f.groupby("cid")}
            for i in ix:
                z = q.get(cid[i])
                if z is None:
                    continue
                ok = z[0] != pi[i]
                if sub(cid[i], um[i]):
                    ok &= (z[1] & um[i]) > 0
                out[name][i] = len(np.unique(z[0][ok]))
    K = K.assign(**out)[["project_num", "cid", "um", "sec_x", "sec2_x", "grp_x"]]
    K.to_parquet(TABLES / f"section_members_{k}.parquet")
    print(k, len(K), K[["sec_x", "sec2_x", "grp_x"]].mean().round(3).to_dict(), flush=True)
