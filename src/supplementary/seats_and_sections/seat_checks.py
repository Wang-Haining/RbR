"""The outcome of the seat scripts against that of the main comparison, and the share of recruitment inside the institutions at risk. Writes
seat_checks.csv."""

# ruff: noqa: B905, E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

day = lambda s: s.to_numpy().astype("datetime64[D]")
Y1 = np.timedelta64(365, "D")
a = pd.read_parquet(TABLES / "apps.parquet", columns=["project_num", "code", "due", "cid", "ext"])
a = a[a["cid"] != ""]
G = groups()
hit = (
    a[["project_num", "ext"]]
    .explode("ext")
    .dropna(subset=["ext"])
    .rename(columns={"ext": "cid"})
    .assign(p2=1)
)
B = M.compared(pd.read_parquet(OUT / "use_exante/due.parquet"))
u = (
    B.groupby(["project_num", "cid"])
    .agg(hit=("hit", "max"), hit_inst=("hit_inst", "max"))
    .reset_index()
    .merge(hit, on=["project_num", "cid"], how="left")
)
u["p2"] = u["p2"].fillna(0)
rows = [
    ("institutions of test B, by application", len(u)),
    ("with a co-PI there in test B's column by institution", int(u["hit_inst"].sum())),
    ("with a co-PI there in the outcome of P2", int(u["p2"].sum())),
    ("disagreements", int((u["p2"] != u["hit_inst"]).sum())),
    ("units of test B with a co-PI, listed and former", int(B["hit"].sum())),
]
pos = pd.read_parquet(TABLES / "pos.parquet", columns=["when", "cid", "srg_key", "activity"])
pos["g"] = pos["srg_key"].map(G)
pos["d"] = day(pos["when"])
r1 = pos[pos["activity"].isin(["R01", "R37"])]
h = hit.merge(a[["project_num", "code", "due"]], on="project_num")
h["g"] = h["code"].map(G)
h["T"] = day(h["due"])


def covered(tab, key):
    ix = (
        {k: np.sort(v.to_numpy()) for k, v in tab.dropna(subset=["g"]).groupby(key)["d"]}
        if "g" in key
        else {k: np.sort(v.to_numpy()) for k, v in tab.groupby(key[0])["d"]}
    )
    out = []
    for g, c, t in zip(h["g"], h["cid"], h["T"].to_numpy().astype("datetime64[D]")):
        v = ix.get((g, c) if "g" in key else c)
        out.append(v is not None and bool(((v < t) & (v >= t - 5 * Y1)).any()))
    return np.array(out)


g5, any5 = covered(r1, ["g", "cid"]), covered(pos, ["cid"])
rows += [
    ("recruitments, application by institution", len(h)),
    (
        "% from institutions with an R01 or R37 through the lineage group in the five years before T",
        100 * g5.mean(),
    ),
    ("% from institutions with any award record in the five years before T", 100 * any5.mean()),
]
R = pd.DataFrame(rows, columns=["item", "value"])
R.to_csv(RESULTS / "seat_checks.csv", index=False)
print(R.round(2).to_string())
