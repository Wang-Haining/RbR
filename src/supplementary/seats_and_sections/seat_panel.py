"""One regression over all institutions at risk, study sections and rounds.

Recruitment per eligible application on being recently listed, with effects for institution by section and section by round; then also for
institution by round, which compares the same institution in the same round across sections; then for institution by review group by round, which
compares it only with the other sections of the same review group. Weighted by eligible applications; t intervals with clustering by review group and
two-way with institution. Writes seat_panel.csv."""

# ruff: noqa: B023, B905, E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
from scipy import stats

day = lambda s: s.to_numpy().astype("datetime64[D]")
Y1, D1 = np.timedelta64(365, "D"), np.timedelta64(1, "D")
G = groups()
a = pd.read_parquet(
    TABLES / "apps.parquet", columns=["project_num", "code", "due", "cyc", "cyc_year", "cid", "ext"]
)
a = a[a["cid"] != ""].copy()
a["T"] = day(a["due"])
a["r"] = 3 * a["cyc_year"] + a["cyc"].map({2: 0, 6: 1, 10: 2})
a["g"] = a["code"].map(G)
ros = pd.read_parquet(TABLES / "rosters.parquet")
ros["d"] = day(ros["date"])
start = ros.groupby("code")["d"].min().to_dict()
st = ros[~ros["temp"]].copy()
one = (
    st[st["cid"] != ""]
    .groupby(["code", "person"])["cid"]
    .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
)
b = st["cid"] == ""
st.loc[b, "cid"] = [one.get(k, "") for k in zip(st.loc[b, "code"], st.loc[b, "person"])]
seat = {
    k: np.sort(v.to_numpy().astype("datetime64[D]"))
    for k, v in st[st["cid"] != ""].groupby(["code", "cid"])["d"]
}
a = a[
    [
        t >= np.datetime64(start[c], "D") + Y1 if c in start else False
        for c, t in zip(a["code"], a["T"].to_numpy().astype("datetime64[D]"))
    ]
]
pos = pd.read_parquet(TABLES / "pos.parquet", columns=["pi_id", "when", "cid", "srg_key", "activity"])
pos = pos[pos["activity"].isin(["R01", "R37"])]
pos["g"] = pos["srg_key"].map(G)
pos["d"] = day(pos["when"])
pos = pos.dropna(subset=["g"])
C = pd.read_parquet(TABLES / "copis.parquet")
C = C[(C["cid_app"] != "") & C["outside"]].merge(a[["project_num", "code", "r"]], on="project_num")
sat = (
    st[["code", "person"]]
    .drop_duplicates()
    .merge(pd.read_parquet(TABLES / "rev_pi.parquet"), on="person")[["code", "pi_id"]]
    .drop_duplicates()
    .assign(sat=1)
)
C = C.merge(sat, on=["code", "pi_id"], how="left")
C["other"] = C["sat"].isna()
H = C.groupby(["project_num", "code", "r", "cid"])["other"].max().reset_index()
H = H.groupby(["code", "r", "cid"]).agg(hits=("other", "size"), others=("other", "sum"))
P = []
for c, A in a.groupby("code"):
    first = A["T"].min()
    first = np.datetime64(first, "D")
    g = G[c]
    pp = pos[(pos["g"] == g) & (pos["d"] < first) & (pos["d"] >= first - 5 * Y1)]
    ids = sorted(pp["cid"].unique())
    if A["r"].nunique() < 4:
        continue
    for i in ids:
        v = seat.get((c, i))
        t = A["T"].to_numpy().astype("datetime64[D]")
        q = np.searchsorted(v, t) if v is not None else None
        on = (q > 0) & (v[np.maximum(q - 1, 0)] >= t - Y1) if v is not None else np.zeros(len(A), bool)
        el = (A["cid"] != i).to_numpy()
        z = pd.DataFrame({"r": A["r"].to_numpy(), "el": el, "on": on & el}).groupby("r").sum()
        z["code"], z["cid"], z["g"] = c, i, g
        P.append(z.reset_index())
P = pd.concat(P, ignore_index=True)
P = (
    P[P["el"] > 0]
    .merge(H.reset_index(), on=["code", "r", "cid"], how="left")
    .fillna({"hits": 0, "others": 0})
)
P["D"] = P["on"] / P["el"]
w = P["el"].to_numpy(float)
print(
    "cells",
    len(P),
    "applications by institution",
    int(w.sum()),
    "| listed share",
    round(float((P["on"].sum()) / w.sum()), 3),
    "| recruitments",
    int(P["hits"].sum()),
)
fe = {
    "si": P["code"] + "|" + P["cid"],
    "sr": P["code"] + "|" + P["r"].astype(str),
    "ir": P["cid"] + "|" + P["r"].astype(str),
    "igr": P["cid"] + "|" + P["g"].astype(str) + "|" + P["r"].astype(str),
}
fe = {k: v.astype("category").cat.codes.to_numpy() for k, v in fe.items()}


def out(x, keys, it=400, tol=1e-12):
    x = x.astype(float).copy()
    den = {k: np.bincount(fe[k], weights=w) for k in keys}
    for _ in range(it):
        old = x.copy()
        for k in keys:
            x -= (np.bincount(fe[k], weights=w * x) / den[k])[fe[k]]
        if np.abs(x - old).max() < tol:
            break
    return x


rows = []
for y in ("hits", "others"):
    Y = P[y].to_numpy(float) / w
    for name, keys in (
        ("institution by section, section by round", ("si", "sr")),
        ("and institution by round", ("si", "sr", "ir")),
        ("and institution by lineage group by round", ("si", "sr", "igr")),
    ):
        d, e = out(P["D"].to_numpy(), keys), out(Y, keys)
        A = (w * d * d).sum()
        th = (w * d * e).sum() / A
        s = w * d * (e - th * d)
        V = lambda k: float((pd.Series(s).groupby(k).sum() ** 2).sum()) / A**2
        for cl, v, m in (
            ("lineage group", V([P["g"]]), P["g"].nunique()),
            (
                "lineage group and institution",
                V([P["g"]]) + V([P["cid"]]) - V([P["g"], P["cid"]]),
                P["g"].nunique(),
            ),
        ):
            q = stats.t.ppf(0.975, m - 1)
            rows.append(
                {
                    "outcome": y,
                    "effects": name,
                    "clustering": cl,
                    "listed_minus_not_per_1000": 1000 * th,
                    "se": 1000 * np.sqrt(v),
                    "lo": 1000 * (th - q * np.sqrt(v)),
                    "hi": 1000 * (th + q * np.sqrt(v)),
                    "cells": len(P),
                    "applications_by_institution": int(w.sum()),
                    "recruitments": int(P[y].sum()),
                }
            )
# the plain gap between listed and unlisted institutions, for scale
for name, keys in (("section by round only", ("sr",)),):
    d, e = out(P["D"].to_numpy(), keys), out(P["hits"].to_numpy(float) / w, keys)
    A = (w * d * d).sum()
    th = (w * d * e).sum() / A
    s = w * d * (e - th * d)
    v = float((pd.Series(s).groupby(P["g"]).sum() ** 2).sum()) / A**2
    q = stats.t.ppf(0.975, P["g"].nunique() - 1)
    rows.append(
        {
            "outcome": "hits",
            "effects": name,
            "clustering": "lineage group",
            "listed_minus_not_per_1000": 1000 * th,
            "se": 1000 * np.sqrt(v),
            "lo": 1000 * (th - q * np.sqrt(v)),
            "hi": 1000 * (th + q * np.sqrt(v)),
        }
    )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "seat_panel.csv", index=False)
print(R.round(3).to_string())
