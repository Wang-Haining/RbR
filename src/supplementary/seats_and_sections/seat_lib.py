"""Shared by the seat scripts: the applications in the window of each change, and the weighted contrast of the two periods."""

# ruff: noqa: E731, E741, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
from scipy import stats

D1, Y1 = np.timedelta64(1, "D"), np.timedelta64(365, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")
E = pd.read_parquet(TABLES / "seat_events.parquet")
CTL = pd.read_parquet(TABLES / "seat_controls.parquet").groupby("ev")["cid"].agg(list).to_dict()
META = E.set_index("ev")[["kind", "code", "cid", "g", "clean_role", "moved", "r_pre", "r_post"]]
A = pd.read_parquet(
    TABLES / "apps.parquet",
    columns=[
        "project_num",
        "core",
        "code",
        "due",
        "cyc",
        "cyc_year",
        "pi_id",
        "cid",
        "ext",
        "n_co_known",
        "n_co",
    ],
)
A = A[A["cid"] != ""].copy()
A["d"] = day(A["due"])
A["round"] = 3 * A["cyc_year"] + A["cyc"].map({2: 0, 6: 1, 10: 2})
A = A.sort_values(["code", "d", "project_num"]).reset_index(drop=True)
_TK = [
    (3 * y + k, np.datetime64(f"{y}-{c:02d}-05")) for y in range(2012, 2028) for k, c in enumerate((2, 6, 10))
]
_TI, _TD = np.array([k for k, _ in _TK]), np.array([t for _, t in _TK])
IDS = sorted(
    set(A["cid"]) | {c for x in A["ext"] for c in x} | set(E["cid"]) | {c for v in CTL.values() for c in v}
)
IX = {c: i for i, c in enumerate(IDS)}
OWN = A["cid"].map(IX).to_numpy()


def matrix(pairs: pd.DataFrame, value: str | None = None) -> np.ndarray:
    """Application by institution, 1 where the pair is in the table (or its value)."""
    row = pd.Series(A.index, index=A["project_num"])
    Y = np.zeros((len(A), len(IDS)), np.float32)
    p = pairs[pairs["project_num"].isin(row.index) & pairs["cid"].isin(IX)]
    Y[row.loc[p["project_num"]].to_numpy(), p["cid"].map(IX).to_numpy()] = (
        1 if value is None else p[value].to_numpy()
    )
    return Y


def co_pis(without_members: bool = False) -> pd.DataFrame:
    """Applications and the outside institutions of their co-PIs, with or without co-PIs who ever held a standing seat on the section."""
    if not without_members:
        return A[["project_num", "ext"]].explode("ext").dropna().rename(columns={"ext": "cid"})
    C = pd.read_parquet(TABLES / "copis.parquet")
    C = C[(C["cid_app"] != "") & C["outside"]].merge(A[["project_num", "code"]], on="project_num")
    r = pd.read_parquet(TABLES / "rosters.parquet")
    s = (
        r[~r["temp"]][["code", "person"]]
        .drop_duplicates()
        .merge(pd.read_parquet(TABLES / "rev_pi.parquet"), on="person")[["code", "pi_id"]]
        .drop_duplicates()
        .assign(sat=1)
    )
    C = C.merge(s, on=["code", "pi_id"], how="left")
    return C[C["sat"].isna()][["project_num", "cid"]].drop_duplicates()


def windows() -> pd.DataFrame:
    """One row per event and application in its window (row = position in A), with the side of the change and the round counted from it."""
    ix = {
        c: (v.index.to_numpy(), v["d"].to_numpy().astype("datetime64[D]"), v["round"].to_numpy())
        for c, v in A.groupby("code")
    }
    out = []
    for z in E.itertuples():
        f, p, q, l, b, e = (
            np.datetime64(v, "D") for v in (z.first, z.pre_end, z.post_start, z.last, z.b, z.e)
        )
        i, d, k = ix[z.code]
        m = (d >= f) & (d <= l)
        r0 = _TI[np.searchsorted(_TD, b if z.kind == "entry" else e + Y1, side="right")]
        out.append(
            pd.DataFrame(
                {
                    "ev": z.ev,
                    "row": i[m],
                    "side": np.where(d[m] <= p, "before", np.where(d[m] >= q, "after", "fading")),
                    "round": k[m] - r0,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def counts(W: pd.DataFrame, Y: np.ndarray) -> pd.DataFrame:
    """Eligible applications and outcome of the institution (t, y) and of its comparisons (c, cy) for every row of windows()."""
    t, y, c, cy = (np.zeros(len(W)) for _ in range(4))
    r = W["row"].to_numpy()
    cid = E.set_index("ev")["cid"].map(IX).to_dict()
    for ev, i in W.groupby("ev").indices.items():
        k = r[i]
        j = np.array([IX[x] for x in CTL[ev]])
        own = OWN[k]
        t[i] = own != cid[ev]
        y[i] = Y[k, cid[ev]] * t[i]
        el = own[:, None] != j[None]
        c[i] = el.sum(1)
        cy[i] = (Y[np.ix_(k, j)] * el).sum(1)
    return W.assign(t=t, y=y, c=c, cy=cy)


def per_event(X: pd.DataFrame) -> pd.DataFrame:
    Z = X[X["side"] != "fading"]
    k = (
        Z.groupby(["ev", "side", Z["row"].map(pd.Series(A["d"].to_numpy()))])[["t", "y", "c", "cy"]]
        .sum()
        .reset_index()
    )
    k["x"] = np.where(k["c"] > 0, k["t"] * k["cy"] / k["c"].clip(lower=1), 0.0)
    s = k.groupby(["ev", "side"])[["t", "y", "x"]].sum().unstack("side").fillna(0)
    n0, n1 = s[("t", "before")], s[("t", "after")]
    ok = (n0 > 0) & (n1 > 0)
    s, n0, n1 = s[ok], n0[ok], n1[ok]
    R = pd.DataFrame(
        {
            "w": n0 * n1 / (n0 + n1),
            "n0": n0,
            "n1": n1,
            "h0": s[("y", "before")],
            "h1": s[("y", "after")],
            "x0": s[("x", "before")],
            "x1": s[("x", "after")],
        }
    )
    R["d"] = (R["h1"] - R["x1"]) / n1 - (R["h0"] - R["x0"]) / n0
    return R.join(META[["kind", "code", "cid", "g"]])


def boot(R: pd.DataFrame, col: str = "d", key: str = "g", ids=None, W=None) -> tuple:
    ids = sorted(R[key].unique()) if ids is None else ids
    ix = pd.Categorical(R[key], categories=ids).codes
    a, b = (
        np.bincount(ix, weights=R["w"] * R[col], minlength=len(ids)),
        np.bincount(ix, weights=R["w"], minlength=len(ids)),
    )
    W = weights(len(ids)) if W is None else W
    return a.sum() / b.sum(), (W @ a) / (W @ b)


def twoway(R: pd.DataFrame, col: str = "d") -> tuple:
    th = np.average(R[col], weights=R["w"])
    psi = R["w"] * (R[col] - th) / R["w"].sum()
    V = lambda k: float((psi.groupby([R[x] for x in k]).sum() ** 2).sum())
    v = max(V(["g"]) + V(["cid"]) - V(["g", "cid"]), 0)
    m = min(effective(R.groupby("g")["w"].sum()), effective(R.groupby("cid")["w"].sum()))
    q = stats.t.ppf(0.975, m - 1)
    return np.sqrt(v), th - q * np.sqrt(v), th + q * np.sqrt(v), m


def row(R: pd.DataFrame, **label) -> dict:
    k = 1000
    th, dg = boot(R)
    _, dc = boot(R, key="code")
    se, lo, hi, m = twoway(R)
    w = R["w"] / R["w"].sum()
    r = lambda x, n: k * float((w * R[x] / R[n]).sum())
    g, c = interval(dg), interval(dc)
    return {
        **label,
        "events": len(R),
        "sections": R["code"].nunique(),
        "institutions": R["cid"].nunique(),
        "lineage_groups": R["g"].nunique(),
        "applications_before": int(R["n0"].sum()),
        "with_outcome_before": int(R["h0"].sum()),
        "applications_after": int(R["n1"].sum()),
        "with_outcome_after": int(R["h1"].sum()),
        "rate_before": r("h0", "n0"),
        "rate_after": r("h1", "n1"),
        "comparison_before": r("x0", "n0"),
        "comparison_after": r("x1", "n1"),
        "difference": k * th,
        "lo": k * g[0],
        "hi": k * g[1],
        "section_lo": k * c[0],
        "section_hi": k * c[1],
        "two_way_se": k * se,
        "two_way_lo": k * lo,
        "two_way_hi": k * hi,
        "effective_clusters": m,
    }
