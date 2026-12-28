"""Shared by the section scripts: the table of institutions on the actual section's roster and on its most similar others, with every measure, and the
model."""

# ruff: noqa: E731, F403, F405, I001

from scipy import stats
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

L = np.log1p
B3 = ["1-3", "4-10", "11+"]
info = pd.read_parquet(TABLES / "section_group.parquet").set_index("code")


def load(k):
    U = pd.read_parquet(TABLES / f"section_units_{k}.parquet")
    n = len(U)
    m = pd.concat([pd.read_parquet(f) for f in sorted(TABLES.glob(f"section_measures_{k}_*.parquet"))])
    m = m.drop(columns=[c for c in ("code", "g", "last") if c in m.columns])
    U = (
        U.merge(m, on=["project_num", "cid", "um", "code2"], how="left", validate="one_to_one")
        .merge(
            pd.read_parquet(TABLES / f"section_network_{k}.parquet"),
            on=["project_num", "cid"],
            how="left",
            validate="many_to_one",
        )
        .merge(
            pd.read_parquet(TABLES / f"section_members_{k}.parquet"),
            on=["project_num", "cid", "um"],
            how="left",
            validate="many_to_one",
        )
    )
    assert len(U) == n and U["projects"].notna().all() and U["papers1"].notna().all()
    U["k"] = k
    return U


def table(KS):
    """One row per application, similar section and institution; several sections share the weight of the application."""
    U = pd.concat([load(k) for k in KS], ignore_index=True)
    U["key"] = U["project_num"] + "#" + U["k"].astype(str)
    U["wt"] = 1 / U.groupby("project_num")["k"].transform("nunique")
    U["g"] = U["code"].map(info["irg"])
    lst = (U["group"] == "mixed") & U["rank"].isna() & U["rank_eqN"].notna()
    U.loc[lst, "band"] = U.loc[lst, "bandN"]
    U["fit"] = np.where(U["group"].isin(["both", "mixed"]), U["fit_best"], U["fit"])
    s = {
        "st_projects": L(U["projects"]),
        "st_cost": L(U["cost"] / 1e6),
        "st_growth": L(U["projects"]) - L(U["projects_before"]),
        "f_sec": L(U["sec_pis"]),
        "f_sec2": L(U["sec2_pis"]),
        "f_grp": L(U["grp_pis"]),
        "f_near": L(U["near200"]),
        "x_sec": L(U["sec_x"]),
        "x_sec2": L(U["sec2_x"]),
        "x_grp": L(U["grp_x"]),
        "x_near": L(U["near200_x"]),
        "n_any": U["papers1"] > 0,
        "n_papers": L(U["papers1"]),
        "n_shared": L(U["s1"]),
        "n_joint": L(U["j1"]),
        "n_strength": 100 * U["strength1"],
        "n_proj": L(U["proj1"]),
        "n_noror": U["no_ror"],
    }
    U = U.assign(**{k: v.astype(float) for k, v in s.items()})
    return U


FIELD_X = ["x_sec", "x_sec2", "x_grp", "x_near"]
FIELD, NET = (
    ["f_sec", "f_sec2", "f_grp", "f_near"],
    [
        "st_projects",
        "st_cost",
        "st_growth",
        "n_any",
        "n_papers",
        "n_shared",
        "n_joint",
        "n_strength",
        "n_proj",
        "n_noror",
    ],
)
GR = ["A only", "N only", "both", "mixed", "A former", "N former", "both former"]


def fit(D, covs, y="hit", field=FIELD, draw=weights):
    """Joint model; draw(n) gives the cluster weights of every resample (rows) for n clusters."""
    D = D.reset_index(drop=True)
    cols, names = [], []
    for g in GR:
        for b in ("1-3", "4-10", "11+", "unscored"):
            x = ((D["group"] == g) & (D["band"] == b)).to_numpy(float)
            if x.sum() and not (g == "mixed" and b == "unscored"):
                cols.append(x)
                names.append((g, b))
    if covs != "none":
        f = D["fit"].to_numpy(float)
        m = np.nanmean(f)
        f = np.where(np.isnan(f), 0, f - m)
        q = lambda v: pd.qcut(v.rank(method="first"), 5, labels=False).to_numpy()
        a, p = q(D["inst_size"]), q(D["papers"].fillna(0))
        cols += (
            [f, f * f]
            + [(a == j).astype(float) for j in range(1, 5)]
            + [(p == j).astype(float) for j in range(1, 5)]
        )
        if covs == "all":
            cols += [D[c].to_numpy(float) for c in field + NET]
    X = np.column_stack(cols)
    app = pd.factorize(D["key"])[0]
    cnt = np.bincount(app).astype(float)
    Y = D[y].to_numpy(float)
    dm = lambda v: v - (np.bincount(app, weights=v) / cnt)[app]
    X = np.column_stack([dm(c) for c in X.T])
    Y = dm(Y)
    w = D["wt"].to_numpy()
    nb = len(names)
    out = {}
    for unit, col in (("lineage group", "g"), ("study section", "code")):
        c = pd.factorize(D[col], sort=True)[0]
        n = c.max() + 1
        XX, Xy = np.zeros((n, X.shape[1], X.shape[1])), np.zeros((n, X.shape[1]))
        o = np.argsort(c, kind="stable")
        cut = np.searchsorted(c[o], np.arange(n + 1))
        for i in range(n):
            r = o[cut[i] : cut[i + 1]]
            Z = X[r] * w[r, None]
            XX[i], Xy[i] = Z.T @ X[r], Z.T @ Y[r]
        W = draw(n)
        A = XX.sum(0)
        beta = np.linalg.lstsq(A, Xy.sum(0), rcond=None)[0]
        F = XX.reshape(n, -1)
        R = np.eye(len(A)) * 1e-9
        BB = np.array([np.linalg.solve((v @ F).reshape(A.shape) + R, v @ Xy) for v in W])
        out[unit] = BB[:, :nb]
    e = Y - X @ beta
    out |= {
        "names": names,
        "beta": beta[:nb],
        "inv": np.linalg.pinv(A)[:nb],
        "score": X * (w * e)[:, None],
        "g": D["g"].to_numpy(),
        "i": D["cid"].to_numpy(),
        "n": D.groupby(["group", "band"])["wt"].sum(),
    }
    return out


def lin(F, combo):
    """Estimate, intervals and two-way t interval of a weighted sum of coefficients; combo: {(group, band): weight}."""
    v = np.array([combo.get(n, 0.0) for n in F["names"]])
    th = v @ F["beta"]
    psi = F["score"] @ (v @ F["inv"])
    V = lambda *k: float((pd.Series(psi).groupby(list(k)).sum() ** 2).sum())
    var = max(V(F["g"]) + V(F["i"]) - V(F["g"], F["i"]), 0)
    m = min(effective(pd.Series(F["g"]).value_counts()), effective(pd.Series(F["i"]).value_counts()))
    q = stats.t.ppf(0.975, m - 1)
    r = {"per_1000": 1000 * th}
    for u, t in (("lineage group", ""), ("study section", "section_")):
        lo, hi = interval(F[u] @ v)
        r[t + "lo"], r[t + "hi"] = 1000 * lo, 1000 * hi
    return r | {
        "two_way_se": 1000 * np.sqrt(var),
        "two_way_lo": 1000 * (th - q * np.sqrt(var)),
        "two_way_hi": 1000 * (th + q * np.sqrt(var)),
    }
