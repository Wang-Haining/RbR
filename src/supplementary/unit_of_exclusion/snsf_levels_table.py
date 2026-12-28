"""SNSF, institute against university: opportunity and members, results/supplementary/unit_of_exclusion/snsf_levels.csv, from snsf_levels.py.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_levels_table.py

The losses of snsf_levels.py are formed here too, each level from its own pool after its own ordinary exclusions, and the institute's must equal
those of the main analysis (Fig. 2a). They are not written: the two pools differ, so snsf_same_start_table.py compares the losses of the two
levels from one panel."""

# ruff: noqa: E731

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "supplementary" / "unit_of_exclusion"
RES.mkdir(parents=True, exist_ok=True)
KEEP = ROOT / "work" / "out" / "supplementary" / "unit_of_exclusion"
sys.path[:0] = [str(ROOT / "src")]
R = pd.read_parquet(KEEP / "snsf_levels.parquet")
C = pd.read_parquet(KEEP / "snsf_levels_cost.parquet")
L = ("institute", "university")
both = set.intersection(*[set(R.loc[R["level"] == v, "app"]) for v in L])
W = R[R["app"].isin(both)].pivot(index="app", columns="level")
clu = W[("cluster", "institute")]
codes = np.sort(clu.unique())
draw = (
    np.random.default_rng(42)
    .multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=2000)
    .astype(float)
)


def boot(cols: dict, cluster: pd.Series, f) -> tuple:
    s = {
        k: pd.Series(np.asarray(v, float))
        .groupby(np.asarray(cluster))
        .sum()
        .reindex(codes, fill_value=0)
        .to_numpy()
        for k, v in cols.items()
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        z = f({k: draw @ v for k, v in s.items()})
    return float(f({k: v.sum() for k, v in s.items()})), *np.nanpercentile(z, [2.5, 97.5])


rows = []


def pair(
    name: str, n: int, a: dict, b: dict, cluster: pd.Series, f, scale: float = 100.0, extra: str = ""
) -> None:
    """a, b: columns of the two levels; f of the sums of one level."""
    cols = {f"i_{k}": v for k, v in a.items()} | {f"u_{k}": v for k, v in b.items()}
    one = lambda s, p: scale * f({k[2:]: v for k, v in s.items() if k.startswith(p)})
    i, u = boot(cols, cluster, lambda s: one(s, "i_")), boot(cols, cluster, lambda s: one(s, "u_"))
    d = boot(cols, cluster, lambda s: one(s, "u_") - one(s, "i_"))
    rows.append(
        {
            "quantity": name,
            "applications": n,
            "institute": i[0],
            "i_lo": i[1],
            "i_hi": i[2],
            "university": u[0],
            "u_lo": u[1],
            "u_hi": u[2],
            "university minus institute": d[0],
            "d_lo": d[1],
            "d_hi": d[2],
            "note": extra,
        }
    )


def share(name: str, col: str, X: pd.DataFrame, extra: str = "", scale: float = 100.0) -> None:
    X = X.dropna(subset=[(col, v) for v in L])
    one = np.ones(len(X))
    pair(
        name,
        len(X),
        {"x": X[(col, "institute")].astype(float), "n": one},
        {"x": X[(col, "university")].astype(float), "n": one},
        X[("cluster", "institute")],
        lambda s: s["x"] / s["n"],
        scale,
        extra,
    )


n = len(W)
one = np.ones(n)
aff = {v: (W[("tied", v)] > 0).astype(float) for v in L}
pair(
    "applications with a member recused for the ordinary institutional tie, %",
    n,
    {"x": aff["institute"], "n": one},
    {"x": aff["university"], "n": one},
    clu,
    lambda s: s["x"] / s["n"],
)
share("members recused for it, per application", "tied", W, scale=1.0)
share("opportunity: the best-matched eligible member's unit has a candidate, %", "opportunity", W)
share("   an eligible member drawn at random, %", "opportunity_random", W)
share(
    "the member named on one half of the papers can be excluded from the panel of three formed on the other, %",
    "designated_excluded",
    W,
    "candidate at the member's unit and the member on the panel",
)
share("   an eligible member drawn at random, %", "random_excluded", W)
share("eligible members in the unit of the best-matched eligible member", "top_unit_size", W, scale=1.0)

compared = len(rows)

# ---- the losses, for the check: over the fit advantage of the panel before the exclusion
C = C[C["app"].isin(both)]
# the rows of an ordinary exclusion carry no roster mean; as in src/panelfit_edge.py, take it from the row of the costliest unit
rm = C[C["route"] == "max"].set_index(["app", "level"])["roster_mean"]
C["roster_mean"] = C["roster_mean"].fillna(
    pd.Series(rm.reindex(pd.MultiIndex.from_frame(C[["app", "level"]])).to_numpy(), index=C.index)
)
C["adv"] = C["panel"] - C["roster_mean"]


def cost(name: str, route: str, col: str, apps=None, note: str = "") -> None:
    t = {
        v: C[(C["level"] == v) & (C["route"] == route)]
        .dropna(subset=["panel", "roster_mean", col])
        .set_index("app")
        for v in L
    }
    ix = t["institute"].index.intersection(t["university"].index)
    ix = ix if apps is None else ix[ix.isin(apps)]
    a, b = t["institute"].loc[ix], t["university"].loc[ix]
    pair(
        name,
        len(ix),
        {"l": a[col], "a": a["adv"]},
        {"l": b[col], "a": b["adv"]},
        a["cluster"],
        lambda s: s["l"] / s["a"],
        100.0,
        note,
    )


cols = C.columns
print("cost columns", cols.tolist())
have = {
    v: set(C[(C["level"] == v) & (C["route"] == "maxc") & C["fix"].notna()]["app"])
    & set(C[(C["level"] == v) & (C["route"] == "cmean") & C["fix"].notna()]["app"])
    for v in L
}
cost(
    "targeted: the costliest unit with a candidate, % of the fit advantage",
    "maxc",
    "fix",
    have["institute"] & have["university"],
)
cost("   a unit with a candidate drawn at random", "cmean", "fix", have["institute"] & have["university"])
cost("   the costliest unit, candidate or not", "max", "fix")
B = {v: C[(C["level"] == v) & (C["route"] == "B")].set_index("app") for v in L}
for v in L:
    b = B[v][(B[v]["n_removed"] > 0)].dropna(subset=["fix", "adv"])
    for col, lab in (
        (
            "fix",
            "ordinary institutional exclusion, applications affected at that level, % of the fit advantage",
        ),
        ("r_fix", "   as many eligible members removed at random"),
    ):
        e = boot({"l": b[col], "a": b["adv"]}, b["cluster"], lambda s: 100 * s["l"] / s["a"])
        rows.append(
            {
                "quantity": f"{lab}: {v}",
                "applications": len(b),
                v: e[0],
                f"{v[0]}_lo": e[1],
                f"{v[0]}_hi": e[2],
            }
        )
# over all applications ranked at both levels: an application without such a member loses nothing
base = {v: C[(C["level"] == v) & (C["route"] == "max")].set_index("app") for v in L}
ix = (
    base["institute"]
    .dropna(subset=["adv"])
    .index.intersection(base["university"].dropna(subset=["adv"]).index)
)
z = {}
for v in L:
    b = B[v].reindex(ix)
    hit = b["fix"].notna()
    # the panel before an ordinary exclusion includes the tied members; without one it is the panel of eligible members
    z[v] = {"l": b["fix"].fillna(0.0), "a": b["adv"].where(hit, base[v].loc[ix, "adv"])}
pair(
    "ordinary institutional exclusion, all applications ranked at both levels, % of the fit advantage",
    len(ix),
    z["institute"],
    z["university"],
    base["institute"].loc[ix, "cluster"],
    lambda s: s["l"] / s["a"],
)
T = pd.DataFrame(rows)
T[:compared].dropna(axis=1, how="all").to_csv(RES / "snsf_levels.csv", index=False)
old = pd.read_csv(ROOT / "results" / "nih" / "panel_fit" / "routes" / "edge_table.csv")
old = old[(old["funder"] == "SNSF") & (old["k"].astype(str) == "3")].set_index("route")["pct"]
new = {
    "maxc": T.loc[T["quantity"].str.startswith("targeted"), "institute"].iat[0],
    "maxc_random": T.loc[
        T["quantity"].str.contains("candidate drawn at random") & ~T["quantity"].str.contains("member"),
        "institute",
    ].iat[0],
    "max": T.loc[T["quantity"].str.contains("candidate or not"), "institute"].iat[0],
    "B": T.loc[
        T["quantity"].str.contains("affected") & T["quantity"].str.endswith("institute"), "institute"
    ].iat[0],
}
for k, v in new.items():
    print("gate", k, "stored", round(float(old[k]), 6), "here", round(float(v), 6))
    assert abs(old[k] - v) < 1e-6, k
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 105)
print(
    f"applications ranked: institute {(R['level'] == 'institute').sum()}, university {(R['level'] == 'university').sum()}, both {len(both)} | rounds {len(codes)}"
)
print(T[:compared].drop(columns="note").round(2).to_string(index=False))
