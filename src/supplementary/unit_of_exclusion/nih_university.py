"""NIH: the institutional tie drawn at the school (the main analysis) against the same tie drawn at the whole university.

    uv run python -I src/supplementary/unit_of_exclusion/nih_university.py

Read from the stored runs of the main analysis under both units (UNIT=school and UNIT=university), on the applications ranked under both.
Writes results/supplementary/unit_of_exclusion/nih_university.csv."""

# ruff: noqa: E741

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS, WORK = ROOT / "results" / "supplementary" / "unit_of_exclusion", ROOT / "work"

O = WORK / "out"
COLS = ["project_num", "variant", "k", "route", "fix", "r_fix", "panel", "roster_mean", "n_removed"]
sec = pd.read_parquet(
    O / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
).set_index("project_num")["code"]
D = {}
for u, f in (("school", "panel_fit_routes_school"), ("university", "panel_fit_routes")):
    x = pd.read_parquet(O / f / "nih_by_application.parquet", columns=COLS)
    x = x[(x["variant"] == "main") & (x["k"].astype(str) == "3")]
    rm = x[x["route"] == "max"].set_index("project_num")["roster_mean"]
    x["roster_mean"] = x["roster_mean"].fillna(x["project_num"].map(rm))
    x["adv"] = x["panel"] - x["roster_mean"]
    D[u] = x
codes = np.sort(sec.unique())
draw = (
    np.random.default_rng(42)
    .multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=2000)
    .astype(float)
)
rows = []


def pair(name, a, b, both=True, col="fix"):
    """a, b: tables by application; the loss over the fit advantage in each and, on the same applications, the difference."""
    if both:
        ix = a.index.intersection(b.index)
        a, b = a.loc[ix], b.loc[ix]
    s = {}
    for u, z in (("s", a), ("u", b)):
        g = (
            z.assign(code=sec.reindex(z.index))
            .groupby("code")[[col, "adv"]]
            .sum()
            .reindex(codes, fill_value=0)
        )
        s[u] = (g[col].to_numpy(), g["adv"].to_numpy())
    e = {u: 100 * v[0].sum() / v[1].sum() for u, v in s.items()}
    z = {u: 100 * (draw @ v[0]) / (draw @ v[1]) for u, v in s.items()}
    r = {"quantity": name, "applications, school": len(a), "applications, university": len(b)}
    for u, w in (("s", "school"), ("u", "university")):
        r[w], (r[w + " lo"], r[w + " hi"]) = e[u], np.percentile(z[u], [2.5, 97.5])
    r["university minus school"], (r["lo"], r["hi"]) = (
        e["u"] - e["s"],
        np.percentile(z["u"] - z["s"], [2.5, 97.5]),
    )
    rows.append(r)


def t(u, route):
    x = D[u][D[u]["route"] == route]
    x = x[x["n_removed"] > 0] if route in "AB" else x
    return x.dropna(subset=["fix", "adv"]).set_index("project_num")


pair(
    "targeted: the costliest institution with a candidate, % of the fit advantage",
    t("school", "maxc"),
    t("university", "maxc"),
)
pair("   an institution with a candidate drawn at random", t("school", "cmean"), t("university", "cmean"))
pair(
    "ordinary institutional exclusion, applications affected under each unit",
    t("school", "B"),
    t("university", "B"),
    both=False,
)
pair("   as many removed at random", t("school", "B"), t("university", "B"), both=False, col="r_fix")
base = {u: t(u, "max") for u in D}
ix = base["school"].index.intersection(base["university"].index)
z = {}
for u in D:
    b = t(u, "B").reindex(ix)
    z[u] = pd.DataFrame(
        {"fix": b["fix"].fillna(0.0), "adv": b["adv"].where(b["fix"].notna(), base[u].loc[ix, "adv"])},
        index=ix,
    )
pair("ordinary institutional exclusion, all applications", z["school"], z["university"])
R = pd.DataFrame(rows)
S = pd.read_csv(ROOT / "results" / "nih" / "panel_fit" / "routes" / "edge_table.csv")
S = S[(S["funder"] == "NIH") & (S["variant"] == "main") & (S["k"].astype(str) == "3")].set_index("route")[
    "pct"
]
print(
    "gate, ordinary by school: stored",
    S["B"],
    "here",
    R.loc[2, "school"],
    "| targeted: stored",
    S["maxc"],
    "here on the shared applications",
    R.loc[0, "school"],
)
R.to_csv(RESULTS / "nih_university.csv", index=False)
print(R.round(2).to_string(index=False))
