"""Numerators and denominators of Fig. 2a: summed loss and summed fit advantage behind the shares of panelfit_edge.py.

    UNIT=school uv run python -I src/panelfit_sums.py

Panels of three, the main variant of each funder, on the applications of edge_table.csv: ordinary exclusions (B,
institutional; A, collaborative), the costliest institution that holds a candidate (maxc) and the comparator of
each on the same applications (_random). Every share is recomputed from the two sums and must equal the stored
one. Reads what panelfit_edge.py reads and its table; writes out/panel_fit_routes_pub/edge_sums.csv, or
edge_sums_school.csv with UNIT=school."""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panelfit_edge as pe  # noqa: E402
from paths import OUT  # noqa: E402

TAIL = "_" + pe.UNIT if pe.UNIT else ""
MAIN = {"NIH": "main", "BBSRC": "all", "MRC": "all", "SNSF": "all"}
assert not os.environ.get("KS"), "panels of three only"

stored = pd.read_csv(pe.DEST / f"edge_table{TAIL}.csv", dtype={"k": str})
stored = stored[stored["k"] == "3"].set_index(["funder", "variant", "route"])
sections = pd.read_parquet(OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"])
m = pd.read_parquet(pe.PRICE_BBSRC, columns=["app", "round", "committee"])
cluster = {
    "NIH": sections.set_index("project_num")["code"],
    "BBSRC": (m["round"].astype(str) + "|" + m["committee"].astype(str)).set_axis(m["app"]),
}
rows = []
for funder, variant in MAIN.items():
    key = "project_num" if funder == "NIH" else "app"
    own = [] if funder in cluster else ["cluster"]
    d = pd.read_parquet(
        pe.SRC[funder] / f"{funder.lower()}_by_application.parquet",
        columns=[key, "route", "fix", "r_fix", "panel", "roster_mean", "n_removed", *own],
        filters=[("variant", "==", variant), ("k", "==", "3"), ("route", "in", ["max", "maxc", "cmean", "A", "B"])],
    )
    if funder in cluster:
        d["cluster"] = d[key].map(cluster[funder])
    by = {route: x.set_index(key) for route, x in d.groupby("route")}
    z = by["maxc"].dropna(subset=["fix", "panel", "roster_mean"])
    sums = {"maxc": (z["fix"], by["cmean"]["fix"].reindex(z.index), z["panel"] - z["roster_mean"], z["cluster"])}
    for route in ("B", "A"):
        z = by[route][by[route]["n_removed"] > 0].dropna(subset=["fix", "panel"])
        z = z.assign(rm=by["max"]["roster_mean"].reindex(z.index)).dropna(subset=["rm"])
        sums[route] = (z["fix"], z["r_fix"], z["panel"] - z["rm"], z["cluster"])
    for route, (loss, random_loss, advantage, units) in sums.items():
        for name, v in ((route, loss), (f"{route}_random", random_loss)):
            s, num, den = stored.loc[(funder, variant, name)], float(v.sum()), float(advantage.sum())
            assert len(v) == int(s["n"]) and abs(100 * num / den - s["pct"]) < 1e-9, (funder, name)
            rows.append((funder, variant, "3", name, len(v), units.nunique(), num, den))
COLS = ["funder", "variant", "k", "route", "applications", "resampling_units", "summed_loss", "summed_fit_advantage"]
out = pd.DataFrame(rows, columns=COLS)
out.to_csv(pe.DEST / f"edge_sums{TAIL}.csv", index=False)
print(out.to_string(index=False))
