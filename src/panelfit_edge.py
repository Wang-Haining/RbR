"""Share of the panels' fit advantage lost under each route, for panels of the 1, 3 and 5 closest reviewers.

    UNIT=school uv run python -I src/panelfit_edge.py

The fit advantage of a panel is its fit before anyone leaves minus the mean fit of the reviewers on the
roster. The share lost is the summed loss over applications divided by their summed advantage, on the fixed
panels of panelfit_eval.py (the loss in fit score, averaged over an application's splits). Each route is
divided by the advantage of its own starting panel: for A and B (the routes as the rule works, applications in
which the route recuses someone) the panel drawn with the recused reviewers still eligible; for maxc and max
(the costliest institution among those that hold a candidate, and among all outside institutions) the panel of
the reviewers eligible today. Comparators are drawn on the same applications: as many reviewers removed at
random (A_random, B_random), one institution at random among those that hold a candidate (maxc_random) and one
outside institution at random (max_random). Rows ending in _common restrict A and maxc to the applications
that have both, and diff_common is maxc minus A there, in percentage points. maxc_same_base divides the aimed
loss there by the advantage of A's starting panel, the panel before the collaborators are recused, so that the
two losses share one base (the aim is taken on the panel left after they are), and diff_same_base is
maxc_same_base minus A_common; both come from the draws of the _common rows. Intervals resample study sections
(NIH) or meetings (BBSRC and MRC: a board or committee and a meeting; SNSF: a division and a call deadline),
2,000 draws, seed 42. The funders are drawn in the order NIH, BBSRC, MRC, SNSF from one generator, so the rows
of the first two do not depend on the others. The variants of each funder and their order are fixed
(VARIANTS), so the draws do not depend on the order of the rows in the per-application tables; the NIH
variant exante_year_temp is reported by panelfit_foresight_temp.py, which draws its own resamples. The roster
mean of an A or B row is taken from the application's max row.
Reads out/panel_fit_routes/nih_by_application.parquet, out/panel_fit_routes_pub/bbsrc_by_application.parquet
(bbsrc_dates.py), mrc_by_application.parquet and snsf_by_application.parquet beside it (panelfit_funders.py,
which writes each application's meeting), the study section of each NIH application
(out/strategic_B/loophole_by_application.parquet) and the round and committee of each BBSRC application
(PRICE_BBSRC, default work_bbsrc/out_pub/price_by_application.parquet); writes
out/panel_fit_routes_pub/edge_table.csv. With UNIT=school the NIH rows come from
out/panel_fit_routes_school (panelfit_nih.py) and the table is edge_table_school.csv."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402
from paths import OUT  # noqa: E402

UNIT = os.environ.get("UNIT", "")  # "school": the NIH run that counts the institutional tie by school
NIH = OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else ""))
SRC = {"NIH": NIH, "BBSRC": bd.ROUTES, "MRC": bd.ROUTES, "SNSF": bd.ROUTES}
DEST = bd.ROUTES
PRICE_BBSRC = Path(os.environ.get("PRICE_BBSRC", bd.OUT / "price_by_application.parquet"))
KS = ("1", "3", "5")
VARIANTS = {
    "NIH": ("main", "temp", "exante", "exante_year"),
    "BBSRC": ("all", "core"),
    "MRC": ("all",),
    "SNSF": ("all",),
}
DRAWS = 2000
COLS = ["variant", "k", "route", "fix", "r_fix", "rg_fix", "panel", "roster_mean", "n_removed"]


def draws(g: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> np.ndarray:
    """Cluster sums of the columns under DRAWS resamples of the clusters: array (DRAWS, len(cols))."""
    s = g.groupby("cluster")[cols].sum().to_numpy()
    ix = rng.integers(0, len(s), size=(DRAWS, len(s)))
    return s[ix].sum(1)


def share(g: pd.DataFrame, num: str, den: str, rng: np.random.Generator) -> tuple[float, float, float]:
    d = draws(g, [num, den], rng)
    lo, hi = np.percentile(100 * d[:, 0] / d[:, 1], [2.5, 97.5])
    return 100 * g[num].sum() / g[den].sum(), lo, hi


def main() -> None:
    rng = np.random.default_rng(42)
    sec = pd.read_parquet(
        OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
    )
    mt = pd.read_parquet(PRICE_BBSRC, columns=["app", "round", "committee"])
    cluster = {
        "NIH": sec.set_index("project_num")["code"],
        "BBSRC": (mt["round"].astype(str) + "|" + mt["committee"].astype(str)).set_axis(mt["app"]),
    }
    rows = []
    for funder, key in (("NIH", "project_num"), ("BBSRC", "app"), ("MRC", "app"), ("SNSF", "app")):
        own = [] if funder in cluster else ["cluster"]  # MRC and SNSF tables carry the meeting
        d = pd.read_parquet(
            SRC[funder] / f"{funder.lower()}_by_application.parquet", columns=[key, *COLS, *own]
        )
        d = d[d["k"].isin(KS)]
        if funder in cluster:
            d["cluster"] = d[key].map(cluster[funder])
        assert d["cluster"].notna().all(), funder
        assert set(VARIANTS[funder]) <= set(d["variant"]), funder
        for variant in VARIANTS[funder]:
            for k in KS:
                x = d[(d["variant"] == variant) & (d["k"] == k)]
                rm = x[x["route"] == "max"].set_index(key)["roster_mean"]
                t = {}
                for route in ("max", "maxc"):
                    z = x[x["route"] == route].dropna(subset=["fix", "panel", "roster_mean"]).copy()
                    z["loss"], z["adv"] = z["fix"], z["panel"] - z["roster_mean"]
                    t[route] = z = z.set_index(key)
                    rows.append((funder, variant, k, route, len(z), *share(z, "loss", "adv", rng)))
                    if route == "max":
                        z["rloss"] = z["rg_fix"]
                    else:  # one institution at random among those that hold a candidate, same applications
                        c = x[x["route"] == "cmean"].set_index(key)
                        z["rloss"] = c["fix"].reindex(z.index)
                        assert z["rloss"].notna().all()
                    rows.append(
                        (funder, variant, k, route + "_random", len(z), *share(z, "rloss", "adv", rng))
                    )
                for route in ("A", "B"):
                    z = (
                        x[(x["route"] == route) & (x["n_removed"] > 0)]
                        .dropna(subset=["fix", "panel"])
                        .set_index(key)
                    )
                    z = z.assign(rm=rm.reindex(z.index)).dropna(subset=["rm"])
                    if z.empty:
                        continue
                    z["loss"], z["rloss"], z["adv"] = z["fix"], z["r_fix"], z["panel"] - z["rm"]
                    t[route] = z
                    rows.append((funder, variant, k, route, len(z), *share(z, "loss", "adv", rng)))
                    rows.append(
                        (funder, variant, k, route + "_random", len(z), *share(z, "rloss", "adv", rng))
                    )
                if "A" in t:
                    a, m = t["A"], t["maxc"]
                    ix = a.index.intersection(m.index)
                    j = pd.DataFrame(
                        {
                            "cluster": a.loc[ix, "cluster"],
                            "la": a.loc[ix, "loss"],
                            "aa": a.loc[ix, "adv"],
                            "lm": m.loc[ix, "loss"],
                            "am": m.loc[ix, "adv"],
                        }
                    )
                    b = draws(j, ["la", "aa", "lm", "am"], rng)
                    pa, pm = 100 * j["la"].sum() / j["aa"].sum(), 100 * j["lm"].sum() / j["am"].sum()
                    ba, bm = 100 * b[:, 0] / b[:, 1], 100 * b[:, 2] / b[:, 3]
                    ps, bs = 100 * j["lm"].sum() / j["aa"].sum(), 100 * b[:, 2] / b[:, 1]  # on A's base
                    for name, p, bb in (
                        ("A_common", pa, ba),
                        ("maxc_common", pm, bm),
                        ("diff_common", pm - pa, bm - ba),
                        ("maxc_same_base", ps, bs),
                        ("diff_same_base", ps - pa, bs - ba),
                    ):
                        rows.append((funder, variant, k, name, len(j), p, *np.percentile(bb, [2.5, 97.5])))
    out = pd.DataFrame(rows, columns=["funder", "variant", "k", "route", "n", "pct", "lo", "hi"])
    out.to_csv(DEST / ("edge_table" + ("_" + UNIT if UNIT else "") + ".csv"), index=False)
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
