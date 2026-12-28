"""How much of the cost of the aimed institutional tie follows from the size of the roster alone.

    UNIT=school uv run python -I src/panelfit_benchmark.py [NIH BBSRC MRC SNSF]

For each funder's main variant and panels of the 1, 3 and 5 closest reviewers, the share of the fit advantage
lost (as in panelfit_edge.py) is set beside two benchmarks from panelfit_eval.py and their combination.
  aimed, random              the costliest institution among those that hold a candidate, and one of them at
                             random (maxc, cmean)
  labels exchanged           the same when the candidate labels are drawn at random among the institutions
                             that could hold one, as many as there are (maxs, smean)
  rank only                  the same when each reviewer's fit score is replaced by the expected order
                             statistic of a normal sample of the roster's size at the reviewer's rank
                             (z_maxc, z_cmean)
  rank only, labels exchanged   both (z_maxs, z_smean)
On all ranked applications, the costliest removal among all outside institutions (max) is set beside its
rank-only value (z_max). Each share is a summed loss over the summed fit advantage of the same scores;
differences are in percentage points. Intervals resample study sections or meetings as panelfit_edge.py does,
2,000 draws, with a generator of their own (seed 42).
Reads the by-application tables that panelfit_edge.py reads; writes
out/panel_fit_routes_pub/benchmark_table.csv. With UNIT=school the NIH rows come from
out/panel_fit_routes_school, as in panelfit_edge.py, and the table is benchmark_table_school.csv."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402
import panelfit_edge as pg  # noqa: E402
from paths import OUT  # noqa: E402

MAIN = {"NIH": "main", "BBSRC": "all", "MRC": "all", "SNSF": "all"}
KEY = {"NIH": "project_num", "BBSRC": "app", "MRC": "app", "SNSF": "app"}
CAND = (
    ("aimed", "maxc", "real"),
    ("random", "cmean", "real"),
    ("aimed, labels exchanged", "maxs", "real"),
    ("random, labels exchanged", "smean", "real"),
    ("aimed, rank only", "z_maxc", "z"),
    ("random, rank only", "z_cmean", "z"),
    ("aimed, rank only, labels exchanged", "z_maxs", "z"),
    ("random, rank only, labels exchanged", "z_smean", "z"),
)
DIFF = (
    ("aimed minus labels exchanged", "maxc", "real", "maxs", "real"),
    ("aimed minus rank only", "maxc", "real", "z_maxc", "z"),
    ("aimed minus rank only, labels exchanged", "maxc", "real", "z_maxs", "z"),
)


def clusters() -> dict:
    sec = pd.read_parquet(
        OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
    )
    mt = pd.read_parquet(pg.PRICE_BBSRC, columns=["app", "round", "committee"])
    return {
        "NIH": sec.set_index("project_num")["code"],
        "BBSRC": (mt["round"].astype(str) + "|" + mt["committee"].astype(str)).set_axis(mt["app"]),
    }


def wide(x: pd.DataFrame, key: str, routes: list, base: str, zbase: str) -> pd.DataFrame:
    """One row per application: the loss of each route and the fit advantage of the real and the rank-only
    scores (from the rows base and zbase), on the applications that have every route."""
    t = x[x["route"].isin(routes)].dropna(subset=["fix", "panel", "roster_mean"])
    w = t.pivot(index=key, columns="route", values="fix").dropna()
    for name, b in (("real", base), ("z", zbase)):
        r = t[t["route"] == b].set_index(key)
        w["adv_" + name] = (r["panel"] - r["roster_mean"]).reindex(w.index)
    w["cluster"] = t.drop_duplicates(key).set_index(key)["cluster"].reindex(w.index)
    assert w.notna().all().all()
    return w


def pct(frame: pd.DataFrame, route: str, adv: str):
    """Percent of the summed fit advantage (of the real or the rank-only scores) lost on a route; a frame
    of resampled sums gives one value per draw."""
    num, den = frame[route], frame["adv_" + adv]
    return 100 * num.sum() / den.sum() if "cluster" in frame else 100 * num / den


def ci(draws) -> tuple:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return lo, hi


def main(funders: list) -> None:
    rng = np.random.default_rng(42)
    cl = clusters()
    rows = []
    for funder in funders:
        key = KEY[funder]
        d = pd.read_parquet(
            pg.SRC[funder] / f"{funder.lower()}_by_application.parquet",
            columns=[key, "variant", "k", "route", "fix", "panel", "roster_mean"]
            + ([] if funder in cl else ["cluster"]),
            filters=[("variant", "==", MAIN[funder])],
        )
        d = d[d["k"].isin(pg.KS)].copy()
        if funder in cl:
            d["cluster"] = d[key].map(cl[funder])
        assert d["cluster"].notna().all(), funder
        for k in pg.KS:
            x = d[d["k"] == k]
            w = wide(x, key, [r for _, r, _ in CAND], "maxc", "z_maxc")
            cols = [c for c in w.columns if c != "cluster"]
            b = pd.DataFrame(pg.draws(w, cols, rng), columns=cols)
            head = (funder, MAIN[funder], k, "candidate", len(w))
            for name, route, adv in CAND:
                rows.append((*head, name, pct(w, route, adv), *ci(pct(b, route, adv))))
            for name, r1, a1, r2, a2 in DIFF:
                rows.append(
                    (*head, name, pct(w, r1, a1) - pct(w, r2, a2), *ci(pct(b, r1, a1) - pct(b, r2, a2)))
                )
            w = wide(x, key, ["max", "z_max"], "max", "z_max")
            cols = [c for c in w.columns if c != "cluster"]
            b = pd.DataFrame(pg.draws(w, cols, rng), columns=cols)
            head = (funder, MAIN[funder], k, "all", len(w))
            for name, route, adv in (("costliest", "max", "real"), ("costliest, rank only", "z_max", "z")):
                rows.append((*head, name, pct(w, route, adv), *ci(pct(b, route, adv))))
            gap = pct(w, "max", "real") - pct(w, "z_max", "z")
            gaps = pct(b, "max", "real") - pct(b, "z_max", "z")
            rows.append((*head, "costliest minus rank only", gap, *ci(gaps)))
    out = pd.DataFrame(rows, columns=["funder", "variant", "k", "sample", "n", "row", "pct", "lo", "hi"])
    name = "benchmark_table" if len(funders) == 4 else "benchmark_table_part"
    dest = bd.ROUTES / (name + ("_" + pg.UNIT if pg.UNIT else "") + ".csv")
    out.to_csv(dest, index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["NIH", "BBSRC", "MRC", "SNSF"])
