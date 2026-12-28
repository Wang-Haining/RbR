"""The aimed institutional tie's cost at BBSRC on the applications ranked under both aims.

    uv run python -I src/panelfit_bbsrc_common.py

panelfit_edge.py reports the aim among all members of the meeting and the aim among its core members each on
its own applications. Here both are taken on the applications that have a panel of three under both (route
maxc of panelfit_bbsrc.py, variants all and core): the share of the panels' fit advantage lost under each
aim (the summed loss over the summed advantage, as in panelfit_edge.py), the difference between the two in
percentage points and the change in the share lost in per cent. Intervals resample meetings (a round and a
committee), 2,000 draws, seed 42; each draw is used for both aims, so the difference is paired. The rows of
sample own repeat each aim on its own applications from the same generator, and their estimates equal those
of panelfit_edge.py.

Reads out/panel_fit_routes_pub/bbsrc_by_application.parquet and the round and committee of each application
(PRICE_BBSRC, default work_bbsrc/out_pub/price_by_application.parquet); writes
out/panel_fit_routes_pub/bbsrc_core_common.csv."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402

PRICE_BBSRC = Path(os.environ.get("PRICE_BBSRC", bd.OUT / "price_by_application.parquet"))
DRAWS = 2000
K = "3"


def draws(g: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> np.ndarray:
    """Cluster sums of the columns under DRAWS resamples of the clusters: array (DRAWS, len(cols))."""
    s = g.groupby("cluster")[cols].sum().to_numpy()
    ix = rng.integers(0, len(s), size=(DRAWS, len(s)))
    return s[ix].sum(1)


def row(sample, quantity, g, est, b):
    lo, hi = np.percentile(b, [2.5, 97.5])
    return (sample, quantity, len(g), g["cluster"].nunique(), est, lo, hi)


def main() -> None:
    rng = np.random.default_rng(42)
    mt = pd.read_parquet(PRICE_BBSRC, columns=["app", "round", "committee"])
    cluster = (mt["round"].astype(str) + "|" + mt["committee"].astype(str)).set_axis(mt["app"])
    d = pd.read_parquet(
        bd.ROUTES / "bbsrc_by_application.parquet",
        columns=["app", "variant", "k", "route", "fix", "panel", "roster_mean"],
    )
    d = d[(d["k"] == K) & (d["route"] == "maxc")].dropna(subset=["fix", "panel", "roster_mean"])
    t = {}
    for v in ("all", "core"):
        z = d[d["variant"] == v].set_index("app")
        assert z.index.is_unique
        t[v] = pd.DataFrame({"loss": z["fix"], "adv": z["panel"] - z["roster_mean"]})
    ix = t["all"].index.intersection(t["core"].index)
    j = t["all"].loc[ix].add_suffix("_all").join(t["core"].loc[ix].add_suffix("_core"))
    j["cluster"] = cluster.reindex(j.index)
    assert j["cluster"].notna().all()
    cols = ["loss_all", "adv_all", "loss_core", "adv_core"]
    b = draws(j, cols, rng)
    s = j[cols].sum()
    pa, pc = 100 * s["loss_all"] / s["adv_all"], 100 * s["loss_core"] / s["adv_core"]
    ba, bc = 100 * b[:, 0] / b[:, 1], 100 * b[:, 2] / b[:, 3]
    rows = [
        row("common", "all members: share of the fit advantage lost, %", j, pa, ba),
        row("common", "core members: share of the fit advantage lost, %", j, pc, bc),
        row("common", "all minus core, percentage points", j, pa - pc, ba - bc),
        row(
            "common",
            "core relative to all: change in the share lost, %",
            j,
            100 * (pc / pa - 1),
            100 * (bc / ba - 1),
        ),
        row("common", "all members: summed loss", j, s["loss_all"], b[:, 0]),
        row("common", "core members: summed loss", j, s["loss_core"], b[:, 2]),
        row("common", "all members: summed fit advantage", j, s["adv_all"], b[:, 1]),
        row("common", "core members: summed fit advantage", j, s["adv_core"], b[:, 3]),
    ]
    for v in ("all", "core"):
        g = t[v].assign(cluster=cluster.reindex(t[v].index))
        assert g["cluster"].notna().all()
        bo = draws(g, ["loss", "adv"], rng)
        est = 100 * g["loss"].sum() / g["adv"].sum()
        rows.append(
            row("own", f"{v} members: share of the fit advantage lost, %", g, est, 100 * bo[:, 0] / bo[:, 1])
        )
    out = pd.DataFrame(
        rows, columns=["sample", "quantity", "applications", "meetings", "estimate", "lo", "hi"]
    )
    out.to_csv(bd.ROUTES / "bbsrc_core_common.csv", index=False)
    print(f"applications: all {len(t['all'])}, core {len(t['core'])}, both {len(j)}")
    print(f"core applications outside the all sample: {len(t['core'].index.difference(t['all'].index))}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
