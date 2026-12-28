"""Shares of the fit advantage lost for the three versions of panelfit_team_check.py, with intervals.

    UNIT=school uv run python -I src/panelfit_team_shares.py

The share is the summed loss over applications divided by their summed fit advantage, as in panelfit_edge.py:
the aimed institution (maxc) and one institution drawn at random from the same set (cmean), on the
applications that have an aimed institution. Intervals resample study sections, 2,000 draws, seed 42; the
versions are drawn in the order main, choice, fixed from one generator, the aimed share before the random one.
Reads out/panel_fit_routes/team_check/by_application.parquet and the study section of each application
(out/strategic_B/loophole_by_application.parquet); writes out/panel_fit_routes/team_check/shares.csv
(out/panel_fit_routes_school with UNIT=school).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT  # noqa: E402

UNIT = os.environ.get("UNIT", "")  # "school": the run of panelfit_team_check.py with UNIT=school
DIR = OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else "")) / "team_check"
DRAWS = 2000


def interval(z: pd.DataFrame, num: str, rng: np.random.Generator) -> tuple[float, float]:
    s = z.groupby("cluster")[[num, "adv"]].sum().to_numpy()
    d = s[rng.integers(0, len(s), size=(DRAWS, len(s)))].sum(1)
    lo, hi = np.percentile(100 * d[:, 0] / d[:, 1], [2.5, 97.5])
    return lo, hi


def main() -> None:
    A = pd.read_parquet(DIR / "by_application.parquet")
    sec = pd.read_parquet(OUT / "strategic_B/loophole_by_application.parquet")[["project_num", "code"]]
    sec = sec.set_index("project_num")["code"]
    rng = np.random.default_rng(42)
    rows = []
    for v in ("main", "choice", "fixed"):
        x = A[A["variant"] == v]
        z = x[x["route"] == "maxc"].dropna(subset=["fix", "panel", "roster_mean"]).set_index("project_num")
        z = z.copy()
        c = x[x["route"] == "cmean"].set_index("project_num")
        z["loss"], z["adv"] = z["fix"], z["panel"] - z["roster_mean"]
        z["rloss"] = c["fix"].reindex(z.index)
        z["cluster"] = sec.reindex(z.index)
        assert z["cluster"].notna().all() and z["rloss"].notna().all(), v
        lo, hi = interval(z, "loss", rng)
        rlo, rhi = interval(z, "rloss", rng)
        adv = z["adv"].sum()
        rows.append((v, len(z), 100 * z["loss"].sum() / adv, lo, hi, 100 * z["rloss"].sum() / adv, rlo, rhi))
    cols = ["variant", "n", "pct", "lo", "hi", "random_pct", "random_lo", "random_hi"]
    T = pd.DataFrame(rows, columns=cols)
    T.to_csv(DIR / "shares.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
