"""How the aimed institutional tie's cost at NIH changes when panels also draw on temporary reviewers.

    UNIT=school uv run python -I src/panelfit_temp_split.py

The share of the fit advantage lost falls for two reasons: the summed loss shrinks, and the summed fit
advantage it is divided by grows. This script reports the three changes, in per cent, for panels of three
reviewers and the aim at the costliest institution that has a candidate team member (route maxc), on the
applications ranked under both panels: the summed loss, the summed fit advantage and their ratio, with
standing and temporary reviewers together against standing reviewers alone. Intervals resample study
sections, 2,000 draws, seed 42.

Reads out/panel_fit_routes/nih_by_application.parquet (out/panel_fit_routes_school with UNIT=school) and the
study section of each application (out/strategic_B/loophole_by_application.parquet); writes
out/panel_fit_routes_pub/temp_split.csv (temp_split_school.csv with UNIT=school)."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402
from paths import OUT  # noqa: E402

UNIT = os.environ.get("UNIT", "")
NIH = OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else ""))
DRAWS = 2000


def main() -> None:
    rng = np.random.default_rng(42)
    d = pd.read_parquet(
        NIH / "nih_by_application.parquet",
        columns=["project_num", "variant", "k", "route", "fix", "panel", "roster_mean"],
    )
    d = d[(d["k"] == "3") & (d["route"] == "maxc")].dropna(subset=["fix", "panel", "roster_mean"])
    d["adv"] = d["panel"] - d["roster_mean"]
    w = d.pivot(index="project_num", columns="variant", values=["fix", "adv"])
    w = w[[(c, v) for c in ("fix", "adv") for v in ("main", "temp")]].dropna()
    w.columns = ["loss_main", "loss_temp", "adv_main", "adv_temp"]
    sec = pd.read_parquet(
        OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
    ).set_index("project_num")["code"]
    w["cluster"] = w.index.map(sec)
    assert w["cluster"].notna().all()

    def changes(s: np.ndarray) -> np.ndarray:
        lm, lt, am, at = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        return 100 * np.stack([lt / lm - 1, at / am - 1, (lt / at) / (lm / am) - 1], axis=-1)

    cols = ["loss_main", "loss_temp", "adv_main", "adv_temp"]
    s = w.groupby("cluster")[cols].sum().to_numpy()
    ix = rng.integers(0, len(s), size=(DRAWS, len(s)))
    lo, hi = np.percentile(changes(s[ix].sum(1)), [2.5, 97.5], axis=0)
    out = pd.DataFrame(
        {
            "quantity": ["loss", "advantage", "share"],
            "n": len(w),
            "change_pct": changes(s.sum(0)),
            "lo": lo,
            "hi": hi,
        }
    )
    out.to_csv(bd.ROUTES / ("temp_split" + ("_" + UNIT if UNIT else "") + ".csv"), index=False)
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
