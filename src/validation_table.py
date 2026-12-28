"""Validation of the three closeness measures against NIH's own judgments, with the chance value beside each
number.

    uv run python -I src/validation_table.py

V1: rank of the true study section among sections that met in the same cycle (all sections, and sections of
the same IRG). V2: rank of a standing reviewer on their own funded R01 among the standing members of a meeting
they attended. Chance for a rank among n candidates: top-1 share 1/n, reciprocal rank H_n / n, percentile 50.
Writes results/nih/validation_table.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS  # noqa: E402

D = RESULTS / "nih"
V1 = pd.read_csv(DATA / "nih" / "validate_v1.csv")
V2 = pd.read_csv(DATA / "nih" / "validate_v2.csv")


def H(n):
    return np.array([np.sum(1 / np.arange(1, int(k) + 1)) for k in n])


rows = []
for m, x in V1.groupby("measure"):
    y = x.dropna(subset=["rank_irg"])
    z = V2[V2["measure"] == m]
    rows.append(
        {
            "measure": m,
            "v1_n": len(x),
            "v1_sections_median": x["n_sections"].median(),
            "v1_top1_%": 100 * (x["rank"] == 1).mean(),
            "v1_top1_chance_%": 100 * (1 / x["n_sections"]).mean(),
            "v1_mrr": (1 / x["rank"]).mean(),
            "v1_mrr_chance": (H(x["n_sections"]) / x["n_sections"]).mean(),
            "irg_n": len(y),
            "irg_sections_median": y["n_irg"].median(),
            "irg_top1_%": 100 * (y["rank_irg"] == 1).mean(),
            "irg_top1_chance_%": 100 * (1 / y["n_irg"]).mean(),
            "irg_mrr": (1 / y["rank_irg"]).mean(),
            "irg_mrr_chance": (H(y["n_irg"]) / y["n_irg"]).mean(),
            "v2_n": len(z),
            "v2_reviewers_median": z["n"].median(),
            "v2_self_first_%": 100 * (z["rank"] == 1).mean(),
            "v2_self_first_chance_%": 100 * (1 / z["n"]).mean(),
            "v2_percentile": 100 * ((z["rank"] - 1) / (z["n"] - 1)).mean(),
        }
    )
t = pd.DataFrame(rows).set_index("measure").reindex(["tfidf", "specter2", "medcpt"])
t.to_csv(D / "validation_table.csv")
print(t.round(3).T.to_string())
