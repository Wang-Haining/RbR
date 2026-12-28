"""The enrichment of ties among the highest-fit reviewers (Extended Data Fig. 4), from the stored rows.

    uv run python -I src/local/enrichment_from_rows.py <enrichment_rows.parquet> <out dir>

One row is a scored standing reviewer of an application: rank by fit, fifth of paper counts and ties, as stored by
build/enrich_collab.py. The curves come from enrichment() of build/analysis_nih.py, taken from its source because that
script reads the linked tables when it runs. Writes fig_enrichment.csv and fig_enrichment_collab.csv.
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "build" / "analysis_nih.py"
tree = ast.parse(SRC.read_text())
tree.body = [n for n in tree.body if getattr(n, "name", "") in ("boot_counts", "enrichment")]
ns = {"np": np, "pd": pd}
exec(compile(tree, str(SRC), "exec"), ns)

rows, out = pd.read_parquet(sys.argv[1]), Path(sys.argv[2])
FILES = {
    "fig_enrichment.csv": {"co20": "coauthor <= 20 authors", "inst_only": "same institution only"},
    "fig_enrichment_collab.csv": {"collab": "coauthor or shared NIH grant"},
}
for name, series in FILES.items():
    curves = [ns["enrichment"](rows, flag).assign(series=label) for flag, label in series.items()]
    pd.concat(curves).to_csv(out / name, index=False)
    print(name, pd.concat(curves).query("k == 1")[["series", "ratio", "lo", "hi"]].to_string(index=False))
