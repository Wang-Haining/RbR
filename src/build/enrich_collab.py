"""The enrichment curve for the collaboration clause (coauthor or shared NIH grant), k = 1 to 10.

    [UNIT=school] COPI=B uv run python -I src/build/enrich_collab.py specter2

Runs analysis_nih.py up to its tables (same sample, flags, ranking and random baseline) and writes
out/analysis_nih_B/fig_enrichment_collab.csv, and beside it enrichment_rows.parquet, the rows behind this curve and the
two of fig_enrichment.csv, which local/enrichment_from_rows.py reads.
"""

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
head = (HERE / "analysis_nih.py").read_text().split("\nrob = []")[0]
exec(compile(head, "analysis_nih_head", "exec"))
X = ranked(S, PRIMARY)
enrichment(X, "collab").assign(series="coauthor or shared NIH grant").to_csv(
    OUT / "fig_enrichment_collab.csv", index=False
)
X[["project_num", "agenda", "n", "rank", "band", "co20", "inst_only", "collab"]].to_parquet(
    OUT / "enrichment_rows.parquet", index=False
)
print("done", PRIMARY, file=sys.stderr)
