#!/bin/bash
# Fits derived from the unit tables of the NIH test for use, with former members as the comparison and the
# institutional tie counted by school.
#     bash src/local/use_derived.sh
# Reads work/out/open/strategic_{B,A,B_all}_past_school (build/strategic_full.py with UNIT=school USE_PAST=1 and
# COPI=B, COPI=A or USE_ALL=1) and the coded tables of build/export.py tables (data/nih), and writes a folder derived/ in
# the first and the last.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run -q python -I}
O=work/out/open; B=$O/strategic_B_past_school; A=$O/strategic_A_past_school; ALL=$O/strategic_B_all_past_school
mkdir -p "$B/derived/strategic" "$ALL/derived"
$PY src/use_seen_unseen.py "$B/units.parquet" "$B/derived/seen_unseen.csv" > "$B/derived/seen_unseen.log"
$PY src/use_seen_unseen.py "$ALL/units.parquet" "$ALL/derived/seen_unseen.csv" > "$ALL/derived/seen_unseen.log"
$PY src/local/run_on_units.py src/use_bands.py "$B" "$B/derived" > "$B/derived/use_bands.log"
$PY src/local/run_on_units.py src/planted_signal.py "$B" "$B/derived" > "$B/derived/planted_signal.log"
$PY src/local/run_on_units.py src/use_balance_fit.py "$B" "$B/derived" > "$B/derived/use_balance_fit.log"
# repeat_collab.py joins the coded tables with one another, so it reads the coded copy of the same unit table
$PY src/local/run_with_units.py repeat_collab data/nih/strategic/units.parquet "$B/derived" > "$B/derived/repeat_collab.log"
$PY src/local/run_with_units.py use_labels_fixed "$B/units.parquet" "$A/units.parquet" "$B/derived" > "$B/derived/use_labels_fixed.log"
