#!/bin/bash
# Figs. 2, 4b, 4c and 5, Supplementary Fig. 1, Extended Data Figs. 4 and 5, Extended Data Tables 3 and 4 and two
# checks, from the coded tables. The few numbers of these items that need other tables are named in Section 4 of
# data/README.md.
#     bash src/local/from_tables.sh
# COI_WORK points the scripts to data/work, which has the layout of the working folder. Every output goes over its file
# in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run -q python -I}
export COI_WORK=data/work PRICE_BBSRC=data/bbsrc/price_by_application.parquet UNIT=school
OUT=data/work/out; ROUTES=$OUT/panel_fit_routes_pub
SECTIONS=$OUT/strategic_B/loophole_by_application.parquet
POOLS=data/nih/named_reviewer/pools_by_application.parquet
R=results; COST=$R/nih/panel_fit/routes; SUPP=$R/supplementary

echo "Figs. 2a, 5b and 5c and Extended Data Table 3"
for s in edge sums benchmark temp_split foresight_temp bbsrc_common; do $PY src/panelfit_$s.py > $ROUTES/$s.log; done
for t in edge_table edge_sums benchmark_table temp_split foresight_temp foresight_temp_relative; do
  cp $ROUTES/${t}_school.csv $COST/$t.csv
done
cp $ROUTES/bbsrc_core_common.csv $COST/

echo "Supplementary Fig. 1"
$PY src/supplementary/common_sample/common_sample.py $OUT/panel_fit_routes_school/nih_by_application.parquet \
  $SECTIONS $SUPP/common_sample > $ROUTES/common_sample.log

echo "Fig. 2c and Extended Data Fig. 5b, c"
$PY src/supplementary/named_reviewer/named_full.py $POOLS $SECTIONS $SUPP/named_reviewer > $ROUTES/named_full.log
$PY src/supplementary/named_reviewer/named_variants.py $POOLS $SECTIONS $SUPP/named_reviewer/named_full_long.csv \
  $SUPP/named_reviewer > $ROUTES/named_variants.log

echo "Cost with errors in the assignment"
$PY src/local/noisy_from_rows.py data/nih/panel_fit/noisy_by_application.parquet $SECTIONS \
  $R/nih/panel_fit/noisy_assignment/noisy_table.csv

echo "Fig. 4b and the NIH row of Fig. 4c"
$PY src/use_exante/fig4_numbers.py > $OUT/use_exante/fig4_numbers.log
$PY src/use_exante/history.py > $OUT/use_exante/history.log

echo "Fig. 4c, BBSRC and SNSF"
$PY src/uk_unified/uk_seen_unseen.py data/uk_use/strict_rows.parquet $R/uk_use/strict_estimates.csv
$PY src/local/snsf_use_from_rows.py data/snsf/use_rows.parquet $R/snsf/use_estimates.csv

echo "The NIH test by attendance"
$PY src/local/use_test_from_units.py data/nih/strategic/units.parquet $R/nih/strategic
$PY src/use_seen_unseen.py data/nih/strategic_all/units.parquet $R/nih/strategic_all/seen_unseen.csv \
  > $R/nih/strategic_all/seen_unseen.log

echo "Use at BBSRC and MRC against former members"
$PY src/local/uk_use_from_units.py data/uk_use/units.parquet $R/uk_use/past_estimates.csv

echo "Extended Data Fig. 4"
$PY src/local/enrichment_from_rows.py data/nih/analysis/enrichment_rows.parquet $R/nih/analysis

echo "Extended Data Fig. 5a, NIH candidates by closeness"
$PY src/build/distance_school.py $OUT $R/nih/collab/distance_opportunity.csv
$PY src/build/distance_benchmark.py $OUT $SECTIONS $R/nih/collab/distance_benchmark.csv

echo "Extended Data Table 4 and the table by service at the meeting"
$PY src/use_exante/estimates.py > $OUT/use_exante/estimates.log
cp $OUT/use_exante/estimates.csv $R/nih/use_exante/
