#!/bin/bash
# Every run of the repeated-sample check of the NIH test for use (src/planted_power.py): seed 42, 2,000 replicates each,
# 2,000 inner resamples (500 for the copy of the fixed-sample design of src/planted_signal.py).
#     bash src/local/planted_power.sh
# First the engine is compared with the model function lpm on explicit tables. The last runs are those behind the
# calibration of the lower limit (src/planted_power_calibrate.py): 40,000 samples without planting in eight independent
# streams of seed 42, and random placement again with 2.25% and 2.5% of applications added. About twenty minutes on a
# laptop, four or five runs at a time.
set -uo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=${PY:-uv run -q python -I}
R=results/nih/strategic/planted_power
mkdir -p $R work/out/planted_power
L=work/out/planted_power
run() { tag=$1; shift; $PY src/planted_power.py "$@" --tag "$tag" > "$L/$tag.log" 2>&1; echo "$tag exit $?" >> $L/run.status; }
date -u +"start %Y-%m-%dT%H:%M:%SZ" > $L/run.status
: > $R/validate.log
for cfg in "A move" "B move" "P move" "A add" "A bernoulli" "A sections"; do
  set -- $cfg
  $PY src/planted_power.py --world "$1" --plant "$2" --validate 2 >> $R/validate.log 2>&1
  echo "validate $1 $2 exit $?" >> $L/run.status
done
run A_move --world A --plant move &
run B_move --world B --plant move &
run F_inner500 --world F --plant move --inner 500 &
run F_inner2000 --world F --plant move --inner 2000 &
wait
run A_add --world A --plant add &
run A_bernoulli --world A --plant bernoulli &
run A_sections --world A --plant sections &
run P_move --world P --plant move &
wait
cal() { tag=$1; shift; $PY src/planted_power.py "$@" --sub calibration --tag "$tag" > "$L/calibration_$tag.log" 2>&1; echo "calibration $tag exit $?" >> $L/run.status; }
for k in 1 2 3 4; do cal "null_s$k" --world A --plant move --stream $k --shares 0 --reps 5000 & done
cal A_move_fine --world A --plant move --shares 0,0.25,0.5,1,1.5,2,2.25,2.5,3 &
wait
for k in 5 6 7 8; do cal "null_s$k" --world A --plant move --stream $k --shares 0 --reps 5000 & done
wait
date -u +"end %Y-%m-%dT%H:%M:%SZ" >> $L/run.status
$PY src/planted_power_table.py > $R/table.log 2>&1
echo "table exit $?" >> $L/run.status
$PY src/planted_power_calibrate.py > $R/calibration/calibrate.log 2>&1
echo "calibrate exit $?" >> $L/run.status
cat $L/run.status
