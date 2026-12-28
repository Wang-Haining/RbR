#!/bin/bash
# The aimed institution chosen on papers that neither seat the panel nor measure the loss: the third set of papers
# for every reviewer (third_scores.py), then both choices on the reviewers who have all three sets (three_parts.py).
#     bash src/supplementary/separate_papers/three_parts.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-uv run -q python -I}
export SUPP_OUT=$PWD/work/out/supplementary/separate_papers
export COI_SRC=$PWD/src COI_WORK=$PWD/work COPI=B THIRD=$SUPP_OUT/third.npy
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-48}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$SUPP_OUT"
[ -s "$THIRD" ] || $PY src/supplementary/separate_papers/third_scores.py
UNIT=school $PY src/supplementary/separate_papers/three_parts.py
