#!/bin/bash
# Fit of the reviewers ranked first to eighth, for every application (by_application.py). Reads work/.
#     bash src/supplementary/fit_by_rank/by_application.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-uv run -q python -I}
export SUPP_OUT=$PWD/work/out/supplementary/fit_by_rank
export COI_SRC=$PWD/src COI_WORK=$PWD/work COPI=B UNIT=school
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-24}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY src/supplementary/fit_by_rank/by_application.py
