#!/bin/bash
# The targeted institution chosen from the earlier rosters, with schools and candidates read from records dated before
# the due date (choices.py). Reads work/ and the per-application table of panelfit_nih.py.
#     bash src/supplementary/known_at_due_date/choices.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-uv run -q python -I}
export COI_SRC=$PWD/src COI_WORK=$PWD/work COPI=B UNIT=school
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY src/supplementary/known_at_due_date/choices.py work/out/panel_fit_routes_school/nih_by_application.parquet \
  work/out/supplementary/known_at_due_date results/supplementary/known_at_due_date
