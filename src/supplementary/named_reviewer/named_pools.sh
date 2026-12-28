#!/bin/bash
# The named reviewer in both reviewer pools and under three ways of naming (named_pools.py). Reads work/ and the
# candidate layers of due_tiers.sh.
#     bash src/supplementary/named_reviewer/named_pools.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-uv run -q python -I}
export SUPP_OUT=$PWD/work/out/supplementary/named_reviewer
export COI_SRC=$PWD/src COI_WORK=$PWD/work COPI=B UNIT=school TIERS=$SUPP_OUT/tiers.parquet
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-48}
$PY src/supplementary/named_reviewer/named_pools.py
