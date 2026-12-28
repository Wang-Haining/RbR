#!/bin/bash
# Candidate team members by collaboration distance for the reviewers of the meeting roster and of the rosters
# before the due date (due_tiers.py). The script writes to out/school_rule and tmp of its work folder, so it gets a
# folder of its own whose other entries are links to work/.
#     bash src/supplementary/named_reviewer/due_tiers.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-uv run -q python -I}
W=$PWD/work
export SUPP_OUT=$W/out/supplementary/named_reviewer
export COI_SRC=$PWD/src COI_WORK=$SUPP_OUT/work COPI=B
export STORED_UNITS=$W/out/school_rule/units.parquet STORED_ROWS=$W/out/school_rule/rows.parquet
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "$COI_WORK/out/school_rule" "$COI_WORK/tmp"
ln -sfn "$W/in" "$COI_WORK/in"
ln -sfn "$W/emb" "$COI_WORK/emb"
for f in "$W"/out/*; do
  b=$(basename "$f")
  case $b in school_rule | supplementary) continue ;; esac
  [ -e "$COI_WORK/out/$b" ] || ln -s "$f" "$COI_WORK/out/$b"
done
$PY src/supplementary/named_reviewer/due_tiers.py
