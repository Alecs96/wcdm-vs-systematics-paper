#!/bin/bash
# Submit the agreement checks: CLiENT on 20 mocks and PolyChord on 10, both models. Run on the
# login node, from anywhere:
#
#     bash slurm/submit_tier2.sh
#
# Subsets: CLiENT on null mocks 0-9 and w = -1.06, -0.94
# mocks 0-4; PolyChord on null 0-3 and w = -1.06, -0.94 mocks 0-2.
# Two chains run side by side; in each, every array waits for the previous one
# (afterany: also after failures):
#   CLiENT     4 runs at a time, each 1 GPU + 4 cores (the node has 4 GPUs);
#              ~9 (LCDM) and ~16 (wCDM) min per run: ~3 h
#   PolyChord  1 run at a time, 14 cores; ~4.1 (LCDM) and ~6.5 h (wCDM): ~4 days
# Together 30 of the node's 32 cores for the first ~3 h, then 14. Submit when
# the node is free. Finished runs (the pilot mock) are skipped, so resubmitting
# is safe.

set -eo pipefail

cd "$(dirname "$0")/.."

# chain <script> <runs at once> <label:ids> ...: one array per universe and
# model, one after the other
chain() {
    local script=$1 at_once=$2 after="" job dep label ids model
    shift 2
    for set in "$@"; do
        label=${set%%:*}
        ids=${set#*:}
        for model in lcdm wcdm; do
            dep=()
            [ -n "$after" ] && dep=(--dependency="afterany:$after")
            job=$(sbatch --parsable "${dep[@]}" --array="$ids%$at_once" "$script" "$label" "$model")
            echo "$script $label $model mocks $ids: job $job${after:+ (waits for $after)}"
            after=$job
        done
    done
}

chain slurm/mock_client.sbatch 4 w-1.00:0-9 w-1.06:0-4 w-0.94:0-4
chain slurm/mock_polychord.sbatch 1 w-1.00:0-3 w-1.06:0-2 w-0.94:0-2
echo "check with: squeue -u $USER"
