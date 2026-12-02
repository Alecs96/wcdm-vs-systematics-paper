#!/bin/bash
# Submit the main fits (MCMC + minimiser, both models) for the signal mocks, one
# universe at a time. Run on the login node, from anywhere:
#
#     bash slurm/submit_signal.sh                  # all six signal universes
#     bash slurm/submit_signal.sh w-1.06 w-0.94    # only these, in this order
#
# Each universe gets two arrays of 50 mocks, wCDM 3 at a time and LCDM 1 at a
# time: 4 runs (16 cores), and both arrays finish together (~40 vs ~15 min per
# run). The next universe starts when both have ended (afterany: also after
# failures, so one bad run cannot stall the chain). ~12 h per universe.
# The +/-2 sigma universes go first: the PolyChord and CLiENT subsets use them.
# Finished mocks are skipped, so resubmitting is safe.

set -eo pipefail

cd "$(dirname "$0")/.."
labels=("$@")
[ ${#labels[@]} -gt 0 ] || labels=(w-1.06 w-0.94 w-1.03 w-0.97 w-1.09 w-0.91)
n=50

for label in "${labels[@]}"; do
    have=$(ls -d runs/"$label"/mock_* 2>/dev/null | wc -l | tr -d ' ')
    [ "$have" -ge "$n" ] || { echo "$label: only $have of $n mocks on disk; make them first"; exit 1; }
done

after=""
for label in "${labels[@]}"; do
    dep=()
    [ -n "$after" ] && dep=(--dependency="afterany:$after")
    w=$(sbatch --parsable "${dep[@]}" --array=0-$((n - 1))%3 slurm/mock_mcmc.sbatch "$label" wcdm)
    l=$(sbatch --parsable "${dep[@]}" --array=0-$((n - 1))%1 slurm/mock_mcmc.sbatch "$label" lcdm)
    echo "$label: wcdm job $w, lcdm job $l${after:+ (waits for $after)}"
    after="$w:$l"
done
echo "submitted ${#labels[@]} universes; check with: squeue -u $USER"
