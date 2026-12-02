#!/bin/bash
# Submit the CLiENT variants against the empty start found in the CLiENT tests
# (CLIENT_VARIANTS in mocks/fit_mock.py). Run on the login node, from anywhere:
#
#     bash slurm/submit_client_fixes.sh               # A, AC, AD, ACD
#     bash slurm/submit_client_fixes.sh AD ACD        # only these, in this order
#
# wCDM only (LCDM never failed), on null mocks 0-9, where the default settings
# failed 4 times in 10. One array per variant, 4 runs at a time (1 GPU + 4
# cores each), each waiting for the previous one (afterany: also after
# failures). ~15-40 min per run: ~1-1.5 h per variant, ~4-6 h in all.
# Results go to runs/w-1.00/mock_<id>/wcdm/client_<variant>/; compare with
#     python analysis/tier2.py --variant <variant>
# Finished runs are skipped, so resubmitting is safe.

set -eo pipefail

cd "$(dirname "$0")/.."
variants=("$@")
[ ${#variants[@]} -gt 0 ] || variants=(A AC AD ACD)

after=""
for variant in "${variants[@]}"; do
    dep=()
    [ -n "$after" ] && dep=(--dependency="afterany:$after")
    job=$(sbatch --parsable "${dep[@]}" --array=0-9%4 slurm/mock_client.sbatch w-1.00 wcdm "$variant")
    echo "variant $variant: job $job${after:+ (waits for $after)}"
    after=$job
done
echo "check with: squeue -u $USER"
