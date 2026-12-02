#!/bin/bash
# Make mock data on the compute node: <n> mocks for each universe label given.
# One process, about a minute in total. Submit from the project directory:
#
#     sbatch slurm/make_mocks.sbatch 50 w-1.09 w-1.06 w-1.03 w-0.97 w-0.94 w-0.91
#
# Results: runs/<label>/mock_<id>/data.npz. Existing mocks are never
# overwritten, so resubmitting the same command is safe. The log ends with the
# number of mocks per universe.
#
#SBATCH --job-name=make_mocks
#SBATCH --output=logs/make_mocks_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --get-user-env

set -eo pipefail

n="${1:?usage: sbatch slurm/make_mocks.sbatch <n> <label> [<label> ...]}"
shift
[ $# -gt 0 ] || { echo "usage: sbatch slurm/make_mocks.sbatch <n> <label> [<label> ...]"; exit 1; }
cd "$SLURM_SUBMIT_DIR"
source env.sh
export COBAYA_NOMPI=1   # single process: without it Cobaya loads MPI and can crash

echo "making $n mocks for: $* | node: $(hostname)"
echo "started: $(date)"
status=0
for label in "$@"; do
    python mocks/make_mocks.py "$label" --n "$n" || status=$?
done
for label in "$@"; do
    echo "$label: $(ls -d runs/"$label"/mock_* 2>/dev/null | wc -l) mocks on disk"
done
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
