#!/bin/bash
# Fit mocks with one method: MCMC (4 chains), then the minimiser from the chains. ~15-20 min per mock.
# One array task per mock; the array index is the mock number. Submit from the
# project directory, after making the mocks (python mocks/make_mocks.py ...):
#
#     sbatch --array=0-0      slurm/mock_mcmc.sbatch w-1.00 wcdm    # pilot: mock 0
#     sbatch --array=0-199%4  slurm/mock_mcmc.sbatch w-1.00 wcdm    # 200 mocks, 4 at a time
#     sbatch --array=0,1%3    slurm/mock_mcmc.sbatch w-0.94 wcdm extend   # resume, stricter stop
#
# Results: runs/<label>/mock_<id>/<model>/mcmc/result.json. Finished mocks are
# skipped and interrupted ones resume, so resubmitting the same command is safe.
#
#SBATCH --job-name=mock_mcmc
#SBATCH --output=logs/mock_mcmc_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --get-user-env

set -eo pipefail

label="${1:?usage: sbatch --array=<ids> slurm/mock_mcmc.sbatch <label> <lcdm|wcdm>}"
model="${2:?usage: sbatch --array=<ids> slurm/mock_mcmc.sbatch <label> <lcdm|wcdm>}"
extend=""
[ "${3:-}" = extend ] && extend=--extend
[ -z "${3:-}" ] || [ -n "$extend" ] || { echo "third argument must be 'extend'"; exit 1; }
mock_id="${SLURM_ARRAY_TASK_ID:?submit with --array}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

echo "universe: $label | mock: $mock_id | model: $model | method: mcmc ${extend:+(extend) }| node: $(hostname)"
echo "started: $(date)"
status=0
mpirun -n "$SLURM_NTASKS" python mocks/fit_mock.py "$label" "$mock_id" "$model" mcmc $extend || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
