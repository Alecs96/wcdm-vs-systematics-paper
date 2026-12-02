#!/bin/bash
# Fit mocks with one method: CLiENT on one GPU: train, then sample at T = 1 with the accuracy check.
# One array task per mock; the array index is the mock number. Submit from the
# project directory, after making the mocks (python mocks/make_mocks.py ...):
#
#     sbatch --array=0-0      slurm/mock_client.sbatch w-1.00 wcdm    # pilot: mock 0
#     sbatch --array=0-199%4  slurm/mock_client.sbatch w-1.00 wcdm    # 200 mocks, 4 at a time
#     sbatch --array=0-9%4    slurm/mock_client.sbatch w-1.00 wcdm AD # a variant (fit_mock.py)
#
# Results: runs/<label>/mock_<id>/<model>/client/result.json (client_<variant>/
# for a variant). Finished mocks are skipped and an interrupted one starts its
# training again, so resubmitting the same command is safe.
#
#SBATCH --job-name=mock_client
#SBATCH --output=logs/mock_client_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --get-user-env

set -eo pipefail

label="${1:?usage: sbatch --array=<ids> slurm/mock_client.sbatch <label> <lcdm|wcdm>}"
model="${2:?usage: sbatch --array=<ids> slurm/mock_client.sbatch <label> <lcdm|wcdm>}"
variant="${3:-}"
mock_id="${SLURM_ARRAY_TASK_ID:?submit with --array}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

echo "universe: $label | mock: $mock_id | model: $model | method: client ${variant:+(variant $variant) }| node: $(hostname)"
echo "started: $(date)"
status=0
python mocks/fit_mock.py "$label" "$mock_id" "$model" client ${variant:+--variant "$variant"} || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
