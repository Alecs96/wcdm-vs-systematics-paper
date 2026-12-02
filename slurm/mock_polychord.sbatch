#!/bin/bash
# Fit mocks with one method: PolyChord evidence (nlive 500, 5d). Hours per mock.
# One array task per mock; the array index is the mock number. Submit from the
# project directory, after making the mocks (python mocks/make_mocks.py ...):
#
#     sbatch --array=0-0      slurm/mock_polychord.sbatch w-1.00 wcdm    # pilot: mock 0
#     sbatch --array=0-199%4  slurm/mock_polychord.sbatch w-1.00 wcdm    # 200 mocks, 4 at a time
#     sbatch --array=0,1      slurm/mock_polychord.sbatch w-0.94 wcdm -1.2 -0.8   # narrower prior on w
#
# Results: runs/<label>/mock_<id>/<model>/polychord/result.json (with a prior on
# w: polychord_w<low>_<high>/). Finished mocks are
# skipped and interrupted ones resume, so resubmitting the same command is safe.
#
#SBATCH --job-name=mock_polychord
#SBATCH --output=logs/mock_polychord_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=14
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --get-user-env

set -eo pipefail

label="${1:?usage: sbatch --array=<ids> slurm/mock_polychord.sbatch <label> <lcdm|wcdm>}"
model="${2:?usage: sbatch --array=<ids> slurm/mock_polychord.sbatch <label> <lcdm|wcdm>}"
mock_id="${SLURM_ARRAY_TASK_ID:?submit with --array}"
prior=()
[ -n "${3:-}" ] && prior=(--w-prior "$3" "${4:?give both ends of the prior on w}")
cd "$SLURM_SUBMIT_DIR"
source env.sh

echo "universe: $label | mock: $mock_id | model: $model | method: polychord ${prior[*]:+(${prior[*]}) }| node: $(hostname)"
echo "started: $(date)"
status=0
mpirun -n "$SLURM_NTASKS" python mocks/fit_mock.py "$label" "$mock_id" "$model" polychord "${prior[@]}" || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
