#!/bin/bash
# PolyChord evidence of one model on the real data, 14 MPI processes.
# Submit from the project directory:
#
#     sbatch slurm/polychord.sbatch lcdm
#     sbatch slurm/polychord.sbatch wcdm
#
# Uses num_repeats = 5d and seed 2 (see tools/run_polychord.py). Output goes to
# runs/real/<model>/polychord_5d/; the evidence is in chain.logZ there.
# Takes hours. Submitting the same command again resumes an unfinished run.
#
#SBATCH --job-name=polychord
#SBATCH --output=logs/polychord_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=14
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --get-user-env

set -eo pipefail

model="${1:?usage: sbatch slurm/polychord.sbatch <lcdm|wcdm>}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

yaml="yamls/$model.yaml"
[ -f "$yaml" ] || { echo "no such model file: $yaml"; exit 1; }
out="runs/real/$model/polychord_5d"
mkdir -p "$out"

echo "model: $model | processes: $SLURM_NTASKS | node: $(hostname)"
echo "started: $(date)"
status=0
mpirun -n "$SLURM_NTASKS" python tools/run_polychord.py "$yaml" "$out" --repeats 5d --seed 2 || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
