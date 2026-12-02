#!/bin/bash
# MCMC of one model on the real data: 4 chains in parallel (MPI), 1 core each.
# Submit from the project directory, one job per model:
#
#     sbatch slurm/mcmc.sbatch lcdm
#     sbatch slurm/mcmc.sbatch wcdm
#
# Output goes to runs/real/<model>/mcmc/. The run stops by itself when the four
# chains agree (R-1 < 0.01, set in the yaml). Submitting the same command again
# resumes an unfinished run; it never deletes one.
#
#SBATCH --job-name=mcmc
#SBATCH --output=logs/mcmc_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --get-user-env

set -eo pipefail

model="${1:?usage: sbatch slurm/mcmc.sbatch <lcdm|wcdm>}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

yaml="yamls/$model.yaml"
[ -f "$yaml" ] || { echo "no such model file: $yaml"; exit 1; }
out="runs/real/$model/mcmc"
mkdir -p "$out"

echo "model: $model | chains: $SLURM_NTASKS | threads per chain: $OMP_NUM_THREADS | node: $(hostname)"
echo "started: $(date)"
# The cluster keeps no job history (no sacct), so the log records the outcome itself
status=0
mpirun -n "$SLURM_NTASKS" cobaya-run "$yaml" --resume -o "$out/chain" || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
