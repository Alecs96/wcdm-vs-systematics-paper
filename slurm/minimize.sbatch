#!/bin/bash
# Best fit of one model on the real data, after its MCMC has finished.
# Submit from the project directory, one job per model:
#
#     sbatch slurm/minimize.sbatch lcdm
#     sbatch slurm/minimize.sbatch wcdm
#
# Cobaya's --minimize starts one minimisation from the best point of each of the
# 4 MCMC chains (one MPI process per chain) and keeps the lowest. Agreement of
# the 4 results is the check that the true minimum was found. Results are
# written next to the chains: runs/real/<model>/mcmc/chain.minimum(.txt).
#
# Takes seconds. The minimiser cannot resume: if a result already exists, the
# job does nothing (delete chain.minimum* by hand to redo it).
#
#SBATCH --job-name=minimize
#SBATCH --output=logs/minimize_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --get-user-env

set -eo pipefail

model="${1:?usage: sbatch slurm/minimize.sbatch <lcdm|wcdm>}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

yaml="yamls/$model.yaml"
chains="runs/real/$model/mcmc"
[ -f "$yaml" ] || { echo "no such model file: $yaml"; exit 1; }
[ -f "$chains/chain.1.txt" ] || { echo "no MCMC chains in $chains: run the MCMC first"; exit 1; }
if [ -f "$chains/chain.minimum.txt" ]; then
    echo "best fit already exists in $chains, nothing to do"
    exit 0
fi

echo "model: $model | starts: $SLURM_NTASKS | node: $(hostname)"
echo "started: $(date)"
status=0
mpirun -n "$SLURM_NTASKS" cobaya-run "$yaml" --minimize -o "$chains/chain" || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
