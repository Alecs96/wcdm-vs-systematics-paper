#!/bin/bash
# CLiENT for one model on the real data, on one GPU: train the emulator, then
# sample it at T = 1 and check it against the true likelihood.
# Submit from the project directory:
#
#     sbatch slurm/client.sbatch lcdm
#     sbatch slurm/client.sbatch wcdm
#
# Output: runs/real/<model>/client/<date>_<model>/, with the T = 1 posterior in
# posterior_T1.npy. The log ends with the emulator's accuracy (mean |delta chi2|
# over 40 posterior draws): check it, CLiENT's own "converged" message is not
# an accuracy check.
#
#SBATCH --job-name=client
#SBATCH --output=logs/client_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --get-user-env

set -eo pipefail

model="${1:?usage: sbatch slurm/client.sbatch <lcdm|wcdm>}"
cd "$SLURM_SUBMIT_DIR"
source env.sh

config="yamls/client_$model.yaml"
[ -f "$config" ] || { echo "no such CLiENT config: $config"; exit 1; }
out="runs/real/$model/client"
mkdir -p "$out"

echo "model: $model | GPU: $CUDA_VISIBLE_DEVICES | node: $(hostname)"
echo "started: $(date)"
status=0
(
    cd "$CLIENT_DIR"
    python client.py "../$config" -n "$model" -o "../$out"
    run=$(ls -d "../$out"/*_"$model" | tail -1)
    python sample_posterior.py "$run" --yaml "../yamls/$model.yaml"
) || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
