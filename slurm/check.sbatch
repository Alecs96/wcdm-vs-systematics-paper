#!/bin/bash
# Run check.sh on a compute node. Submit from the project directory:
#     sbatch slurm/check.sbatch
#
#SBATCH --job-name=check
#SBATCH --output=logs/check_%j.log
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --get-user-env

cd "$SLURM_SUBMIT_DIR"
bash check.sh
