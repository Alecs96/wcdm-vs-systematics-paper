#!/bin/bash
# DIC and Savage-Dickey at shorter chain lengths, and the posterior mass of w
# inside the narrower priors, for every mock in results/table.csv
# (analysis/variants.py). ~15 s per mock, ~2 h for 500. Submit from the
# project directory, after analysis/collect.py:
#
#     sbatch slurm/variants.sbatch
#
# Results: results/variants.csv. Finished mocks are skipped, so resubmitting
# after a timeout continues where it stopped.
#
#SBATCH --job-name=variants
#SBATCH --output=logs/variants_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --get-user-env

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh

echo "started: $(date) | node: $(hostname)"
status=0
python analysis/variants.py || status=$?
echo "finished: $(date) | exit status: $status (0 = success)"
exit "$status"
