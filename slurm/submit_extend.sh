#!/bin/bash
# Extend the wCDM MCMC chains of the mocks whose Savage-Dickey ln B is too
# noisy to trust its sign (fit_mock.py --extend). Run on the login node, from
# anywhere, after analysis/collect.py has filled lnB_sddr_error:
#
#     bash slurm/submit_extend.sh
#
# Selection: |ln B| < 2 x its chain-to-chain error (infinite errors included),
# or -1 < ln B < 0.5: short chains bias ln B low in the tail (w-0.94 mock 0:
# -0.54 before, -0.00 after extending), by more than the chain-to-chain error,
# so a mock just below the cut may belong above it. Plus w-0.94 mocks 0 and 1,
# where PolyChord checks the result. Only wCDM:
# Savage-Dickey uses only the wCDM posterior. One array per universe, 3 runs at
# a time (12 cores), each waiting for the previous one (afterany: also after
# failures). Already-extended mocks are skipped, so resubmitting is safe.
# Afterwards: python analysis/collect.py --refresh

set -eo pipefail

cd "$(dirname "$0")/.."

# "<label> <ids>" per universe, e.g. "w-0.94 0,1,17"
selection=$(python - <<'EOF'
import csv
picked = {("w-0.94", 0), ("w-0.94", 1)}
for r in csv.DictReader(open("results/table.csv")):
    lnB, err = float(r["lnB_sddr"]), float(r["lnB_sddr_error"])
    if abs(lnB) < 2 * err or -1 < lnB < 0.5:       # inf: always; window: the bias
        picked.add((r["label"], int(r["mock"])))
labels = sorted({label for label, _ in picked})
for label in labels:
    print(label, ",".join(str(i) for i in sorted(i for l, i in picked if l == label)))
EOF
)

after=""
total=0
while read -r label ids; do
    dep=()
    [ -n "$after" ] && dep=(--dependency="afterany:$after")
    job=$(sbatch --parsable "${dep[@]}" --array="$ids%3" slurm/mock_mcmc.sbatch "$label" wcdm extend)
    echo "$label wcdm mocks $ids: job $job${after:+ (waits for $after)}"
    after=$job
    total=$((total + $(echo "$ids" | tr ',' '\n' | wc -l)))
done <<< "$selection"
echo "$total mocks; check with: squeue -u $USER"
