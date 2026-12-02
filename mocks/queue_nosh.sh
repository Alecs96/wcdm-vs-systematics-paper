#!/bin/bash
# Overnight queue for the mocks without SH0ES, on the laptop.
#
#   mocks/queue_nosh.sh minimize   # all minimiser fits, 8 at a time
#   mocks/queue_nosh.sh chains     # MCMC audit: 10 mocks per set, 2 runs of 4 cores
#   mocks/queue_nosh.sh one nosh-w-1.00 0     # the minimiser fits of one mock
#
# minimize: for each mock, the joint fits first (LCDM, then wCDM), then each
# dataset alone, both models. The offset sets (nosh-step, nosh-z2, nosh-linear,
# nosh-step04) share their DESI data with nosh-w-1.00 (same noise, offset on the
# supernovae only), so their DESI-alone fits are not repeated. SETS="..." before
# the command limits the queue to some sets. Then the omega_b-free supernova-only check on
# nosh-w-1.00 mocks 0-49. Failed fits are listed in runs/nosh_failed.txt;
# rerunning the queue skips finished fits.
cd "$(dirname "$0")/.." || exit 1
# run from an environment with requirements.txt installed and COBAYA_PACKAGES_PATH set
export OMP_NUM_THREADS=1
SETS=${SETS:-"nosh-w-1.00 nosh-w-0.91 nosh-step nosh-z2 nosh-linear nosh-step04"}
FAILED=runs/nosh_failed.txt

fit() {      # label id model [--data ...]: one minimiser fit, logged next to its result
  local label=$1 id=$2 model=$3; shift 3
  local tag="$*"
  local log="runs/$label/logs/$(printf %03d "$id")_${model}${tag:+_${tag// /_}}.log"
  mkdir -p "runs/$label/logs"
  COBAYA_NOMPI=1 python mocks/fit_mock.py "$label" "$id" "$model" minimize "$@" > "$log" 2>&1 \
    || echo "$label $id $model minimize $*" >> "$FAILED"
}
one_mock() {
  local label=$1 id=$2
  fit "$label" "$id" lcdm; fit "$label" "$id" wcdm
  for model in lcdm wcdm; do fit "$label" "$id" $model --data sn; done
  case $label in nosh-step|nosh-z2|nosh-linear|nosh-step04) ;; *)
    for model in lcdm wcdm; do fit "$label" "$id" $model --data desi; done ;; esac
}
export -f fit one_mock; export FAILED

case $1 in
minimize)
  for id in $(seq 0 199); do for label in $SETS; do echo "$label $id"; done; done \
    | xargs -P 8 -L 1 bash -c 'one_mock "$@"' _
  for id in $(seq 0 49); do for model in lcdm wcdm; do echo "nosh-w-1.00 $id $model --data sn --omega-b-free"; done; done \
    | xargs -P 8 -L 1 bash -c 'fit "$@"' _
  echo "minimize queue done: $(date)" ;;
chains)
  for id in $(seq 0 9); do for label in $SETS; do for model in lcdm wcdm; do echo "$label $id $model"; done; done; done \
    | xargs -P 2 -L 1 bash -c 'mkdir -p runs/$0/logs; mpirun -n 4 python mocks/fit_mock.py $0 $1 $2 mcmc \
        > runs/$0/logs/$(printf %03d $1)_$2_mcmc.log 2>&1 || echo "$0 $1 $2 mcmc" >> '"$FAILED"
  echo "chains queue done: $(date)" ;;
one) one_mock "$2" "$3" ;;
*) echo "usage: $0 minimize|chains|one LABEL ID"; exit 1 ;;
esac
