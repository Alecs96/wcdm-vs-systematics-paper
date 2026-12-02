#!/bin/bash
# Verify the environment. Run after setup.sh, and once on a compute node
# (sbatch slurm/check.sbatch): the login node passing does not prove the
# compute nodes can run the same binaries.
set -uo pipefail

cd "$(dirname "$0")"
source env.sh

status=0
check() {   # check "description" command...
    if "${@:2}" >/dev/null 2>&1; then echo "ok   $1"; else echo "FAIL $1"; status=1; fi
}

echo "--- versions"
python - <<'EOF'
import numpy, scipy, cobaya, tensorflow as tf
print(f"python {__import__('sys').version.split()[0]}  numpy {numpy.__version__}  "
      f"scipy {scipy.__version__}  cobaya {cobaya.__version__}  tensorflow {tf.__version__}")
gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs visible to TensorFlow: {len(gpus)}")
EOF

echo "--- components"
check "numpy is 1.x (CLASS and TensorFlow were built against it)" \
    python -c "import numpy; assert numpy.__version__.startswith('1.')"
# named, not via the yaml: cobaya-install cannot parse the one-line BBN likelihood
check "CLASS + DESI DR2 + Pantheon+SH0ES installed" \
    cobaya-install --test classy bao.desi_dr2 sn.pantheonplusshoes
check "PolyChord installed" \
    cobaya-install --test polychord
check "mpi4py (parallel chains)" \
    python -c "import mpi4py.MPI"
check "CLiENT importable" \
    bash -c "cd '$CLIENT_DIR' && python -c 'import likelihood.surrogate, likelihood.cobaya_wrapper'"

echo "--- likelihood values"
python tools/check_chi2.py 2>&1 | grep -E "^(ok|FAIL|  )" || status=1

echo "--- mock machinery (tests/)"
python -m pytest tests/ -q -p no:cacheprovider 2>&1 | tail -1 || status=1

echo
if [ $status -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit $status
