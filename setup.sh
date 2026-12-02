#!/bin/bash
# Build the whole environment on the cluster, from scratch. Run once, on the
# LOGIN node (compute nodes often have no internet):
#
#     bash setup.sh            # CPU-only TensorFlow
#     GPU=1 bash setup.sh      # TensorFlow with CUDA, for NVIDIA GPU nodes
#
# Safe to re-run: every step skips what is already in place.
# Produces venv/, packages/ (CLASS + PolyChord + data) and client/ (CLiENT).
set -euo pipefail

cd "$(dirname "$0")"
source env.sh

step() { echo; echo "=== $* ==="; }
fail() { echo "ERROR: $*" >&2; exit 1; }

# --- 1. preconditions -------------------------------------------------------
step "Checking the machine"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)' \
    || fail "need Python 3.10-3.12, found $("$PYTHON" --version 2>&1). Load a module in env.sh."
command -v gcc >/dev/null || fail "gcc not found. Load a gcc module in env.sh."
curl -sI --max-time 10 https://pypi.org >/dev/null \
    || fail "no internet from this node. Run setup.sh on the login node."
echo "python: $("$PYTHON" --version)   gcc: $(gcc -dumpversion)"
if command -v mpicc >/dev/null; then
    echo "MPI: $(command -v mpicc)"
else
    echo "WARNING: no MPI found. Chains will run one at a time and PolyChord"
    echo "         without MPI. Load an MPI module in env.sh to fix this."
fi

# --- 2. virtual environment -------------------------------------------------
step "Python packages"
if [ ! -d venv ]; then
    "$PYTHON" -m venv venv
fi
source venv/bin/activate
pip install --quiet --upgrade pip

if [ "${GPU:-0}" = "1" ]; then
    TF="tensorflow[and-cuda]==2.19.0"
else
    TF="tensorflow==2.19.0"
fi
# TensorFlow goes in the same call, so pip resolves everything together
pip install -r requirements.txt "$TF"

# mpi4py must be compiled against the cluster's own MPI, not a bundled one
if command -v mpicc >/dev/null; then
    pip install --no-binary=mpi4py "mpi4py==4.1.2"
fi

# --- 3. CLASS, PolyChord and the likelihood data -----------------------------
step "CLASS $CLASSY_REPO_VERSION, PolyChord, DESI DR2 + Pantheon+SH0ES data"
mkdir -p "$COBAYA_PACKAGES_PATH"
# components named, not via the yaml: cobaya-install cannot parse the one-line
# BBN likelihood in yamls/*.yaml
cobaya-install classy bao.desi_dr2 sn.pantheonplusshoes --packages-path "$COBAYA_PACKAGES_PATH" --no-set-global
cobaya-install polychord --packages-path "$COBAYA_PACKAGES_PATH" --no-set-global

# --- 4. CLiENT ----------------------------------------------------------------
step "CLiENT at commit $CLIENT_COMMIT"
if [ ! -d "$CLIENT_DIR" ]; then
    git clone https://github.com/AarhusCosmology/client_public.git "$CLIENT_DIR"
fi
git -C "$CLIENT_DIR" checkout --quiet "$CLIENT_COMMIT"
# Our T = 1 posterior sampler; it imports CLiENT modules, so it lives inside it
cp tools/sample_posterior.py "$CLIENT_DIR/"
# Two options of ours, off by default (target floor, keep rejected candidates);
# skipped if already applied
git -C "$CLIENT_DIR" apply --reverse --check "$PWD/tools/client_options.patch" 2>/dev/null \
    || git -C "$CLIENT_DIR" apply "$PWD/tools/client_options.patch"

mkdir -p logs runs   # SLURM will not create its log directory itself

# --- 5. verify ----------------------------------------------------------------
step "Verifying"
bash check.sh
