# Source this before any work, on the cluster or in a job script:
#     source env.sh
#
# It is the ONE place that knows about the machine. If a module name or path is
# wrong, fix it here and nowhere else.

# --- cluster modules --------------------------------------------------------
# Fill in with the names from `module avail` on the cluster. Needed:
#   a Python 3.10-3.12, a gcc >= 6.4 (for CLASS), and an MPI (for chains and
#   PolyChord). Leave commented out what the system already provides.
# module load python/3.12
# module load gcc
# module load openmpi

# --- project paths ----------------------------------------------------------
export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COBAYA_PACKAGES_PATH="$PROJECT_DIR/packages"   # CLASS, PolyChord, data
export CLIENT_DIR="$PROJECT_DIR/client"               # CLiENT source

# Pinned upstream versions (the ones validated on the laptop)
export CLASSY_REPO_VERSION="v3.4.0"                   # read by cobaya-install
export CLIENT_COMMIT="f09273f"

# --- runtime ----------------------------------------------------------------
if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
    source "$PROJECT_DIR/venv/bin/activate"
fi

# Threads: use exactly the cores the job requested, and 1 outside a job.
# Unset, CLASS, numpy and TensorFlow each start one thread per core of the
# MACHINE (32 on our GPU node), whatever the job asked for. With several
# processes per job, that overloads the node and slows everyone down.
NTHREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NTHREADS"          # CLASS (and OpenMP code)
export OPENBLAS_NUM_THREADS="$NTHREADS"     # numpy / scipy linear algebra
export MKL_NUM_THREADS="$NTHREADS"
export TF_NUM_INTRAOP_THREADS="$NTHREADS"   # TensorFlow on the CPU
export TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=3                         # silence TensorFlow chatter
# By default TensorFlow reserves ALL memory on every GPU it can see, which
# blocks other users of the shared node. Take only what is actually needed.
export TF_FORCE_GPU_ALLOW_GROWTH=true
# The node does not enforce GPU requests: a job that asked for no GPU still sees
# all four, and TensorFlow would use them. SLURM sets CUDA_VISIBLE_DEVICES only
# for jobs that ask (--gres=gpu:1); hide the GPUs from every other job.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES+set}" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi
# Stop OpenMPI's hardware scan from probing the X display, which prints
# "Authorization required, but no authorization protocol specified"
export HWLOC_COMPONENTS=-gl
