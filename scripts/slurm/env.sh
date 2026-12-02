# Sourced by every sbatch script. Edit the three variables below for your cluster account.
#   ECHELON_MODULE  module that provides Python (MSU ICER default shown)
#   ECHELON_VENV    virtual environment with this package installed (pip install -e .)
#   ECHELON_ROOT    repository checkout on a fast file system (scratch)
# Keep the node constraint in the sbatch files matched to the CPU type the venv was built on. Compiled wheels built
# on newer CPUs crash with 'Illegal instruction' on older nodes.
ECHELON_MODULE=${ECHELON_MODULE:-Python/3.11.5-GCCcore-13.2.0}
ECHELON_VENV=${ECHELON_VENV:-/mnt/scratch/$USER/portfolio/env}
ECHELON_ROOT=${ECHELON_ROOT:-/mnt/scratch/$USER/portfolio/echelon-rl}

module purge
module load "$ECHELON_MODULE"
source "$ECHELON_VENV/bin/activate"
cd "$ECHELON_ROOT"

# One BLAS/OpenMP thread per allocated core, no oversubscription; unbuffered logs.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
mkdir -p results/logs

# Run a command so that Slurm's warning signal (sbatch --signal=B:USR1@180) reaches Python, which saves a
# checkpoint and exits with code 3. Then the job requeues itself and resumes from the checkpoint.
run_preemptible() {
    "$@" &
    local pid=$!
    trap 'echo "USR1 received, asking trainer to checkpoint"; kill -USR1 $pid' USR1
    trap 'kill -TERM $pid' TERM
    wait $pid; local code=$?
    # wait returns early when a trapped signal arrives; wait again for the real exit code.
    while kill -0 $pid 2>/dev/null; do wait $pid; code=$?; done
    if [ "$code" -eq 3 ]; then
        echo "requeueing job $SLURM_JOB_ID"
        scontrol requeue "$SLURM_JOB_ID"
    fi
    return $code
}
