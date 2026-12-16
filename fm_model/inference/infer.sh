#!/bin/bash
# Sample a trained redshift flow model on this machine's GPU (the local
# counterpart of model_infer.slurm, which is for Explorer).
#
# Usage:
#   ./infer.sh --run-name NAME [more args for model_infer.py]
#   ./infer.sh --run-name profiles_baseline
#   ./infer.sh --run-name profiles_baseline --checkpoint best_nmad --splits test
#   python3 model_infer.py --help        # every option
#
# Results go to radii_model/inference_results/<run name>/. Launches itself in
# a detached screen session named "infer_<run name>"; output also goes to a
# log file.
#   screen -r infer_<run name>   # attach (detach again with Ctrl-a d)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR=/home/erichabjan/research/galaxy_clusters/sandbox_notebooks/ml_redshift_logs
ENV_NAME=cluster_env

if [[ "${1:-}" != "--in-screen" ]]; then
    RUN_NAME=""
    args=("$@")
    for ((i = 0; i < ${#args[@]}; i++)); do
        if [[ "${args[$i]}" == "--run-name" ]]; then RUN_NAME="${args[$((i + 1))]}"; fi
    done
    if [[ -z "$RUN_NAME" ]]; then
        echo "Usage: ./infer.sh --run-name NAME [args for model_infer.py]"
        exit 1
    fi
    SESSION="infer_${RUN_NAME}"
    if screen -ls | grep -q "[0-9]\.${SESSION}[[:space:]]"; then
        echo "A screen session named '$SESSION' is already running:"
        screen -ls | grep "\.${SESSION}[[:space:]]"
        exit 1
    fi
    mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SESSION}_$(date +%Y%m%d_%H%M%S).log"
    screen -dmS "$SESSION" bash "$SCRIPT_DIR/$(basename "$0")" --in-screen "$LOG" "$@"
    echo "Started screen session '$SESSION'"
    echo "  attach: screen -r $SESSION"
    echo "  log:    $LOG"
    exit 0
fi

# Inner call: runs inside screen
shift
LOG="$1"; shift
exec > >(tee -a "$LOG") 2>&1
echo "=== inference started $(date) on $(hostname) ==="
echo "args: $*"

source ~/miniforge3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
PYTHON=("$CONDA_PREFIX/bin/python3" -u)

# jax-cuda13 ships its own CUDA libraries; see train.sh
unset LD_LIBRARY_PATH XLA_FLAGS
export XLA_PYTHON_CLIENT_PREALLOCATE=false

"${PYTHON[@]}" -c "import jax, sys; d = jax.devices(); print('jax', jax.__version__, d); sys.exit(0 if any(x.platform == 'gpu' for x in d) else 1)"

cd "$SCRIPT_DIR"
status=0
"${PYTHON[@]}" "$SCRIPT_DIR/model_infer.py" "$@" || status=$?
echo "=== inference finished $(date) with exit code $status ==="
exit $status
