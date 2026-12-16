#!/bin/bash
# Train the redshift flow model on this machine's GPU (the local counterpart
# of jax_cnn.slurm, which is for Explorer).
#
# Usage:
#   ./train.sh --run-name NAME [more args for train_redshift_flow.py]
#   ./train.sh --run-name profiles_baseline
#   ./train.sh --run-name small --profile-conv-features 16 32 --velocity-width 48
#   python3 train_redshift_flow.py --help        # every option
#
# Launches itself in a detached screen session named "train_<run name>" so it
# survives a dropped ssh connection. Output also goes to a log file.
#   screen -r train_<run name>   # attach (detach again with Ctrl-a d)
#   tail -f <log file>           # follow without attaching

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR=/home/erichabjan/research/galaxy_clusters/sandbox_notebooks/ml_redshift_logs
ENV_NAME=cluster_env

if [[ "${1:-}" != "--in-screen" ]]; then
    RUN_NAME=radii_flow
    args=("$@")
    for ((i = 0; i < ${#args[@]}; i++)); do
        if [[ "${args[$i]}" == "--run-name" ]]; then RUN_NAME="${args[$((i + 1))]}"; fi
    done
    SESSION="train_${RUN_NAME}"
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
echo "=== training started $(date) on $(hostname) ==="
echo "args: $*"

source ~/miniforge3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
PYTHON=("$CONDA_PREFIX/bin/python3" -u)

# jax-cuda13 ships its own CUDA libraries; a system CUDA on LD_LIBRARY_PATH or
# leftover XLA flags make it load mismatched libraries
unset LD_LIBRARY_PATH XLA_FLAGS
# Allocate GPU memory as needed instead of grabbing 75% of the 12 GB up front
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Fail now rather than silently training on the CPU
"${PYTHON[@]}" -c "import jax, sys; d = jax.devices(); print('jax', jax.__version__, d); sys.exit(0 if any(x.platform == 'gpu' for x in d) else 1)"

cd "$SCRIPT_DIR"
status=0
"${PYTHON[@]}" "$SCRIPT_DIR/train_redshift_flow.py" "$@" || status=$?
echo "=== training finished $(date) with exit code $status ==="
exit $status
