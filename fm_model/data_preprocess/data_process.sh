#!/bin/bash
# Build the train/validation/test HDF5 datasets on this machine (the local
# counterpart of data_process.slurm, which is for Explorer).
#
# Usage:
#   ./data_process.sh [--script NAME.py] [args for the script]
#   ./data_process.sh                                 # data_process.py -> model_datasets/
#   ./data_process.sh --script data_process_radii.py   # spec-z train, photo-z test -> radii_model/
#   ./data_process.sh --save-dir /some/other/folder
#
# Launches itself in a detached screen session named after the script
# (e.g. "data_process", "data_process_radii") so it survives a dropped ssh
# connection. Output also goes to a log file.
#   screen -r <session>        # attach (detach again with Ctrl-a d)
#   screen -ls                 # list sessions
#   tail -f <log file>         # follow the log without attaching

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR=/home/erichabjan/research/galaxy_clusters/sandbox_notebooks/ml_redshift_logs
ENV_NAME=cluster_env

# Outer call: start the screen session and return
if [[ "${1:-}" != "--in-screen" ]]; then
    PY_SCRIPT=data_process.py
    if [[ "${1:-}" == "--script" ]]; then
        PY_SCRIPT="$2"; shift 2
    fi
    if [[ ! -f "$SCRIPT_DIR/$PY_SCRIPT" ]]; then
        echo "No such script: $SCRIPT_DIR/$PY_SCRIPT"
        exit 1
    fi
    SESSION="${PY_SCRIPT%.py}"

    if screen -ls | grep -q "[0-9]\.${SESSION}[[:space:]]"; then
        echo "A screen session named '$SESSION' is already running:"
        screen -ls | grep "\.${SESSION}[[:space:]]"
        echo "Attach with: screen -r $SESSION"
        exit 1
    fi
    mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SESSION}_$(date +%Y%m%d_%H%M%S).log"
    screen -dmS "$SESSION" bash "$SCRIPT_DIR/$(basename "$0")" --in-screen "$LOG" "$PY_SCRIPT" "$@"
    echo "Started screen session '$SESSION'"
    echo "  attach: screen -r $SESSION"
    echo "  log:    $LOG"
    exit 0
fi

# Inner call: runs inside screen
shift                      # drop --in-screen
LOG="$1"; PY_SCRIPT="$2"; shift 2
SESSION="${PY_SCRIPT%.py}"
exec > >(tee -a "$LOG") 2>&1

echo "=== $SESSION started $(date) on $(hostname) ==="

source ~/miniforge3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
PYTHON=("$CONDA_PREFIX/bin/python3" -u)    # -u: unbuffered, so the log is live

echo "python: ${PYTHON[0]}"
"${PYTHON[@]}" -c "import h5py, astropy, numpy; print('h5py', h5py.__version__, '| astropy', astropy.__version__, '| numpy', numpy.__version__)"

# Run from the script folder so data_process_radii.py can import data_process
cd "$SCRIPT_DIR"
status=0
"${PYTHON[@]}" "$SCRIPT_DIR/$PY_SCRIPT" "$@" || status=$?

echo "=== $SESSION finished $(date) with exit code $status ==="
exit $status
