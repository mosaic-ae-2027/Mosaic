#!/bin/bash
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
KVCACHED_DIR=$(cd "$REPO_DIR/kvcached" && pwd)

# ──────────────────────────────────────────────────────────────────────────────
# Default values — edit here instead of passing CLI args every time
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL="meta-llama/Llama-3.2-1B"
DEFAULT_PORT=30000
DEFAULT_TP_SIZE=1
USE_HICACHE=${USE_HICACHE:-1}
HICACHE_SIZE=${HICACHE_SIZE:-80}
CONTEXT_LENGTH=131072

export KVCACHED_PATCH_FEATURES=${KVCACHED_PATCH_FEATURES:-elastic_memory,shrink,session,observability}
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export KVCACHED_SGLANG_KV_HOTNESS=0
export KVCACHED_SGLANG_KV_HOTNESS_OUTPUT_DIR=./hotness
mkdir -p ./hotness
rm -rf kvcached_debug.log
export KVCACHED_LOG_LEVEL=DEBUG
export KVCACHED_TP_COORDINATOR=0
export KVCACHED_TP_IPC_TIMEOUT_SEC=2
export KVCACHED_TRACE_ALLOC=0

# Paper CMM baseline: session-aware reservation, aging, and continuation
# admission share one configuration with the AME/GMM launch path.
source "$SCRIPT_DIR/kvcached_session_cmm_env.sh"

# CLI overrides (all optional — defaults above apply when omitted)
port=""
model=""
venv_path=""
tp_size=""

usage() {
    cat <<EOF
Usage: $0 [--venv-path PATH] [--port PORT] [--model MODEL_ID] [--tp TP_SIZE]

Options:
  --venv-path    Path to an existing virtual environment to activate (optional)
  --port         Port to run the server on (default: $DEFAULT_PORT)
  --model        Model identifier (default: $DEFAULT_MODEL)
  --tp           Tensor parallel size (default: $DEFAULT_TP_SIZE)
  -h, --help     Show this help and exit

Example:
  $0 --model meta-llama/Llama-3.2-1B --port 30000
EOF
}

# ──────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────────
TEMP=$(getopt \
    --options h \
    --longoptions port:,model:,venv-path:,tp:,help \
    --name "$0" -- "$@")

if [[ $? -ne 0 ]]; then
    exit 1
fi

eval set -- "$TEMP"

while true; do
    case "$1" in
        --port)      port="$2";      shift 2 ;;
        --model)     model="$2";     shift 2 ;;
        --venv-path) venv_path="$2"; shift 2 ;;
        --tp)        tp_size="$2";   shift 2 ;;
        --help|-h)   usage; exit 0 ;;
        --)          shift; break ;;
        *)           echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Apply defaults
MODEL=${model:-$DEFAULT_MODEL}
SGL_PORT=${port:-$DEFAULT_PORT}
TP_SIZE=${tp_size:-$DEFAULT_TP_SIZE}
VENV_PATH="$venv_path"

if [[ -n "$VENV_PATH" ]]; then
    if [[ ! -f "$VENV_PATH/bin/activate" ]]; then
        echo "Error: --venv-path '$VENV_PATH' is invalid (expected '$VENV_PATH/bin/activate' to exist)" >&2
        exit 1
    fi
    source "$VENV_PATH/bin/activate"
fi

PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SCRIPT_DIR/sglang_sitecustomize:$KVCACHED_DIR:$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

source "$SCRIPT_DIR/env_detect.sh"

GPU_NAME=$(command -v nvidia-smi >/dev/null 2>&1 && \
           nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || echo "")
if [[ "$GPU_NAME" == *"L4"* ]]; then
    IS_L4=true
else
    IS_L4=false
fi

HICACHE_ARGS=""
if [ "$USE_HICACHE" == "1" ]; then
    HICACHE_ARGS="--enable-hierarchical-cache --hicache-size $HICACHE_SIZE"
fi

SCHEDULER_ARGS=""
if [[ "$KVCACHED_PATCH_FEATURES" =~ (^|[[:space:],])session($|[[:space:],]) ]] ||
   [[ "$KVCACHED_PATCH_FEATURES" =~ (^|[[:space:],])session_scheduling($|[[:space:],]) ]]; then
    SCHEDULER_ARGS="--schedule-policy session"
fi

export ENABLE_KVCACHED=true
export KVCACHED_AUTOPATCH=1

SGL_L4_ARGS=""
if [ "$IS_L4" = true ]; then
    export TORCHINDUCTOR_DISABLE=1
    export TORCHDYNAMO_DISABLE=1
    SGL_L4_ARGS="--attention-backend torch_native"
fi

$PYTHON "$SCRIPT_DIR/launch_sglang_with_kvcached.py" --model "$MODEL" \
    --trust-remote-code \
    --port "$SGL_PORT" \
    --tp "$TP_SIZE" \
    --enable-cache-report \
    --context-length $CONTEXT_LENGTH \
    $SGL_L4_ARGS \
    $HICACHE_ARGS \
    $SCHEDULER_ARGS

if [[ -n "$VENV_PATH" ]]; then deactivate; fi
