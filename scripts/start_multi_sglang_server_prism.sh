#!/usr/bin/env bash
# Start the Qwen3-8B/Qwen3-4B KVCached pair on one GPU.
#
# Prism uses KVCached's shared virtual KV memory.  Ours/AME pool control and
# its policy features are deliberately not enabled here; Prism scheduling is
# provided separately by the external kvarbiter launcher.
set -euo pipefail

# Each entry is: GPU_ID|MODEL_PATH_OR_HF_ID|PORT|COMPONENT_INSTANCE_ID
#
# `GPU_ID` is passed to CUDA_VISIBLE_DEVICES for that server. Reuse an ID to
# colocate servers on one GPU. KVCached supplies the shared virtual KV pool;
# do not add --mem-fraction-static here.
SERVER_CONFIGS=(
    "0|/opt/mosaic-ae/models/Qwen3-8B|8000|opencode-parent-qwen3-8b"
    "0|/opt/mosaic-ae/models/Qwen3-4B|8001|opencode-child-qwen3-4b"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PRISM_KVCACHED_DIR="${PRISM_KVCACHED_DIR:-${REPO_DIR}/../kvcached}"
PYTHON="${PYTHON:-python3}"
TP_SIZE=1
CONTEXT_LENGTH=131072
USE_HICACHE="${USE_HICACHE:-0}"
HICACHE_SIZE="${HICACHE_SIZE:-80}"
ENABLE_TOOL_PARSER="${ENABLE_TOOL_PARSER:-1}"
ENABLE_RADIX_CACHE="${ENABLE_RADIX_CACHE:-1}"
STARTUP_TIMEOUT_SECONDS=600
STARTUP_POLL_SECONDS=2

# --- Prism's external KVCached shared virtual memory; no static fraction ---
export ENABLE_KVCACHED=true
export KVCACHED_AUTOPATCH=1
export PYTHONPATH="${PRISM_KVCACHED_DIR}:${SCRIPT_DIR}/sglang_sitecustomize:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
# Allow context lengths beyond the model's native maximum.
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
# SGLang polls localhost at startup; keep localhost off any HTTP proxy.
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

declare -a SERVER_PIDS=()
declare -A USED_PORTS=()
declare -A IPC_BY_COMPONENT=()

cleanup() {
    local exit_code="$1"
    trap - EXIT INT TERM

    if ((${#SERVER_PIDS[@]})); then
        echo "Stopping SGLang servers: ${SERVER_PIDS[*]}" >&2
        kill "${SERVER_PIDS[@]}" 2>/dev/null || true
        wait "${SERVER_PIDS[@]}" 2>/dev/null || true
    fi
    exit "$exit_code"
}

trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

wait_for_server() {
    local pid="$1"
    local port="$2"
    local elapsed=0

    # Ready when /health OR /get_model_info returns 200. Some "thinking" models
    # (e.g. Qwen3) keep /health at 503 until a generation probe passes, while
    # /get_model_info flips to 200 as soon as weights are loaded and the server
    # can serve requests -- so we accept either.
    while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "SGLang server on port $port exited before becoming healthy" >&2
            return 1
        fi
        if curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
            || curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:${port}/get_model_info" >/dev/null 2>&1; then
            return 0
        fi
        sleep "$STARTUP_POLL_SECONDS"
        elapsed=$((elapsed + STARTUP_POLL_SECONDS))
    done

    echo "Timed out waiting ${STARTUP_TIMEOUT_SECONDS}s for SGLang server on port $port" >&2
    return 1
}

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to wait for each SGLang server to become healthy" >&2
    exit 1
fi
if ! [[ "$STARTUP_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ && "$STARTUP_POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "STARTUP_TIMEOUT_SECONDS and STARTUP_POLL_SECONDS must be positive integers" >&2
    exit 1
fi

# Validate the config entries up front.
for config in "${SERVER_CONFIGS[@]}"; do
    IFS='|' read -r gpu_id model port component_id extra <<<"$config"

    if [[ -n "${extra:-}" || -z "${gpu_id:-}" || -z "${model:-}" || -z "${port:-}" || -z "${component_id:-}" ]]; then
        echo "Invalid SERVER_CONFIGS entry: $config" >&2
        echo "Expected: GPU_ID|MODEL_PATH_OR_HF_ID|PORT|COMPONENT_INSTANCE_ID" >&2
        exit 1
    fi
    if ! [[ "$gpu_id" =~ ^[0-9]+$ && "$port" =~ ^[1-9][0-9]*$ ]] || ((port > 65535)); then
        echo "Invalid GPU ID or port in: $config" >&2
        exit 1
    fi
    if [[ -v "USED_PORTS[$port]" ]]; then
        echo "Duplicate port $port in SERVER_CONFIGS" >&2
        exit 1
    fi
    USED_PORTS["$port"]=1
done

# Start serially: a same-GPU server should initialize its own KVCached IPC
# segment and be reachable before the next one starts. /health or
# /get_model_info returns 200 only after SGLang is ready to serve.
for config in "${SERVER_CONFIGS[@]}"; do
    IFS='|' read -r gpu_id model port component_id <<<"$config"

    ipc_name="kvcached_${component_id}_${port}"
    IPC_BY_COMPONENT["$component_id"]="$ipc_name"

    PYTHONPATH="${PRISM_KVCACHED_DIR}:${SCRIPT_DIR}/sglang_sitecustomize:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "$PYTHON" - "$ipc_name" <<'PY'
import sys
from kvcached.cli.utils import delete_kv_cache_segment

delete_kv_cache_segment(sys.argv[1])
PY

    command=(
        "$PYTHON" -m sglang.launch_server
        --model "$model"
        --trust-remote-code
        --port "$port"
        --tp "$TP_SIZE"
        --context-length "$CONTEXT_LENGTH"
        --enable-cache-report
        --enable-metrics
    )
    if [[ "$ENABLE_RADIX_CACHE" != "1" ]]; then
        command+=(--disable-radix-cache)
    fi
    if [[ "$USE_HICACHE" == "1" ]]; then
        command+=(--enable-hierarchical-cache --hicache-size "$HICACHE_SIZE")
    fi
    if [[ "$ENABLE_TOOL_PARSER" == "1" ]]; then
        command+=(--tool-call-parser qwen)
    fi

    printf 'Starting KVCached SGLang: GPU=%s, model=%s, port=%s, ipc=%s\n' \
        "$gpu_id" "$model" "$port" "$ipc_name"
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    KVCACHED_IPC_NAME="$ipc_name" \
    "${command[@]}" &
    pid="$!"
    SERVER_PIDS+=("$pid")

    if ! wait_for_server "$pid" "$port"; then
        exit 1
    fi
done

echo "All KVCached SGLang servers are ready: ports ${!USED_PORTS[*]}"

status=0
for pid in "${SERVER_PIDS[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done
# Every child has been reaped; do not try to signal stale PIDs from the EXIT trap.
SERVER_PIDS=()
exit "$status"
