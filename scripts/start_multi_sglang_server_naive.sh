#!/usr/bin/env bash
# Start independent SGLang servers. Multiple entries may use the same GPU.
set -euo pipefail

# Use the same validated runtime as the elastic/AME launcher.  The shell's
# `python3` may resolve to the legacy /opt/mosaic-ae/conda environment, whose
# transformers and huggingface-hub versions are incompatible with SGLang.
PYTHON="${PYTHON:-/usr/bin/python3.12}"

# Each entry is: GPU_ID|MODEL_PATH_OR_HF_ID|STATIC_MEMORY_SHARE|PORT
#
# `GPU_ID` is passed to CUDA_VISIBLE_DEVICES for that server. Reuse an ID to
# colocate servers on one GPU. `STATIC_MEMORY_SHARE` is the fraction of the
# total GPU budget for this server's model weights and KV cache; it is not
# passed directly to --mem-fraction-static.
#
# SGLang profiles the currently free memory. For same-GPU processes, it must
# start serially and receive fractions normalized against the unallocated
# budget. For example, shares 0.60 and 0.30 below become
# --mem-fraction-static 0.60 and 0.75, respectively: 0.30 / (1 - 0.60).
# Keep the shares on each GPU below 1.0 for CUDA/runtime headroom.
# This is a static (weights + KV cache) budget, not a strict nvidia-smi
# process-memory cap: CUDA graphs, activations, and CUDA contexts use extra memory.
# SERVER_CONFIGS=(
#     "0|/opt/mosaic-ae/models/Qwen3-4B|0.61|8000"
#     "0|/opt/mosaic-ae/models/Qwen3-1.7B|0.24|8001"
# )
SERVER_CONFIGS=(
    "0|/opt/mosaic-ae/models/Qwen3-8B|0.57|8000"
    "0|/opt/mosaic-ae/models/Qwen3-4B|0.28|8001"
)
# SERVER_CONFIGS=(
#     "0|/opt/mosaic-ae/models/Qwen3-14B|0.62|8000"
#     "0|/opt/mosaic-ae/models/Qwen3-4B|0.23|8001"
# )

TP_SIZE=1
CONTEXT_LENGTH=131072
USE_HICACHE=0
HICACHE_SIZE=80
ENABLE_TOOL_PARSER=1
STARTUP_TIMEOUT_SECONDS=600
STARTUP_POLL_SECONDS=2

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

declare -a SERVER_PIDS=()
declare -A USED_PORTS=()
declare -A GPU_MEMORY_SHARES=()
declare -A GPU_ALLOCATED_SHARES=()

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

is_valid_memory_share() {
    awk -v value="$1" 'BEGIN { exit !(value > 0 && value < 1) }'
}

wait_for_server() {
    local pid="$1"
    local port="$2"
    local elapsed=0

    while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "SGLang server on port $port exited before becoming healthy" >&2
            return 1
        fi
        # SGLang may keep /health at 503 while the model is serving; the
        # model-info endpoint is the same readiness signal used by the AME
        # launcher and is valid for this static baseline as well.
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

for config in "${SERVER_CONFIGS[@]}"; do
    IFS='|' read -r gpu_id model memory_share port extra <<<"$config"

    if [[ -n "${extra:-}" || -z "${gpu_id:-}" || -z "${model:-}" || -z "${memory_share:-}" || -z "${port:-}" ]]; then
        echo "Invalid SERVER_CONFIGS entry: $config" >&2
        echo "Expected: GPU_ID|MODEL_PATH_OR_HF_ID|STATIC_MEMORY_SHARE|PORT" >&2
        exit 1
    fi
    if ! [[ "$gpu_id" =~ ^[0-9]+$ && "$port" =~ ^[1-9][0-9]*$ ]] || ((port > 65535)); then
        echo "Invalid GPU ID or port in: $config" >&2
        exit 1
    fi
    if ! is_valid_memory_share "$memory_share"; then
        echo "STATIC_MEMORY_SHARE must be between 0 and 1 (exclusive): $config" >&2
        exit 1
    fi
    if [[ -v "USED_PORTS[$port]" ]]; then
        echo "Duplicate port $port in SERVER_CONFIGS" >&2
        exit 1
    fi

    USED_PORTS["$port"]=1
    GPU_MEMORY_SHARES["$gpu_id"]+=" $memory_share"
done

for gpu_id in "${!GPU_MEMORY_SHARES[@]}"; do
    shares="${GPU_MEMORY_SHARES[$gpu_id]}"
    if ! awk -v shares="$shares" 'BEGIN {
        split(shares, values, " ")
        for (i in values) sum += values[i]
        exit !(sum < 1)
    }'; then
        echo "STATIC_MEMORY_SHARE values for GPU $gpu_id must sum to less than 1.0:$shares" >&2
        exit 1
    fi
done

# Start serially: a same-GPU server must observe all preceding KV allocations
# before it profiles available memory. /health returns 200 only after SGLang is ready.
for config in "${SERVER_CONFIGS[@]}"; do
    IFS='|' read -r gpu_id model memory_share port <<<"$config"
    allocated_share="${GPU_ALLOCATED_SHARES[$gpu_id]:-0}"
    sglang_mem_fraction="$(awk -v allocated="$allocated_share" -v share="$memory_share" 'BEGIN { printf "%.6f", share / (1 - allocated) }')"
    GPU_ALLOCATED_SHARES["$gpu_id"]="$(awk -v allocated="$allocated_share" -v share="$memory_share" 'BEGIN { printf "%.6f", allocated + share }')"

    command=(
        "${PYTHON}" -m sglang.launch_server
        --model "$model"
        --trust-remote-code
        --port "$port"
        --tp "$TP_SIZE"
        --mem-fraction-static "$sglang_mem_fraction"
        --enable-cache-report
        --context-length "$CONTEXT_LENGTH"
        --enable-metrics
        # These are prestarted external engines.  Vanilla SGLang otherwise
        # launches a delayed self-warmup after workload traffic has begun and
        # can abort on its own transient /health=503 response.
        --skip-server-warmup
    )
    if [[ "$USE_HICACHE" == "1" ]]; then
        command+=(--enable-hierarchical-cache --hicache-size "$HICACHE_SIZE")
    fi
    if [[ "$ENABLE_TOOL_PARSER" == "1" ]]; then
        command+=(--tool-call-parser qwen)
    fi

    printf 'Starting server: GPU=%s, model=%s, static_share=%s, sglang_mem_fraction=%s, port=%s\n' \
        "$gpu_id" "$model" "$memory_share" "$sglang_mem_fraction" "$port"
    CUDA_VISIBLE_DEVICES="$gpu_id" "${command[@]}" &
    pid="$!"
    SERVER_PIDS+=("$pid")

    if ! wait_for_server "$pid" "$port"; then
        exit 1
    fi
done

status=0
for pid in "${SERVER_PIDS[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done
# Every child has been reaped; do not try to signal stale PIDs from the EXIT trap.
SERVER_PIDS=()
exit "$status"
