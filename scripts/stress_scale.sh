#!/bin/bash
# stress_scale.sh — Orchestrator for InfUMA expand/shrink stress test.
#
# Preconditions (the user is expected to start these BEFORE running this script):
#   1. Faiss server with --strategy ours on GPU 2,3, FAISS_GPU_POOL_SIZE set to
#      an explicit byte count large enough to shrink below freely
#      (e.g. `FAISS_GPU_DEVICES=2,3 FAISS_STRATEGY=ours FAISS_GPU_POOL_SIZE=30GB
#             bash scripts/launch_faiss.sh`).
#   2. SGLang + kvcached on GPU 0,1 with multi-agent scheduling
#      (`CUDA_VISIBLE_DEVICES=0,1 bash scripts/start_sglang_server_agent_multi.sh --tp 2`).
#
# This script (in order):
#   - Verifies both services' SHM segments are present.
#   - Registers the two components with InfUMA via `infuma_connect.sh quickstart`.
#   - Invokes `stress_scale.py` with the chosen intervals / duration.
#   - Does *not* stop the services — the user is expected to shut them down.
#
# Outputs:
#   $OUT_DIR/
#     config.json
#     report.md, report.json
#     interval_{10,8,6,4,2}s/
#       plan.jsonl, trace_faiss.jsonl, trace_kvcached.jsonl,
#       mem_timeseries.jsonl, scaling_log.json, summary.md
#
# Environment overrides:
#   INFUMA_SOCKET              default /tmp/infuma/infuma.sock
#   FAISS_NAME                 default faiss-index-0
#   FAISS_DEVICE_IDS           default 2,3  (matches scripts/launch_faiss.sh)
#   FAISS_MIN_MEM / FAISS_MAX_MEM  default 2GB / 40GB
#   KVCACHED_NAME_PREFIX       default kvcached-0
#   KVCACHED_IPC_NAME          (required — no safe default; e.g. kvcached_SGLang_12345)
#   KV_DEVICE_IDS              default 0,1
#   KV_MIN_MEM / KV_MAX_MEM    default 2GB / 40GB
#   STRESS_INTERVALS           default 10,8,6,4,2
#   STRESS_DURATION_S          default 300
#   STRESS_COOLDOWN_S          default 30
#   STRESS_SEED                default 42
#   OUT_DIR                    default ./results/scale_stress_$(date)
#
# Usage:
#   bash scripts/stress_scale.sh

set -euo pipefail

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

SOCKET_PATH="${INFUMA_SOCKET:-/tmp/infuma/infuma.sock}"
FAISS_NAME="${FAISS_NAME:-faiss-index-0}"
FAISS_DEVICE_IDS="${FAISS_DEVICE_IDS:-0,1}"
FAISS_MIN_MEM="${FAISS_MIN_MEM:-2GB}"
FAISS_MAX_MEM="${FAISS_MAX_MEM:-40GB}"

KVCACHED_NAME_PREFIX="${KVCACHED_NAME_PREFIX:-kvcached-0}"
KVCACHED_IPC_NAME="${KVCACHED_IPC_NAME:-}"
KV_DEVICE_IDS="${KV_DEVICE_IDS:-0,1}"
KV_MIN_MEM="${KV_MIN_MEM:-2GB}"
KV_MAX_MEM="${KV_MAX_MEM:-40GB}"

STRESS_INTERVALS="${STRESS_INTERVALS:-10,8,6,4,2}"
STRESS_DURATION_S="${STRESS_DURATION_S:-150}"
STRESS_COOLDOWN_S="${STRESS_COOLDOWN_S:-30}"
STRESS_SEED="${STRESS_SEED:-42}"
# Bounds anchored on launch-time SHM total_size:
#   lower = max(min_guarantee, initial_budget * floor_factor)
#   upper = initial_budget * headroom_factor   (Faiss further capped by MUB)
# Default: shrink down to 30%, expand up to 150% of launch budget.
STRESS_FLOOR_FACTOR="${STRESS_FLOOR_FACTOR:-0.3}"
STRESS_HEADROOM_FACTOR="${STRESS_HEADROOM_FACTOR:-1.5}"
# Optional: pin each component to a fixed budget before the run starts and
# at every cooldown. Empty = leave at whatever SHM currently reports.
# Examples: STRESS_FAISS_INIT_BUDGET=20GB STRESS_KV_INIT_BUDGET=20GB
STRESS_FAISS_INIT_BUDGET="${STRESS_FAISS_INIT_BUDGET:-}"
STRESS_KV_INIT_BUDGET="${STRESS_KV_INIT_BUDGET:-}"
STRESS_RESET_TIMEOUT_S="${STRESS_RESET_TIMEOUT_S:-15}"

TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${OUT_DIR:-${PROJ}/results/scale_stress_${TS}}"

_info()  { echo -e "\033[32m[stress]\033[0m $*"; }
_warn()  { echo -e "\033[33m[stress]\033[0m $*"; }
_error() { echo -e "\033[31m[stress]\033[0m $*" >&2; }

# ─── Precheck: SHM presence ──────────────────────────────────────────────────
_info "Checking Faiss MemInfo SHM..."
IFS=',' read -ra FAISS_DEV_ARR <<< "$FAISS_DEVICE_IDS"
for dev in "${FAISS_DEV_ARR[@]}"; do
    path="/dev/shm/faiss_gpu_pool_meminfo_${dev}"
    if [ ! -f "$path" ]; then
        _error "Faiss SHM missing: $path. Launch Faiss with FAISS_GPU_DEVICES=$FAISS_DEVICE_IDS first."
        exit 1
    fi
    _info "  $path ($(stat -c%s "$path") bytes)"
done

_info "Checking KVCached SHM..."
if [ -z "$KVCACHED_IPC_NAME" ]; then
    # Auto-detect a single kvcached_* meminfo segment.
    candidates=$(ls /dev/shm/ 2>/dev/null | grep '^kvcached_' | grep -v 'hotness_ctrl' | grep -v 'serving_info' || true)
    # Keep only 24-byte entries (MemInfoStruct).
    chosen=""
    while IFS= read -r seg; do
        [ -z "$seg" ] && continue
        sz=$(stat -c%s "/dev/shm/$seg" 2>/dev/null || echo 0)
        if [ "$sz" -eq 24 ]; then
            chosen="$seg"
            break
        fi
    done <<< "$candidates"
    if [ -z "$chosen" ]; then
        _error "KVCACHED_IPC_NAME not set and no kvcached_* SHM found in /dev/shm/. Start SGLang+kvcached first."
        exit 1
    fi
    KVCACHED_IPC_NAME="$chosen"
    _info "  Auto-detected KVCACHED_IPC_NAME=$KVCACHED_IPC_NAME"
fi

KV_SHM_PATH="/dev/shm/${KVCACHED_IPC_NAME}"
if [ ! -f "$KV_SHM_PATH" ]; then
    _error "KVCached SHM missing: $KV_SHM_PATH"
    exit 1
fi
_info "  $KV_SHM_PATH ($(stat -c%s "$KV_SHM_PATH") bytes)"

# ─── Prepare output dir ──────────────────────────────────────────────────────
mkdir -p "$OUT_DIR"
_info "Output dir: $OUT_DIR"

# ─── Route InfUMA daemon's memory/serving JSONL into OUT_DIR ─────────────────
# `infuma daemon start --memory-log/--serving-log` resolves the log path via:
#   1. --memory-log-path / --serving-log-path CLI flag
#   2. INFUMA_MEMORY_LOG_PATH / INFUMA_SERVING_LOG_PATH env var
#   3. /tmp/infuma/{memory,serving}_stats.jsonl
# infuma_connect.sh doesn't forward the CLI flag, so we set the env var
# BEFORE invoking quickstart so the daemon process inherits it. This lands
# the daemon's MemorySnapshot + ScalingEvent + ServingSnapshot streams next
# to the driver's own trace files (per-run, not globally shared).
export INFUMA_MEMORY_LOG_PATH="${OUT_DIR}/infuma_memory_stats.jsonl"
export INFUMA_SERVING_LOG_PATH="${OUT_DIR}/infuma_serving_stats.jsonl"
# Disable the idle-pause gate so memory/serving JSONL keeps writing even when
# there is no serving traffic (the stress test only issues set_memory_budget).
export INFUMA_OBS_IDLE_PAUSE=0
_info "Daemon memory log : $INFUMA_MEMORY_LOG_PATH"
_info "Daemon serving log: $INFUMA_SERVING_LOG_PATH"
_info "Observability idle-pause disabled (INFUMA_OBS_IDLE_PAUSE=0)"

# ─── Register components via quickstart ──────────────────────────────────────
# quickstart auto-starts the daemon if not running. We register with --no-
# rebalance style (dry-run default) — we don't want quickstart to touch budgets,
# just build the registry. stress_scale.py is the one that moves budgets.
#
# IMPORTANT: do NOT pipe quickstart's output through `tee`. infuma_connect.sh
# starts the daemon as a background job (`infuma daemon start ... &`) without
# redirecting its stdout/stderr, so the daemon inherits our pipe write-end.
# When the quickstart subshell exits, the daemon is still alive and keeps the
# pipe open — `tee` never sees EOF and this script hangs forever. Redirecting
# to a file (and disowning our hold on it) sidesteps the inheritance issue.
_info "Registering components (quickstart, dry-run rebalance)..."
QUICKSTART_LOG="${OUT_DIR}/quickstart.log"
: > "$QUICKSTART_LOG"
set +e
bash "${PROJ}/scripts/infuma_connect.sh" quickstart \
    --socket "$SOCKET_PATH" \
    --name "$FAISS_NAME" \
    --device-ids "$FAISS_DEVICE_IDS" \
    --priority high \
    --min-mem "$FAISS_MIN_MEM" \
    --max-mem "$FAISS_MAX_MEM" \
    --kv-name "$KVCACHED_NAME_PREFIX" \
    --kv-backend SGLang \
    --kv-ipc-name "$KVCACHED_IPC_NAME" \
    --kv-device-ids "$KV_DEVICE_IDS" \
    --kv-priority normal \
    --kv-min-mem "$KV_MIN_MEM" \
    --kv-max-mem "$KV_MAX_MEM" \
    --memory-log \
    --memory-log-interval 1.0 \
    --serving-log \
    --serving-sample-interval 1.0 \
    </dev/null >"$QUICKSTART_LOG" 2>&1
QUICKSTART_RC=$?
set -e
_info "quickstart rc=$QUICKSTART_RC; log → $QUICKSTART_LOG"
# Show the log so the user still sees registration output interactively.
sed -e 's/^/  | /' "$QUICKSTART_LOG"
if [ "$QUICKSTART_RC" -ne 0 ]; then
    _error "quickstart failed with rc=$QUICKSTART_RC. Aborting."
    exit "$QUICKSTART_RC"
fi

# The kvcached component is registered as "${KVCACHED_NAME_PREFIX}-${IPC_NAME}"
# inside _register_kvcached. Reconstruct the full name for the driver.
KV_FULL_NAME="${KVCACHED_NAME_PREFIX}-${KVCACHED_IPC_NAME}"
_info "Expected KV component name: $KV_FULL_NAME"

# ─── Sanity-check registry ───────────────────────────────────────────────────
_info "Verifying components are registered..."
if ! infuma component list --socket "$SOCKET_PATH" 2>&1 | grep -q "$FAISS_NAME"; then
    _error "Faiss component '$FAISS_NAME' not in registry. Aborting."
    infuma component list --socket "$SOCKET_PATH" || true
    exit 1
fi
if ! infuma component list --socket "$SOCKET_PATH" 2>&1 | grep -q "$KV_FULL_NAME"; then
    _error "KV component '$KV_FULL_NAME' not in registry. Aborting."
    infuma component list --socket "$SOCKET_PATH" || true
    exit 1
fi
_info "Components OK."

# ─── Invoke the driver ───────────────────────────────────────────────────────
_info "Running stress driver..."
_info "  intervals=$STRESS_INTERVALS  duration=${STRESS_DURATION_S}s  seed=$STRESS_SEED"

set +e
python3 -u "${PROJ}/scripts/stress_scale.py" \
    --socket "$SOCKET_PATH" \
    --faiss-name "$FAISS_NAME" \
    --kv-name "$KV_FULL_NAME" \
    --faiss-devices "$FAISS_DEVICE_IDS" \
    --kv-ipc "$KVCACHED_IPC_NAME" \
    --out-dir "$OUT_DIR" \
    --intervals "$STRESS_INTERVALS" \
    --duration "$STRESS_DURATION_S" \
    --cooldown "$STRESS_COOLDOWN_S" \
    --seed "$STRESS_SEED" \
    --floor-factor "$STRESS_FLOOR_FACTOR" \
    --headroom-factor "$STRESS_HEADROOM_FACTOR" \
    --faiss-init-budget "$STRESS_FAISS_INIT_BUDGET" \
    --kv-init-budget "$STRESS_KV_INIT_BUDGET" \
    --reset-timeout-s "$STRESS_RESET_TIMEOUT_S" \
    --log-level INFO \
    2>&1 | tee "${OUT_DIR}/driver.log"
DRIVER_RC=${PIPESTATUS[0]}
set -e

_info "Driver exited with rc=$DRIVER_RC"
_info "Artifacts in $OUT_DIR/"
_info "  - config.json, report.md, report.json"
for iv in ${STRESS_INTERVALS//,/ }; do
    _info "  - interval_${iv}s/{plan,trace_faiss,trace_kvcached,mem_timeseries}.jsonl"
done

exit "$DRIVER_RC"
