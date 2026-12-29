#!/usr/bin/env bash
# Start the two co-resident SGLang engines used by the Ours GMM experiments.
#
# This script is deliberately limited to component startup.  It does not start
# an agent workload, a controller, or a competing allocator policy.  The
# controller can attach later through the printed KVCached IPC names and the
# AME budget/state-stamp interfaces exposed by both engines.
set -euo pipefail

SCRIPT_DIR="${OURS_SCRIPT_DIR_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="${OURS_REPO_DIR_OVERRIDE:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
KVCACHED_DIR="${REPO_DIR}/kvcached"
# The system interpreter contains the posix_ipc dependency used by the
# KVCached control plane in this experiment environment.  Override with
# PYTHON=/path/to/python when reproducing elsewhere.
PYTHON="${PYTHON:-/usr/bin/python3.12}"

# One GPU is intentional: this is the multi-LLM workload, not a multi-GPU
# placement experiment.  The model paths, component identities, and IPC names
# are deployment parameters, not GMM policy constants.  Override them for a
# different pair.
GPU_ID="${GPU_ID:-0}"
PARENT_MODEL="${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
CHILD_MODEL="${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
source "${REPO_DIR}/scripts/ours_deployment.sh"
resolve_ours_deployment "${REPO_DIR}" "${PYTHON}" "${PARENT_MODEL}" "${CHILD_MODEL}"
PARENT_PORT="${PARENT_PORT:-8000}"
CHILD_PORT="${CHILD_PORT:-8001}"
model_tag() {
    basename "$1" | tr '[:upper:]' '[:lower:]' | sed 's/\./p/g; s/[^a-z0-9-]/-/g; s/--*/-/g'
}
PARENT_MODEL_TAG="$(model_tag "${PARENT_MODEL}")"
CHILD_MODEL_TAG="$(model_tag "${CHILD_MODEL}")"
PARENT_COMPONENT_ID="${PARENT_COMPONENT_ID:-opencode-parent-${PARENT_MODEL_TAG}}"
CHILD_COMPONENT_ID="${CHILD_COMPONENT_ID:-opencode-child-${CHILD_MODEL_TAG}}"
PARENT_IPC="${PARENT_IPC:-ours_opencode_parent_${PARENT_MODEL_TAG//-/_}_${PARENT_PORT}}"
CHILD_IPC="${CHILD_IPC:-ours_opencode_child_${CHILD_MODEL_TAG//-/_}_${CHILD_PORT}}"

TP_SIZE="${TP_SIZE:-1}"
PARENT_TP="${PARENT_TP:-${TP_SIZE}}"
CHILD_TP="${CHILD_TP:-${TP_SIZE}}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
USE_HICACHE="${USE_HICACHE:-0}"
HICACHE_SIZE="${HICACHE_SIZE:-80}"
ENABLE_TOOL_PARSER="${ENABLE_TOOL_PARSER:-1}"
ENABLE_RADIX_CACHE="${ENABLE_RADIX_CACHE:-1}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-600}"
STARTUP_POLL_SECONDS="${STARTUP_POLL_SECONDS:-2}"
# FULL is the default paper CMM. NATIVE is the w/o-CMM-policy ablation: it
# retains the component provider and budget actuator used by AMS/GMM while
# removing component-local semantic scheduling, eviction, and retention.
CMM_POLICY="${CMM_POLICY:-FULL}"

# Keep the inference schedulers away from the online control plane and the
# 100-worker Docker workload.  On the current 28-vCPU host this gives each
# scheduler eight cores, with four cores for the controller/sidecar and eight
# for agent containers.  Set CPU_AFFINITY=0 to preserve unrestricted process
# placement, or override every *_CPUSET variable for another machine.
# Do not restrict inference schedulers by default.  The online controller and
# 100-worker workload can be isolated experimentally, but pinning each
# scheduler to eight CPUs changes the engine's scheduling capacity and is not
# part of the Ours method.
CPU_AFFINITY="${CPU_AFFINITY:-0}"
CPU_COUNT="$("${PYTHON}" -c 'import os; print(len(os.sched_getaffinity(0)))' 2>/dev/null || echo 0)"
if [[ "${CPU_AFFINITY}" == "auto" ]]; then
    if command -v taskset >/dev/null 2>&1 && ((CPU_COUNT >= 24)); then
        CPU_AFFINITY=1
    else
        CPU_AFFINITY=0
    fi
fi

cpu_slice() {
    "${PYTHON}" - "$1" "$2" <<'PY'
import os, sys

cpus = sorted(os.sched_getaffinity(0))[int(sys.argv[1]):int(sys.argv[2])]
if not cpus:
    raise SystemExit("empty CPU-affinity slice")
ranges = []
start = previous = cpus[0]
for cpu in cpus[1:]:
    if cpu == previous + 1:
        previous = cpu
        continue
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    start = previous = cpu
ranges.append(str(start) if start == previous else f"{start}-{previous}")
print(",".join(ranges))
PY
}

SGLANG_PARENT_CPUSET="${SGLANG_PARENT_CPUSET:-}"
SGLANG_CHILD_CPUSET="${SGLANG_CHILD_CPUSET:-}"
if [[ "${CPU_AFFINITY}" == "1" ]] && ! command -v taskset >/dev/null 2>&1; then
    echo "[ours] taskset is unavailable; disabling CPU affinity" >&2
    CPU_AFFINITY=0
fi
if [[ "${CPU_AFFINITY}" == "1" ]]; then
    SGLANG_PARENT_CPUSET="${SGLANG_PARENT_CPUSET:-$(cpu_slice 0 8)}"
    SGLANG_CHILD_CPUSET="${SGLANG_CHILD_CPUSET:-$(cpu_slice 8 16)}"
    taskset -c "${SGLANG_PARENT_CPUSET}" true >/dev/null
    taskset -c "${SGLANG_CHILD_CPUSET}" true >/dev/null
fi

# Initialize the shared runtime pool after both engines are healthy. The
# default operating point comes from the deployment registry; it is not a
# method-level policy constant. Set OURS_POOL_GIB explicitly for a measured
# operating point. Set both OURS_PARENT_INITIAL_GIB and
# OURS_CHILD_INITIAL_GIB to use arbitrary per-component byte ceilings; when
# OURS_POOL_GIB is unset, their sum (plus reserve) becomes the pool ceiling.
# Set AUTO_INITIALIZE_GLOBAL_POOL=0 only when an external controller is
# explicitly responsible for pool setup.
AUTO_INITIALIZE_GLOBAL_POOL="${AUTO_INITIALIZE_GLOBAL_POOL:-1}"
OURS_PARENT_INITIAL_GIB="${OURS_PARENT_INITIAL_GIB-}"
OURS_CHILD_INITIAL_GIB="${OURS_CHILD_INITIAL_GIB-}"
if { [[ -n "${OURS_PARENT_INITIAL_GIB}" ]] && [[ -z "${OURS_CHILD_INITIAL_GIB}" ]]; } \
    || { [[ -z "${OURS_PARENT_INITIAL_GIB}" ]] && [[ -n "${OURS_CHILD_INITIAL_GIB}" ]]; }; then
    echo "Set OURS_PARENT_INITIAL_GIB and OURS_CHILD_INITIAL_GIB together." >&2
    exit 2
fi
if [[ -z "${OURS_POOL_GIB+x}" ]]; then
    if [[ -n "${OURS_PARENT_INITIAL_GIB}" ]]; then
        # The initializer derives the pool ceiling from the two component
        # budget caps (and any explicit reserve) when no total is supplied.
        OURS_POOL_GIB=""
    else
        if [[ -z "${OURS_DEPLOYMENT_POOL_GIB}" ]]; then
            echo "Set OURS_POOL_GIB for an unregistered model pair." >&2
            exit 2
        fi
        OURS_POOL_GIB="${OURS_DEPLOYMENT_POOL_GIB}"
    fi
fi
OURS_POOL_RESERVE_GIB="${OURS_POOL_RESERVE_GIB:-0}"
MODEL_PAIR_TAG="${MODEL_PAIR_TAG:-$(basename "${PARENT_MODEL}" | tr '[:upper:]' '[:lower:]')-$(basename "${CHILD_MODEL}" | tr '[:upper:]' '[:lower:]')}"
OURS_RUNTIME_DIR="${OURS_RUNTIME_DIR:-${REPO_DIR}/results/ours_runtime/${MODEL_PAIR_TAG}-$(date -u +%Y%m%d-%H%M%S)-$$}"
OURS_POOL_JOURNAL="${OURS_POOL_JOURNAL:-${OURS_RUNTIME_DIR}/runtime-pool-journal.json}"
OURS_ADMISSION_REPORT="${OURS_ADMISSION_REPORT:-${OURS_RUNTIME_DIR}/admission.json}"
# The sidecar publishes a component-private PL retention plan into this
# directory.  SGLang joins the opaque scope digests to its local session
# registry; the GMM never consumes LLM-native KV details.
SEMANTIC_RETENTION_PLAN_DIR="${SEMANTIC_RETENTION_PLAN_DIR:-${OURS_RUNTIME_DIR}/semantic-retention-plans}"
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER:-${REPO_DIR}/orchestration/initialize_pool.py}"
if [[ ! -f "${AME_POOL_INITIALIZER}" ]]; then
    echo "[ours] model-pair pool initializer does not exist: ${AME_POOL_INITIALIZER}" >&2
    exit 2
fi

export ENABLE_KVCACHED=true
export KVCACHED_AUTOPATCH=1
export PYTHONPATH="${SCRIPT_DIR}/sglang_sitecustomize:${KVCACHED_DIR}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
# Select the local policy once, before SGLang imports any patch module. No
# per-request policy-mode branch is added to the scheduler hot path.
source "${SCRIPT_DIR}/kvcached_cmm_policy_env.sh"
if [[ "${AME_SEMANTIC_RETENTION_ENABLE}" == "1" ]]; then
    case ",${KVCACHED_PATCH_FEATURES_EXTRA}," in
        *,ame_semantic_retention,*) ;;
        *) KVCACHED_PATCH_FEATURES_EXTRA="${KVCACHED_PATCH_FEATURES_EXTRA},ame_semantic_retention" ;;
    esac
fi
export KVCACHED_PATCH_FEATURES_EXTRA
export KVCACHED_USE_TORCH_PHYSICAL_GUARD="${KVCACHED_USE_TORCH_PHYSICAL_GUARD:-1}"
export KVCACHED_PHYSICAL_GUARD_HEADROOM_MIB="${KVCACHED_PHYSICAL_GUARD_HEADROOM_MIB:-2048}"
# Passive AME state/retention observations are not part of the native
# scheduler clock.  Bound their safe-point polling in live runs so the
# scheduler does not repeatedly scan request journals or reread an unchanged
# retention plan.  Set to 0 for protocol microbenchmarks/unit tests.
export KVCACHED_AME_SAFE_POINT_INTERVAL_S="${KVCACHED_AME_SAFE_POINT_INTERVAL_S:-0.1}"
# Plans are published on the much slower controller clock. One-second
# adoption remains below a decision interval while removing 90% of unchanged
# plan-file metadata syscalls from the inference scheduler.
export KVCACHED_AME_RETENTION_INTERVAL_S="${KVCACHED_AME_RETENTION_INTERVAL_S:-1.0}"
# Shrink previews require a complete radix/page scan and run at a coherent
# scheduler safe point.  The online controller needs both a local move and a
# large-step escape, not an exhaustive 10--20-target lattice on every sample.
# Bound synchronous scans to those two scale-spanning targets; all other
# targets are returned explicitly as unavailable for this decision epoch.
# Set to 0 only for offline/exhaustive characterization.
export KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP="${KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP:-2}"
# Phased wall-clock profile inside materialize_cmm_physical_state.  When
# enabled, each state stamp includes per-phase timing and GC gen-2 collection
# counts.  Calls exceeding 50 ms emit an ame-materialize-profile warning with
# the phase breakdown.  Default off; set to 1 for control-plane profiling.
export KVCACHED_AME_MATERIALIZE_PROFILE="${KVCACHED_AME_MATERIALIZE_PROFILE:-0}"
# Detailed per-call timing is a diagnostic mode, not part of the treatment.
# Keeping it off removes two clock reads and mutable-stat updates from every
# native admission attempt.  Set to 1 only for short control-plane profiles.
export KVCACHED_AME_CONTROL_HOOK_TIMING="${KVCACHED_AME_CONTROL_HOOK_TIMING:-0}"
# Adapt the original PrefillAdder commit budget to GMM-driven capacity.  This
# does not install another admission gate: native AddReqResult and the paper
# session admission controller remain authoritative.
export KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET="${KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET:-1}"
# SGLang may leave an empty running batch marked full after NO_TOKEN.  Retry
# the original session-admission/native-commit path at a bounded cadence
# instead of permanently blacklisting an unchanged queue/capacity state.
export KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_INTERVAL_S="${KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_INTERVAL_S:-0.1}"
export KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_WARNING_INTERVAL_S="${KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_WARNING_INTERVAL_S:-10}"
# Session-aware CMM reservation.  The request's own history narrows the
# worst-case output reservation after enough observations, while the
# component-private PL retention plan protects suspended MUST_RETURN prefixes.
# Both are fail-closed on cold start, so the policy remains safe before a
# session has usable history or before the first plan arrives.
if [[ "${AME_SEMANTIC_RETENTION_ENABLE}" == "1" ]]; then
    mkdir -p "${SEMANTIC_RETENTION_PLAN_DIR}"
    export KVCACHED_AME_SEMANTIC_RETENTION_PLAN_DIR="${SEMANTIC_RETENTION_PLAN_DIR}"
else
    unset KVCACHED_AME_SEMANTIC_RETENTION_PLAN_DIR || true
fi
# CMM-private PL continuation locality: keep exact/provisional semantic
# continuations ahead of unrelated cold requests while they wait for actual
# admission.  This does not expose session identity or KV details to GMM.
export KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY="${KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY:-true}"
# Reserve only a discounted amount for a PL-confirmed exact/provisional
# continuation.  This is deliberately separate from the generic
# FUTURE_RESERVE heuristic, which remains disabled for cold sessions.
export KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE="${KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE:-true}"
export KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_DISCOUNT="${KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_DISCOUNT:-0.25}"
# PL classifies a completed request whose backend session remains open as a
# suspended continuation rather than a terminal cache.  Let the CMM retain a
# bounded completion-gap prefix while the exact private AME plan is being
# refreshed.  The cap is a fraction of each component's own cache, so it does
# not expose KV geometry to the GMM and cannot consume the whole budget.
export KVCACHED_SGLANG_PROTECTION_PERCENTILE="${KVCACHED_SGLANG_PROTECTION_PERCENTILE:-0.75}"
export KVCACHED_SGLANG_PROTECTION_FRACTION="${KVCACHED_SGLANG_PROTECTION_FRACTION:-0.20}"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

declare -a SERVER_PIDS=()

cleanup() {
    local exit_code="${1:-0}"
    trap - EXIT INT TERM
    if ((${#SERVER_PIDS[@]})); then
        echo "[ours] stopping SGLang servers: ${SERVER_PIDS[*]}" >&2
        kill "${SERVER_PIDS[@]}" 2>/dev/null || true
        # A launcher can remain alive after its scheduler children have
        # already exited (notably while Python is reaping multiprocessing
        # helpers).  Bound teardown so the outer sweep does not abandon these
        # exact engine launchers when it is interrupted between cases.
        for _ in $(seq 1 100); do
            local any_alive=0
            for pid in "${SERVER_PIDS[@]}"; do
                if kill -0 "${pid}" 2>/dev/null; then
                    any_alive=1
                    break
                fi
            done
            ((any_alive == 0)) && break
            sleep 0.1
        done
        for pid in "${SERVER_PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                echo "[ours] force-stopping unresponsive launcher pid=${pid}" >&2
                kill -KILL "${pid}" 2>/dev/null || true
            fi
        done
        wait "${SERVER_PIDS[@]}" 2>/dev/null || true
    fi
    exit "${exit_code}"
}
trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to check SGLang health" >&2
    exit 1
fi

wait_for_server() {
    local pid="$1" port="$2" elapsed=0
    while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[ours] server on port ${port} exited during startup" >&2
            return 1
        fi
        if curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
            || curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:${port}/get_model_info" >/dev/null 2>&1; then
            return 0
        fi
        sleep "$STARTUP_POLL_SECONDS"
        elapsed=$((elapsed + STARTUP_POLL_SECONDS))
    done
    echo "[ours] timed out waiting for port ${port}" >&2
    return 1
}

cleanup_ipc() {
    local ipc="$1"
    PYTHONPATH="${KVCACHED_DIR}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "$PYTHON" - "$ipc" <<'PY'
import sys
from kvcached.cli.utils import delete_kv_cache_segment
from kvcached.integration.sglang.ame_budget_terminal import cleanup_budget_protocol
from kvcached.integration.sglang.ame_cmm_state_stamp import cleanup_cmm_state_protocol

name = sys.argv[1]
cleanup_budget_protocol(name)
cleanup_cmm_state_protocol(name)
delete_kv_cache_segment(name)
PY
}

start_engine() {
    local model="$1" port="$2" component="$3" ipc="$4" tp="$5"
    local cpuset="${6:-}"
    local provenance="${OURS_RUNTIME_DIR}/${component}.provenance.json"
    local engine_log="${OURS_RUNTIME_DIR}/${component}.server.log"
    local -a command=(
        "$PYTHON" "${SCRIPT_DIR}/launch_sglang_with_kvcached.py"
        --model-path "$model" --trust-remote-code
        --port "$port" --tp "$tp"
        --context-length "$CONTEXT_LENGTH"
        --enable-cache-report --enable-metrics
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
    # The session patch records ownership/continuations, while this argument
    # selects the actual SGLang session-aware request scheduler.  Keep it
    # explicit so the server log proves the policy used by the experiment.
    command+=(--schedule-policy "${SGLANG_SCHEDULE_POLICY}")

    mkdir -p "$OURS_RUNTIME_DIR"
    local -a launch_prefix=()
    if [[ "${CPU_AFFINITY}" == "1" ]]; then
        launch_prefix=(taskset -c "${cpuset}")
    fi
    echo "[ours] starting component=${component} model=${model} GPU=${GPU_ID} port=${port} ipc=${ipc} hicache=${USE_HICACHE} cpuset=${cpuset:-all}"
    CUDA_VISIBLE_DEVICES="$GPU_ID" \
    KVCACHED_IPC_NAME="$ipc" \
    KVCACHED_AME_COMPONENT_INSTANCE_ID="$component" \
    KVCACHED_RUNTIME_PROVENANCE_PATH="$provenance" \
    "${launch_prefix[@]}" "${command[@]}" > >(tee -a "$engine_log") 2>&1 &
    local pid="$!"
    SERVER_PIDS+=("$pid")
    wait_for_server "$pid" "$port"
    echo "[ours] healthy component=${component} endpoint=http://127.0.0.1:${port}"
}

cleanup_ipc "$PARENT_IPC"
cleanup_ipc "$CHILD_IPC"
start_engine "$PARENT_MODEL" "$PARENT_PORT" "$PARENT_COMPONENT_ID" "$PARENT_IPC" "$PARENT_TP" "$SGLANG_PARENT_CPUSET"
start_engine "$CHILD_MODEL" "$CHILD_PORT" "$CHILD_COMPONENT_ID" "$CHILD_IPC" "$CHILD_TP" "$SGLANG_CHILD_CPUSET"

if [[ "$AUTO_INITIALIZE_GLOBAL_POOL" == "1" ]]; then
    pool_init_args=(
        --parent-model "$PARENT_MODEL" --child-model "$CHILD_MODEL"
        --parent-component-id "$PARENT_COMPONENT_ID"
        --child-component-id "$CHILD_COMPONENT_ID"
        --parent-ipc "$PARENT_IPC" --child-ipc "$CHILD_IPC"
        --parent-tp "$PARENT_TP" --child-tp "$CHILD_TP"
        --pool-journal "$OURS_POOL_JOURNAL"
        --output "$OURS_ADMISSION_REPORT" --run-id "ours-$$"
        --reserve-gib "$OURS_POOL_RESERVE_GIB"
    )
    if [[ -n "${OURS_POOL_GIB}" ]]; then
        pool_init_args+=(--pool-gib "$OURS_POOL_GIB")
    fi
    if [[ -n "${OURS_PARENT_INITIAL_GIB}" ]]; then
        pool_init_args+=(
            --parent-budget-gib "$OURS_PARENT_INITIAL_GIB"
            --child-budget-gib "$OURS_CHILD_INITIAL_GIB"
        )
    fi
    "$PYTHON" "${AME_POOL_INITIALIZER}" "${pool_init_args[@]}"
fi

echo "[ours] both engines are ready; no workload/controller was started"
echo "[ours] cmm policy=${CMM_POLICY} schedule_policy=${SGLANG_SCHEDULE_POLICY} semantic_retention=${AME_SEMANTIC_RETENTION_ENABLE}"
echo "[ours] cmm budget_adapter=${KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET} session_policy_gate=${KVCACHED_SGLANG_ADMISSION_ENABLE} predicted_output=${KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT} future_reserve=${KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE} aging=${KVCACHED_SGLANG_SCHEDULE_AGING}"
echo "OURS_PARENT_IPC=${PARENT_IPC}"
echo "OURS_CHILD_IPC=${CHILD_IPC}"
echo "OURS_POOL_JOURNAL=${OURS_POOL_JOURNAL}"
echo "OURS_ADMISSION_REPORT=${OURS_ADMISSION_REPORT}"

status=0
for pid in "${SERVER_PIDS[@]}"; do
    wait "$pid" || status=1
done
SERVER_PIDS=()
exit "$status"
