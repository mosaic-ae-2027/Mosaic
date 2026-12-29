#!/usr/bin/env bash
# Run one fresh heterogeneous AMS/GMM/CMM experiment.
#
# Every invocation owns and tears down Qwen, the standalone embedder, the IVF
# server, the GMM daemon, and (for Ours) the online controller.  Static,
# Ours-OS, and Ours-Full therefore begin from the same component budgets and
# from a fresh physical residency state.
# EXPERIMENT_MODE selects any subset of NO_AMS, NO_GMM, and NO_CMM in that
# canonical order. CUSTOM preserves the historical ARM/LOCAL_POLICY interface.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

EXPERIMENT_MODE="${EXPERIMENT_MODE:-CUSTOM}"
ARM="${ARM:-ours_full}"
LOCAL_POLICY="${LOCAL_POLICY:-ours}"
AMS_ENABLE="${AMS_ENABLE:-auto}"
GMM_ACTUATION="${GMM_ACTUATION:-auto}"
source "${SCRIPT_DIR}/ablation_mode.sh"
resolve_ablation_mode "${EXPERIMENT_MODE}"
if [[ "${EXPERIMENT_MODE}" != "CUSTOM" ]]; then
  AMS_ENABLE="${ABLATION_AMS_ENABLE}"
  GMM_ACTUATION="${ABLATION_GMM_ACTUATION}"
  [[ "${AMS_ENABLE}" == "1" ]] && ARM=ours_full || ARM=ours_os
  if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
    LOCAL_POLICY=naive
  elif [[ "${AMS_ENABLE}" == "1" ]]; then
    LOCAL_POLICY=ours
  else
    LOCAL_POLICY=os_strict
  fi
fi
# EXPERIMENT_ARM is the paper-facing label. ARM selects global scoring, while
# LOCAL_POLICY selects component-local scheduling and residency behavior.
if [[ -z "${EXPERIMENT_ARM:-}" ]]; then
  if [[ "${EXPERIMENT_MODE}" == "CUSTOM" ]]; then
    EXPERIMENT_ARM="${ARM}"
  else
    EXPERIMENT_ARM="${EXPERIMENT_MODE}"
  fi
fi
WORKLOAD="${WORKLOAD:-browsecomp-plus}" # search-r1 or browsecomp-plus
GPU_IDS="${GPU_IDS:-${GPU_ID:-0,1,2,3}}"
GPU_IDS="${GPU_IDS//[[:space:]]/}"
IFS=',' read -r -a GPU_ID_ROWS <<< "${GPU_IDS}"
if ((${#GPU_ID_ROWS[@]} == 0)); then
  echo "GPU_IDS must contain at least one device" >&2
  exit 2
fi
for device_id in "${GPU_ID_ROWS[@]}"; do
  [[ "${device_id}" =~ ^[0-9]+$ ]] || {
    echo "GPU_IDS must be a comma-separated integer list: ${GPU_IDS}" >&2
    exit 2
  }
done
TP_SIZE="${TP_SIZE:-${#GPU_ID_ROWS[@]}}"
[[ "${TP_SIZE}" =~ ^[1-9][0-9]*$ ]] || { echo "TP_SIZE must be positive" >&2; exit 2; }
if ((TP_SIZE != ${#GPU_ID_ROWS[@]})); then
  echo "TP_SIZE=${TP_SIZE} differs from GPU_IDS count=${#GPU_ID_ROWS[@]}" >&2
  exit 2
fi
EXECUTION_DEVICE_IDS="$(seq -s, 0 $((TP_SIZE - 1)))"
RETRIEVAL_DEVICE_IDS="${EXECUTION_DEVICE_IDS}"
EMBEDDER_DEVICES="$(printf 'cuda:%s,' "${!GPU_ID_ROWS[@]}")"
EMBEDDER_DEVICES="${EMBEDDER_DEVICES%,}"

MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Llama-3.3-70B-Instruct}"
MODEL_TAG="$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]' | sed 's/\./p/g; s/[^a-z0-9-]/-/g; s/--*/-/g')"
MODEL_COMPONENT_ID="${MODEL_COMPONENT_ID:-retrieval-llm-${MODEL_TAG}}"
MODEL_IPC_NAME="${MODEL_IPC_NAME:-ours_retrieval_${MODEL_TAG//-/_}_${LLM_PORT:-18000}}"
LLM_PORT="${LLM_PORT:-18000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
# This is the native virtual KV ceiling advertised by the execution CMM, not
# its initial physical allocation.  A value of 0.80 truncates Llama-70B's
# domain at about 29.4 GiB on an 80-GiB device, even when the conserved elastic
# pool is 37 GiB.  The allocator then cannot represent transfers that move
# most weight residency to the execution component.  KVCached still maps only
# the GMM-issued budget, so 0.90 exposes the full deployment domain without
# assigning those bytes eagerly.
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"

FAISS_PYTHON="${FAISS_PYTHON:-/usr/bin/python3}"
SGLANG_PYTHON="${SGLANG_PYTHON:-/usr/bin/python3.12}"
EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
INDEX_PATH="${INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
NPROBE="${NPROBE:-512}"
FAISS_SERVING_SCOPE="${FAISS_SERVING_SCOPE:-index}"

# All components span the same GPU set symmetrically.  This scalar is the
# elastic budget on EACH device: TP KV capacity, one embedder replica, and one
# Faiss shard budget must sum to it.  Four-device physical totals are retained
# as telemetry but never mixed into this per-device conservation constraint.
POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES:-39728447488}"
EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES:-1120543744}"
INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES:-9596567552}"
INDEX_START_POOL="${INDEX_START_POOL:-10GB}"

NUM_REQUESTS="${NUM_REQUESTS:-41}"
CONCURRENCY="${CONCURRENCY:-41}"
RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY:-16}"
RPS="${RPS:--1}"
REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN:-poisson}"
[[ "${RETRIEVAL_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]] || {
  echo "RETRIEVAL_CONCURRENCY must be a positive integer" >&2
  exit 2
}
CONTROL_INTERVAL_SECONDS="${CONTROL_INTERVAL_SECONDS:-3}"
CONTROL_TIMEOUT_SECONDS="${CONTROL_TIMEOUT_SECONDS:-43200}"
REQUIRED_STABLE_CUTS="${REQUIRED_STABLE_CUTS:-2}"
MINIMUM_DWELL_SECONDS="${MINIMUM_DWELL_SECONDS:-6}"
# Cold-deployment switching hysteresis.  A TP4 donor-first transaction in the
# full-card Search-R1 deployment has a 2.1--4.13 s strong-terminal envelope;
# treating it as a 50 ms operation authorized sub-second "improvements" that
# could not amortize the resize itself.  Runtime transition observations still
# replace this deployment envelope through component-private profiles.
TRANSITION_MEAN_SECONDS="${TRANSITION_MEAN_SECONDS:-5.0}"
MAXIMUM_EVIDENCE_GAP_SECONDS="${MAXIMUM_EVIDENCE_GAP_SECONDS:-10}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-900}"
TELEMETRY_INTERVAL_SECONDS="${TELEMETRY_INTERVAL_SECONDS:-2}"

# KVCached's background page mapper makes rank-local progress and therefore
# can expose different scheduler capacities to tensor-parallel ranks.  A TP
# scheduler must make identical admission decisions on every rank, so TP runs
# map pages synchronously at the native PrefillAdder commit point.  Single-rank
# deployments retain the latency-hiding preallocator by default.
if ((TP_SIZE > 1)); then
  KVCACHED_PAGE_PREALLOC_ENABLED="${KVCACHED_PAGE_PREALLOC_ENABLED:-false}"
else
  KVCACHED_PAGE_PREALLOC_ENABLED="${KVCACHED_PAGE_PREALLOC_ENABLED:-true}"
fi

SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"
BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS:-${REPO_DIR}/data/traces/deep_research/records_success_trunc.json}"
BROWSECOMP_MAX_TURNS="${BROWSECOMP_MAX_TURNS:-0}"
# BrowseComp requests can spend more than ten minutes behind other 128K-context
# sessions at burst load.  Keep the HTTP lifetime distinct from the controller
# lifetime so a valid queued request is not mistaken for a failed task.
BROWSECOMP_REQUEST_TIMEOUT_SECONDS="${BROWSECOMP_REQUEST_TIMEOUT_SECONDS:-7200}"
COMPONENT_CONFIG="${COMPONENT_CONFIG:-${REPO_DIR}/orchestration/configs/retrieval_weight_components.json}"
PROFILE_SEED_DIR="${PROFILE_SEED_DIR-${REPO_DIR}/ae/calibration/retrieval_4a800_profile_snapshot}"
if [[ -z "${PROFILE_NAMESPACE:-}" ]]; then
  if [[ "${LOCAL_POLICY}" == "naive" ]]; then
    PROFILE_NAMESPACE="retrieval-profile-v2-strict-no-lmm"
  else
    PROFILE_NAMESPACE="retrieval-profile-v1"
  fi
fi

RUN_ID="${RUN_ID:-retrieval-${WORKLOAD}-${EXPERIMENT_ARM}-$(date -u +%Y%m%d-%H%M)-$$}"
RUN_DIR="${RUN_DIR:-${REPO_DIR}/results/retrieval_ours/${RUN_ID}}"
# AF_UNIX paths are short (typically 108 bytes); keep transport identity out of
# the descriptive artifact path.
GMM_SOCKET="${GMM_SOCKET:-/tmp/gmm/retrieval-$$.sock}"
DEMAND_PATH="${RUN_DIR}/ams-component-demand.json"
PROFILE_DIR="${RUN_DIR}/component-profiles"
PROFILE_DEPLOYMENT="${RUN_DIR}/profile-deployment.json"
PROFILE_SNAPSHOT="${RUN_DIR}/profile-snapshot"
ACTION_DIR="${RUN_DIR}/actions"
SEMANTIC_JOURNAL="${RUN_DIR}/ams-semantic-latest.json"
SEMANTIC_BEACON="${RUN_DIR}/ams-semantic-generation.json"
SEMANTIC_PUBLISHER_CONFIG="${RUN_DIR}/ams-semantic-publisher.json"
SEMANTIC_RETENTION_PLAN_DIR="${RUN_DIR}/semantic-retention-plans"
FAISS_TRACE_OUTPUT_DIR="${FAISS_TRACE_OUTPUT_DIR:-${RUN_DIR}/faiss-traces}"
FAISS_TRACE_BASENAME="${FAISS_TRACE_BASENAME:-faiss_trace}"
FAISS_OBS_OUTPUT_DIR="${FAISS_OBS_OUTPUT_DIR:-${RUN_DIR}/faiss-observability}"
FAISS_OBS_BASENAME="${FAISS_OBS_BASENAME:-faiss_obs}"

case "${ARM}" in
  static|ours_os|ours_full) ;;
  *) echo "ARM must be static, ours_os, or ours_full" >&2; exit 2 ;;
esac
case "${LOCAL_POLICY}" in
  ours|naive|os_strict) ;;
  *) echo "LOCAL_POLICY must be ours, naive, or os_strict" >&2; exit 2 ;;
esac
case "${AMS_ENABLE}" in
  auto|0|1) ;;
  *) echo "AMS_ENABLE must be auto, 0, or 1" >&2; exit 2 ;;
esac
case "${GMM_ACTUATION}" in
  auto|0|1) ;;
  *) echo "GMM_ACTUATION must be auto, 0, or 1" >&2; exit 2 ;;
esac
[[ "${EXPERIMENT_ARM}" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "EXPERIMENT_ARM must contain only letters, digits, dot, underscore, or dash" >&2
  exit 2
}
case "${WORKLOAD}" in
  search-r1|browsecomp-plus) ;;
  *) echo "WORKLOAD must be search-r1 or browsecomp-plus" >&2; exit 2 ;;
esac

if [[ "${AMS_ENABLE}" == "auto" ]]; then
  [[ "${LOCAL_POLICY}" == "os_strict" ]] && AMS_ENABLE_EFFECTIVE=0 || AMS_ENABLE_EFFECTIVE=1
else
  AMS_ENABLE_EFFECTIVE="${AMS_ENABLE}"
fi
# The semantic publisher binds AMS continuations to component-private backend
# scopes and drives local retention plans. It is therefore part of the local
# program-aware policy, not part of the AMS -> GMM aggregate-demand channel.
if [[ "${AMS_ENABLE_EFFECTIVE}" == "1" && "${LOCAL_POLICY}" == "ours" ]]; then
  SEMANTIC_PUBLISHER_ENABLE_EFFECTIVE=1
else
  SEMANTIC_PUBLISHER_ENABLE_EFFECTIVE=0
fi
if [[ "${GMM_ACTUATION}" == "auto" ]]; then
  [[ "${ARM}" == "static" ]] && GMM_ACTUATION_EFFECTIVE=0 || GMM_ACTUATION_EFFECTIVE=1
else
  GMM_ACTUATION_EFFECTIVE="${GMM_ACTUATION}"
fi

for path in "${MODEL_PATH}" "${EMBEDDER_MODEL_PATH}" "${INDEX_PATH}" \
  "${CORPUS_PATH}" "${COMPONENT_CONFIG}"; do
  [[ -e "${path}" ]] || { echo "required path not found: ${path}" >&2; exit 2; }
done
if [[ "${WORKLOAD}" == "search-r1" && ! -f "${SEARCH_R1_RECORDS}" ]]; then
  echo "Search-R1 replay records not found: ${SEARCH_R1_RECORDS}" >&2
  exit 2
fi
[[ -x "${FAISS_PYTHON}" ]] || { echo "Faiss Python not executable: ${FAISS_PYTHON}" >&2; exit 2; }
[[ -x "${SGLANG_PYTHON}" ]] || { echo "SGLang Python not executable: ${SGLANG_PYTHON}" >&2; exit 2; }

mkdir -p "${RUN_DIR}/gmm" "${PROFILE_DIR}" "${ACTION_DIR}" \
  "${SEMANTIC_RETENTION_PLAN_DIR}" "${FAISS_TRACE_OUTPUT_DIR}" \
  "${FAISS_OBS_OUTPUT_DIR}" "$(dirname "${GMM_SOCKET}")"
declare -a semantic_controller_args=()
if [[ "${SEMANTIC_PUBLISHER_ENABLE_EFFECTIVE}" == "1" ]]; then
  PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached" \
    "${FAISS_PYTHON}" - \
      "${RUN_ID}" "${SEMANTIC_JOURNAL}" "${SEMANTIC_BEACON}" \
      "${SEMANTIC_PUBLISHER_CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

from ams.publisher import build_publisher_config

run_id, journal, beacon, output = sys.argv[1:]
value = build_publisher_config(
    run_id=run_id,
    semantic_journal_path=Path(journal),
    generation_beacon_path=Path(beacon),
    journal_storage="APPEND_ONLY_LATEST_V2",
)
Path(output).write_text(
    json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8"
)
PY
  semantic_controller_args=(
    --semantic-run-id "${RUN_ID}"
    --semantic-journal "${SEMANTIC_JOURNAL}"
    --semantic-generation-beacon "${SEMANTIC_BEACON}"
    --semantic-retention-plan-dir "${SEMANTIC_RETENTION_PLAN_DIR}"
    --semantic-retention-max-scopes 0
  )
fi
PROFILE_DEPLOYMENT_FINGERPRINT="$(${FAISS_PYTHON} \
  "${SCRIPT_DIR}/manage_component_profiles.py" describe \
  --output "${PROFILE_DEPLOYMENT}" --gpu-ids "${GPU_IDS}" \
  --identity "profile_namespace=${PROFILE_NAMESPACE}" \
  --identity "gpu_ids=${GPU_IDS}" \
  --identity "tensor_parallel_size=${TP_SIZE}" \
  --identity "elastic_pool_budget_bytes=${POOL_BUDGET_BYTES}" \
  --identity "execution_mem_fraction_static=${MEM_FRACTION_STATIC}" \
  --identity "nprobe=${NPROBE}" \
  --identity "faiss_serving_scope=${FAISS_SERVING_SCOPE}" \
  --artifact "component_config=${COMPONENT_CONFIG}" \
  --artifact "execution_model=${MODEL_PATH}" \
  --artifact "embedder_model=${EMBEDDER_MODEL_PATH}" \
  --artifact "vector_index=${INDEX_PATH}" \
  --artifact "corpus=${CORPUS_PATH}")"
if [[ -n "${PROFILE_SEED_DIR}" ]]; then
  [[ -d "${PROFILE_SEED_DIR}" ]] || { echo "profile seed directory not found" >&2; exit 2; }
  [[ -f "${PROFILE_SEED_DIR}/snapshot.json" ]] || {
    echo "PROFILE_SEED_DIR must be an immutable profile snapshot" >&2
    exit 2
  }
  "${FAISS_PYTHON}" "${SCRIPT_DIR}/manage_component_profiles.py" restore \
    --snapshot "${PROFILE_SEED_DIR}" --deployment "${PROFILE_DEPLOYMENT}" \
    --output "${PROFILE_DIR}" >/dev/null
fi

declare -a OWNED_PIDS=()
declare -a OWNED_PGIDS=()

record_process() {
  local pid="$1" pgid
  pgid="$(ps -o pgid= -p "${pid}" | tr -d ' ')"
  OWNED_PIDS+=("${pid}")
  OWNED_PGIDS+=("${pgid}")
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    local pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[0-9]+$ && "${pgid}" != "0" && "${pgid}" != "$$" ]] || continue
    kill -TERM -- "-${pgid}" 2>/dev/null || true
  done
  for _ in $(seq 1 100); do
    local alive=0
    for pid in "${OWNED_PIDS[@]}"; do
      kill -0 "${pid}" 2>/dev/null && alive=1
    done
    ((alive == 0)) && break
    sleep 0.1
  done
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    local pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[0-9]+$ && "${pgid}" != "0" && "${pgid}" != "$$" ]] || continue
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  done
  wait "${OWNED_PIDS[@]}" 2>/dev/null || true
  rm -f "${GMM_SOCKET}"
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

health_ready() {
  local url="$1"
  curl --noproxy '*' --fail --silent --max-time 2 "${url}" >/dev/null 2>&1
}

wait_http() {
  local pid="$1" url="$2" label="$3" elapsed=0
  while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
    kill -0 "${pid}" 2>/dev/null || {
      echo "${label} exited during startup" >&2
      return 1
    }
    health_ready "${url}" && return 0
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "timed out waiting for ${label}: ${url}" >&2
  return 1
}

if health_ready "http://127.0.0.1:${LLM_PORT}/health"; then
  echo "LLM port ${LLM_PORT} already serves another process" >&2
  exit 2
fi
if health_ready "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/health"; then
  echo "retrieval port ${RETRIEVAL_PORT} already serves another process" >&2
  exit 2
fi

# Remove only the exact IPC name owned by this case.
PYTHONPATH="${REPO_DIR}/kvcached:${REPO_DIR}" "${SGLANG_PYTHON}" - "${MODEL_IPC_NAME}" <<'PY'
import sys
from kvcached.cli.utils import delete_kv_cache_segment
from kvcached.integration.sglang.ame_budget_terminal import cleanup_budget_protocol
from kvcached.integration.sglang.ame_cmm_state_stamp import cleanup_cmm_state_protocol

name = sys.argv[1]
cleanup_budget_protocol(name)
cleanup_cmm_state_protocol(name)
delete_kv_cache_segment(name)
PY

export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached${PYTHONPATH:+:${PYTHONPATH}}"
PROGRAM_DEMAND_ENABLE_EFFECTIVE=false
WORKLOAD_SESSION_ENABLE_EFFECTIVE=false
WORKLOAD_PROGRAM_SIGNAL_ENABLE_EFFECTIVE=false
if [[ "${AMS_ENABLE_EFFECTIVE}" == "1" ]]; then
  PROGRAM_DEMAND_ENABLE_EFFECTIVE=true
fi
# Raw program/session identity may reach a component only when its local
# program-aware policy is enabled. The strict w/o-LMM arm keeps the anonymous
# AMS demand journal for GMM, but uses a stateless component request path.
if [[ "${AMS_ENABLE_EFFECTIVE}" == "1" && "${LOCAL_POLICY}" == "ours" ]]; then
  WORKLOAD_SESSION_ENABLE_EFFECTIVE=true
  WORKLOAD_PROGRAM_SIGNAL_ENABLE_EFFECTIVE=true
fi
if [[ "${LOCAL_POLICY}" == "ours" ]]; then
  # Preserve the paper CMM's native session admission semantics. The generic
  # adapter and GMM extend this mechanism; they do not replace its commit path.
  # shellcheck source=kvcached_session_cmm_env.sh
  source "${SCRIPT_DIR}/kvcached_session_cmm_env.sh"
  KVCACHED_PATCH_FEATURES_EFFECTIVE="elastic_memory,shrink,session,observability"
  KVCACHED_PATCH_FEATURES_EXTRA_EFFECTIVE="ame_budget_terminal,ame_state_stamp,ame_semantic_retention"
  KVCACHED_SCHEDULE_POLICY_EFFECTIVE="session"
  KVCACHED_ADMISSION_ENABLE_EFFECTIVE="${KVCACHED_SGLANG_ADMISSION_ENABLE:-true}"
  KVCACHED_PREDICTED_OUTPUT_EFFECTIVE="${KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT:-true}"
  KVCACHED_FUTURE_RESERVE_EFFECTIVE="${KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE:-true}"
  KVCACHED_SEMANTIC_PRIORITY_EFFECTIVE="true"
  KVCACHED_SEMANTIC_FUTURE_RESERVE_EFFECTIVE="true"
  KVCACHED_RETENTION_PLAN_DIR_EFFECTIVE="${SEMANTIC_RETENTION_PLAN_DIR}"
  FAISS_STRATEGY_EFFECTIVE="ours"
  FAISS_SCHEDULER_TYPE_EFFECTIVE="${FAISS_SCHEDULER_TYPE:-fifo}"
  FAISS_EVICTION_POLICY_EFFECTIVE="${FAISS_EVICTION_POLICY:-lfu}"
  FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE="${FAISS_CLUSTER_POLICY_TYPE:-session_aware_unified_score}"
  FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE="${FAISS_ENABLE_CROSS_SESSION_HOT:-true}"
  FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE="${FAISS_ENABLE_SESSION_CLUSTERING:-true}"
  FAISS_STABLE_SWAP_ENABLED_EFFECTIVE="${FAISS_STABLE_SWAP_ENABLED:-true}"
  FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE="${FAISS_ACTIVATION_DECAY_INTERVAL:-64}"
elif [[ "${LOCAL_POLICY}" == "naive" ]]; then
  # Strict w/o LMM: this process is only a budget/state terminal for GMM. AMS
  # continues to publish anonymous aggregate demand to GMM, but no session or
  # program identifier reaches KVCached/Faiss and no program-aware local state,
  # admission, scheduling, eviction, or retention consumer is loaded.
  KVCACHED_PATCH_FEATURES_EFFECTIVE="elastic_memory,shrink,observability"
  KVCACHED_PATCH_FEATURES_EXTRA_EFFECTIVE="ame_budget_terminal,ame_state_stamp"
  KVCACHED_SCHEDULE_POLICY_EFFECTIVE="fcfs"
  # This switch also gates the non-semantic PrefillAdder budget adapter. The
  # session_scheduling feature remains absent, so no PL admission policy loads.
  KVCACHED_ADMISSION_ENABLE_EFFECTIVE="true"
  KVCACHED_PREDICTED_OUTPUT_EFFECTIVE="false"
  KVCACHED_FUTURE_RESERVE_EFFECTIVE="false"
  KVCACHED_SEMANTIC_PRIORITY_EFFECTIVE="false"
  KVCACHED_SEMANTIC_FUTURE_RESERVE_EFFECTIVE="false"
  KVCACHED_RETENTION_PLAN_DIR_EFFECTIVE=""
  FAISS_STRATEGY_EFFECTIVE="naive"
  FAISS_SCHEDULER_TYPE_EFFECTIVE="fifo"
  FAISS_EVICTION_POLICY_EFFECTIVE="lfu"
  FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE="backend_lfu"
  FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE="false"

  FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE="false"
  FAISS_STABLE_SWAP_ENABLED_EFFECTIVE="false"
  FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE="0"
else
  # OS-strict: retain only component-local cache/OS observables. No AMS route
  # demand, backend session, request program/session identifier, continuation
  # prediction, or semantic retention signal reaches either local manager.
  KVCACHED_PATCH_FEATURES_EFFECTIVE="elastic_memory,shrink,observability"
  KVCACHED_PATCH_FEATURES_EXTRA_EFFECTIVE="ame_budget_terminal,ame_state_stamp"
  KVCACHED_SCHEDULE_POLICY_EFFECTIVE="lpm"
  KVCACHED_ADMISSION_ENABLE_EFFECTIVE="true"
  KVCACHED_PREDICTED_OUTPUT_EFFECTIVE="false"
  KVCACHED_FUTURE_RESERVE_EFFECTIVE="false"
  KVCACHED_SEMANTIC_PRIORITY_EFFECTIVE="false"
  KVCACHED_SEMANTIC_FUTURE_RESERVE_EFFECTIVE="false"
  KVCACHED_RETENTION_PLAN_DIR_EFFECTIVE=""
  FAISS_STRATEGY_EFFECTIVE="ours"
  FAISS_SCHEDULER_TYPE_EFFECTIVE="fifo"
  FAISS_EVICTION_POLICY_EFFECTIVE="lfu"
  FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE="unified_score"
  FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE="false"
  FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE="false"
  FAISS_STABLE_SWAP_ENABLED_EFFECTIVE="true"
  FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE="64"
  PROGRAM_DEMAND_ENABLE_EFFECTIVE=false
  WORKLOAD_SESSION_ENABLE_EFFECTIVE=false
  WORKLOAD_PROGRAM_SIGNAL_ENABLE_EFFECTIVE=false
fi
env \
  CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 \
  PYTHONPATH="${REPO_DIR}/scripts/sglang_sitecustomize:${REPO_DIR}/kvcached:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
  KVCACHED_PATCH_FEATURES="${KVCACHED_PATCH_FEATURES_EFFECTIVE}" \
  KVCACHED_PATCH_FEATURES_EXTRA="${KVCACHED_PATCH_FEATURES_EXTRA_EFFECTIVE}" \
  KVCACHED_IPC_NAME="${MODEL_IPC_NAME}" \
  KVCACHED_AME_COMPONENT_INSTANCE_ID="${MODEL_COMPONENT_ID}" \
  KVCACHED_RUNTIME_PROVENANCE_PATH="${RUN_DIR}/qwen.provenance.json" \
  KVCACHED_PAGE_PREALLOC_ENABLED="${KVCACHED_PAGE_PREALLOC_ENABLED}" \
  KVCACHED_USE_TORCH_PHYSICAL_GUARD=1 \
  KVCACHED_PHYSICAL_GUARD_HEADROOM_MIB=2048 \
  KVCACHED_AME_SAFE_POINT_INTERVAL_S=0.1 \
  KVCACHED_AME_RETENTION_INTERVAL_S=1.0 \
  KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP=2 \
  KVCACHED_AME_CONTROL_HOOK_TIMING=0 \
  KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET=1 \
  KVCACHED_SGLANG_ADMISSION_ENABLE="${KVCACHED_ADMISSION_ENABLE_EFFECTIVE}" \
  KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT="${KVCACHED_PREDICTED_OUTPUT_EFFECTIVE}" \
  KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE="${KVCACHED_FUTURE_RESERVE_EFFECTIVE}" \
  KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX="${KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX:-${NUM_REQUESTS}}" \
  KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_INTERVAL_S=0.1 \
  KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY="${KVCACHED_SEMANTIC_PRIORITY_EFFECTIVE}" \
  KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE="${KVCACHED_SEMANTIC_FUTURE_RESERVE_EFFECTIVE}" \
  KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_DISCOUNT=0.25 \
  KVCACHED_SGLANG_PROTECTION_PERCENTILE=0.75 \
  KVCACHED_SGLANG_PROTECTION_FRACTION=0.20 \
  KVCACHED_SGLANG_TP_BATCH_GUARD="${KVCACHED_SGLANG_TP_BATCH_GUARD:-0}" \
  KVCACHED_SGLANG_TP_RESIZE_SYNC_INTERVAL="${KVCACHED_SGLANG_TP_RESIZE_SYNC_INTERVAL:-32}" \
  KVCACHED_SGLANG_TP_PHYSICAL_CAPACITY_SYNC_INTERVAL="${KVCACHED_SGLANG_TP_PHYSICAL_CAPACITY_SYNC_INTERVAL:-16}" \
  KVCACHED_AME_TP_SYMMETRIC_REPRESENTATIVE=1 \
  KVCACHED_AME_SEMANTIC_RETENTION_PLAN_DIR="${KVCACHED_RETENTION_PLAN_DIR_EFFECTIVE}" \
  SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  setsid "${SGLANG_PYTHON}" "${SCRIPT_DIR}/launch_sglang_with_kvcached.py" \
    --model-path "${MODEL_PATH}" --trust-remote-code \
    --host 127.0.0.1 --port "${LLM_PORT}" --tp "${TP_SIZE}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --context-length "${CONTEXT_LENGTH}" --enable-cache-report --enable-metrics \
    --schedule-policy "${KVCACHED_SCHEDULE_POLICY_EFFECTIVE}" --skip-server-warmup \
    >"${RUN_DIR}/qwen.server.log" 2>&1 &
QWEN_PID=$!
record_process "${QWEN_PID}"
wait_http "${QWEN_PID}" "http://127.0.0.1:${LLM_PORT}/health" "Qwen"

env \
  CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  PYTHON="${FAISS_PYTHON}" \
  EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
  EMBEDDER_DEVICES="${EMBEDDER_DEVICES}" \
  FAISS_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
  FAISS_GPU_DEVICES="${GPU_IDS}" \
  FAISS_SERVING_SCOPE="${FAISS_SERVING_SCOPE}" \
  AMS_WEIGHT_TRACKING_ENABLE=1 \
  FAISS_SCHEDULER_TYPE="${FAISS_SCHEDULER_TYPE_EFFECTIVE}" \
  FAISS_EVICTION_POLICY="${FAISS_EVICTION_POLICY_EFFECTIVE}" \
  FAISS_CLUSTER_POLICY_TYPE="${FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE}" \
  FAISS_ENABLE_CROSS_SESSION_HOT="${FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE}" \
  FAISS_ENABLE_SESSION_CLUSTERING="${FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE}" \
  FAISS_STABLE_SWAP_ENABLED="${FAISS_STABLE_SWAP_ENABLED_EFFECTIVE}" \
  FAISS_ACTIVATION_DECAY_INTERVAL="${FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE}" \
  FAISS_TRACE_ENABLED=true \
  FAISS_TRACE_OUTPUT_DIR="${FAISS_TRACE_OUTPUT_DIR}" \
  FAISS_TRACE_BASENAME="${FAISS_TRACE_BASENAME}" \
  FAISS_OBS_ENABLED=true \
  FAISS_OBS_OUTPUT_DIR="${FAISS_OBS_OUTPUT_DIR}" \
  FAISS_OBS_BASENAME="${FAISS_OBS_BASENAME}" \
  setsid bash "${SCRIPT_DIR}/launch_faiss_embedder_split.sh" \
    --gpu --strategy "${FAISS_STRATEGY_EFFECTIVE}" --port "${RETRIEVAL_PORT}" \
    --gpu-devices "${GPU_IDS}" --gpu-pool-size "${INDEX_START_POOL}" \
    --gpu-temp-memory 512MB --index-path "${INDEX_PATH}" \
    --corpus-path "${CORPUS_PATH}" --model-path "${EMBEDDER_MODEL_PATH}" \
    --nprobe "${NPROBE}" --topk 5 --max-batch-size 16 \
    >"${RUN_DIR}/retrieval.server.log" 2>&1 &
RETRIEVAL_PID=$!
record_process "${RETRIEVAL_PID}"
wait_http \
  "${RETRIEVAL_PID}" \
  "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/health" \
  "retrieval"

env PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached" \
  setsid "${FAISS_PYTHON}" -m gmm.cli.main daemon start --foreground \
    --socket "${GMM_SOCKET}" --no-memory-log --no-serving-log \
    >"${RUN_DIR}/gmm/daemon.log" 2>&1 &
GMM_PID=$!
record_process "${GMM_PID}"
for _ in $(seq 1 100); do
  [[ -S "${GMM_SOCKET}" ]] && break
  kill -0 "${GMM_PID}" 2>/dev/null || { echo "GMM daemon exited" >&2; exit 1; }
  sleep 0.1
done
[[ -S "${GMM_SOCKET}" ]] || { echo "GMM socket did not appear" >&2; exit 1; }

PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached" \
  "${FAISS_PYTHON}" "${SCRIPT_DIR}/register_retrieval_components.py" \
    --socket "${GMM_SOCKET}" --device-ids "${RETRIEVAL_DEVICE_IDS}" \
    --embedder-device-ids "${RETRIEVAL_DEVICE_IDS}" \
    --execution-ipc-name "${MODEL_IPC_NAME}" \
    --execution-component-id "${MODEL_COMPONENT_ID}" \
    --execution-device-ids "${EXECUTION_DEVICE_IDS}" \
    --execution-tp-size "${TP_SIZE}" \
    --execution-minimum-units "${EXECUTION_MINIMUM_UNITS:-1}" \
    --execution-health-url "http://127.0.0.1:${LLM_PORT}/health" \
    --require-execution-pool-endpoint \
    --elastic-pool-budget-bytes "${POOL_BUDGET_BYTES}" \
    --embedder-initial-budget-bytes "${EMBEDDER_INITIAL_BUDGET_BYTES}" \
    --index-initial-budget-bytes "${INDEX_INITIAL_BUDGET_BYTES}" \
    --serving-sample-interval-ms 500 \
    >"${RUN_DIR}/registration.json"

# Lightweight experiment telemetry is observational and is never consumed by
# either CMM quotes or GMM decisions.
if [[ "${TELEMETRY_INTERVAL_SECONDS}" != "0" ]]; then
  setsid nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits \
    --loop="${TELEMETRY_INTERVAL_SECONDS}" \
    >"${RUN_DIR}/gpu-telemetry.csv" 2>"${RUN_DIR}/gpu-telemetry.log" &
  TELEMETRY_PID=$!
  record_process "${TELEMETRY_PID}"
fi

controller_arm="${ARM}"
declare -a shadow_args=()
if [[ "${ARM}" == "static" ]]; then
  controller_arm="ours_full"
fi
if [[ "${GMM_ACTUATION_EFFECTIVE}" == "0" ]]; then
  shadow_args=(--shadow-only)
fi
env PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached" \
  setsid "${FAISS_PYTHON}" "${REPO_DIR}/orchestration/component_provider_controller.py" \
    --gmm-socket "${GMM_SOCKET}" \
    --component-config "${COMPONENT_CONFIG}" \
    --program-demand "${DEMAND_PATH}" \
    --pool-budget-bytes "${POOL_BUDGET_BYTES}" \
    --output "${RUN_DIR}/controller.json" \
    --action-journal-dir "${ACTION_DIR}" \
    --profile-state-dir "${PROFILE_DIR}" \
    --control-interval-seconds "${CONTROL_INTERVAL_SECONDS}" \
    --timeout-seconds "${CONTROL_TIMEOUT_SECONDS}" \
    --required-stable-cuts "${REQUIRED_STABLE_CUTS}" \
    --minimum-dwell-seconds "${MINIMUM_DWELL_SECONDS}" \
    --transition-mean-seconds "${TRANSITION_MEAN_SECONDS}" \
    --maximum-evidence-gap-seconds "${MAXIMUM_EVIDENCE_GAP_SECONDS}" \
    --actuation-arm "${controller_arm}" \
    --summary-base "vector-index=http://127.0.0.1:${RETRIEVAL_PORT}" \
    --execution-component "${MODEL_COMPONENT_ID}" \
    --execution-ipc-name "${MODEL_IPC_NAME}" \
    --execution-minimum-rate-samples 2 \
    "${semantic_controller_args[@]}" \
    "${shadow_args[@]}" \
    >"${RUN_DIR}/controller.log" 2>&1 &
CONTROLLER_PID=$!
record_process "${CONTROLLER_PID}"

if [[ "${PROGRAM_DEMAND_ENABLE_EFFECTIVE}" == "true" ]]; then
  export AMS_COMPONENT_DEMAND_PATH="${DEMAND_PATH}"
  export AMS_RETRIEVAL_COMPONENT_IDS="embedder,vector-index"
  export AMS_LLM_COMPONENT_ID="${MODEL_COMPONENT_ID}"
  export AMS_COMPONENT_IDS="${MODEL_COMPONENT_ID},embedder,vector-index"
else
  unset AMS_COMPONENT_DEMAND_PATH
  unset AMS_RETRIEVAL_COMPONENT_IDS
  unset AMS_LLM_COMPONENT_ID
  unset AMS_COMPONENT_IDS
fi
if [[ "${SEMANTIC_PUBLISHER_ENABLE_EFFECTIVE}" == "1" ]]; then
  export AMS_SEMANTIC_PUBLISHER_CONFIG="${SEMANTIC_PUBLISHER_CONFIG}"
else
  unset AMS_SEMANTIC_PUBLISHER_CONFIG
fi
if [[ "${WORKLOAD}" == "search-r1" ]]; then
  # Use Search-R1's canonical replay launcher directly.  This trace contains
  # recorded <think> blocks, so force the ordinary replay path and never pass
  # run.py's --no-thinking option.  Fresh engines make an explicit cache flush
  # unnecessary and avoid racing the online controller during startup.
  (
    cd "${REPO_DIR}/agent_playground/Search-R1/scripts/inference_test"
    env \
      PYTHON="${FAISS_PYTHON}" \
      MODEL="${MODEL_PATH}" \
      REPLAY_RECORDS="${SEARCH_R1_RECORDS}" \
      REPLAY_NO_THINKING="${REPLAY_NO_THINKING:-0}" \
      REPLAY_STOP_ON_MISMATCH=0 \
      REPLAY_CONSTRAINT=ebnf \
      REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN}" \
      SGLANG_SESSION_ENABLE="${WORKLOAD_SESSION_ENABLE_EFFECTIVE}" \
      REPLAY_PROGRAM_SIGNAL_ENABLE="${WORKLOAD_PROGRAM_SIGNAL_ENABLE_EFFECTIVE}" \
      LLM_ENGINE=sglang LLM_PROXY=none \
      LLM_PORT="${LLM_PORT}" RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      RPS="${RPS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY}" \
      NUM_REQUESTS="${NUM_REQUESTS}" \
      OUTPUT_DIR="${RUN_DIR}/workload" \
      FLUSH_CACHE_BEFORE_RUN=0 \
      bash ./run_test.sh
  ) >"${RUN_DIR}/workload.log" 2>&1
  if [[ -d "${RUN_DIR}/workload_no_thinking" && ! -e "${RUN_DIR}/workload" ]]; then
    ln -s workload_no_thinking "${RUN_DIR}/workload"
  fi
else
  declare -a browsecomp_session_args=()
  if [[ "${WORKLOAD_SESSION_ENABLE_EFFECTIVE}" == "true" ]]; then
    browsecomp_session_args=(--session-aware)
  fi
  "${FAISS_PYTHON}" \
    "${REPO_DIR}/agent_playground/BrowseComp-Plus/trace/replay_agent_trace.py" \
    --records "${BROWSECOMP_RECORDS}" \
    --llm-url "http://127.0.0.1:${LLM_PORT}/v1/chat/completions" \
    --faiss-url "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/batch_search" \
    --model "${MODEL_PATH}" --concurrency "${CONCURRENCY}" --rps "${RPS}" \
    --retrieval-concurrency "${RETRIEVAL_CONCURRENCY}" \
    --limit "${NUM_REQUESTS}" --max-turns "${BROWSECOMP_MAX_TURNS}" \
    --timeout "${BROWSECOMP_REQUEST_TIMEOUT_SECONDS}" \
    "${browsecomp_session_args[@]}" --output "${RUN_DIR}/workload" \
    >"${RUN_DIR}/workload.log" 2>&1
fi

if [[ "${WORKLOAD}" == "search-r1" ]]; then
  WORKLOAD_REPLAY_RECORDS="${SEARCH_R1_RECORDS}"
else
  WORKLOAD_REPLAY_RECORDS="${BROWSECOMP_RECORDS}"
fi

if [[ -n "${CONTROLLER_PID:-}" ]]; then
  kill -TERM -- "-$(ps -o pgid= -p "${CONTROLLER_PID}" | tr -d ' ')" 2>/dev/null || true
  wait "${CONTROLLER_PID}" 2>/dev/null || true
fi

WORKLOAD_VALIDATION_STATUS=0
# Both replay runners report per-request failures in summary.json but may still
# exit zero.  Never label a partial or crashed workload as a completed systems
# experiment.
if ! "${FAISS_PYTHON}" - "${RUN_DIR}/workload/summary.json" "${NUM_REQUESTS}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = int(sys.argv[2])
if not path.is_file():
    raise SystemExit(f"workload summary is missing: {path}")
summary = json.loads(path.read_text())
count = int(summary.get("count", -1))
success = int(summary.get("success", -1))
if count != expected or success != expected:
    raise SystemExit(
        f"workload incomplete: expected={expected}, count={count}, success={success}"
    )
PY
then
  WORKLOAD_VALIDATION_STATUS=3
fi

SEMANTIC_PUBLISHER_ENABLED_JSON=false
if [[ "${SEMANTIC_PUBLISHER_ENABLE_EFFECTIVE}" == "1" ]]; then
  SEMANTIC_PUBLISHER_ENABLED_JSON=true
fi
AMS_ENABLED_JSON=false
if [[ "${AMS_ENABLE_EFFECTIVE}" == "1" ]]; then
  AMS_ENABLED_JSON=true
fi
GMM_ACTUATION_ENABLED_JSON=false
CONTROLLER_SHADOW_ONLY_JSON=false
if [[ "${GMM_ACTUATION_EFFECTIVE}" == "1" ]]; then
  GMM_ACTUATION_ENABLED_JSON=true
else
  CONTROLLER_SHADOW_ONLY_JSON=true
fi
CMM_ENABLED_JSON=true
if [[ "${LOCAL_POLICY}" == "naive" ]]; then
  CMM_ENABLED_JSON=false
fi

cat >"${RUN_DIR}/manifest.json" <<EOF
{
  "schema_version": "ams.heterogeneous-experiment.v1",
  "experiment_mode": "${EXPERIMENT_MODE}",
  "arm": "${ARM}",
  "experiment_arm": "${EXPERIMENT_ARM}",
  "controller_arm": "${controller_arm}",
  "controller_shadow_only": ${CONTROLLER_SHADOW_ONLY_JSON},
  "gmm_actuation_enabled": ${GMM_ACTUATION_ENABLED_JSON},
  "cmm_enabled": ${CMM_ENABLED_JSON},
  "ams_enabled": ${AMS_ENABLED_JSON},
  "ams_semantic_publisher_enabled": ${SEMANTIC_PUBLISHER_ENABLED_JSON},
  "ams_program_demand_enabled": ${PROGRAM_DEMAND_ENABLE_EFFECTIVE},
  "workload_session_enabled": ${WORKLOAD_SESSION_ENABLE_EFFECTIVE},
  "workload_program_signal_enabled": ${WORKLOAD_PROGRAM_SIGNAL_ENABLE_EFFECTIVE},
  "local_policy": "${LOCAL_POLICY}",
  "kvcached_schedule_policy": "${KVCACHED_SCHEDULE_POLICY_EFFECTIVE}",
  "kvcached_patch_features": "${KVCACHED_PATCH_FEATURES_EFFECTIVE}",
  "kvcached_patch_features_extra": "${KVCACHED_PATCH_FEATURES_EXTRA_EFFECTIVE}",
  "kvcached_admission_budget_adapter_enabled": ${KVCACHED_ADMISSION_ENABLE_EFFECTIVE},
  "kvcached_predicted_output_enabled": ${KVCACHED_PREDICTED_OUTPUT_EFFECTIVE},
  "kvcached_future_reserve_enabled": ${KVCACHED_FUTURE_RESERVE_EFFECTIVE},
  "kvcached_semantic_priority_enabled": ${KVCACHED_SEMANTIC_PRIORITY_EFFECTIVE},
  "kvcached_semantic_future_reserve_enabled": ${KVCACHED_SEMANTIC_FUTURE_RESERVE_EFFECTIVE},
  "faiss_strategy": "${FAISS_STRATEGY_EFFECTIVE}",
  "faiss_scheduler_type": "${FAISS_SCHEDULER_TYPE_EFFECTIVE}",
  "faiss_eviction_policy": "${FAISS_EVICTION_POLICY_EFFECTIVE}",
  "faiss_cluster_policy_type": "${FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE}",
  "faiss_cross_session_hot_enabled": ${FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE},
  "faiss_session_clustering_enabled": ${FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE},
  "faiss_stable_swap_enabled": ${FAISS_STABLE_SWAP_ENABLED_EFFECTIVE},
  "faiss_activation_decay_interval": ${FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE},
  "workload": "${WORKLOAD}",
  "model_path": "${MODEL_PATH}",
  "context_length": ${CONTEXT_LENGTH},
  "tensor_parallel_size": ${TP_SIZE},
  "llm_physical_gpu_ids": "${GPU_IDS}",
  "retrieval_physical_gpu_ids": "${GPU_IDS}",
  "embedder_parallelism": "DATA_PARALLEL",
  "elastic_pool_scope": "SYMMETRIC_PER_DEVICE",
  "elastic_pool_budget_bytes": ${POOL_BUDGET_BYTES},
  "execution_mem_fraction_static": ${MEM_FRACTION_STATIC},
  "initial_embedder_budget_bytes": ${EMBEDDER_INITIAL_BUDGET_BYTES},
  "initial_index_budget_bytes": ${INDEX_INITIAL_BUDGET_BYTES},
  "num_requests": ${NUM_REQUESTS},
  "concurrency": ${CONCURRENCY},
  "retrieval_concurrency": ${RETRIEVAL_CONCURRENCY},
  "rps": ${RPS},
  "gmm_required_stable_cuts": ${REQUIRED_STABLE_CUTS},
  "gmm_minimum_dwell_seconds": ${MINIMUM_DWELL_SECONDS},
  "gmm_transition_mean_seconds": ${TRANSITION_MEAN_SECONDS},
  "gmm_maximum_evidence_gap_seconds": ${MAXIMUM_EVIDENCE_GAP_SECONDS},
  "tp_physical_capacity_sync_interval": ${KVCACHED_SGLANG_TP_PHYSICAL_CAPACITY_SYNC_INTERVAL:-16},
  "profile_namespace": "${PROFILE_NAMESPACE}",
  "profile_deployment_fingerprint": "${PROFILE_DEPLOYMENT_FINGERPRINT}",
  "profile_seed_snapshot": "${PROFILE_SEED_DIR}",
  "profile_output_snapshot": "${PROFILE_SNAPSHOT}",
  "replay_records": "${WORKLOAD_REPLAY_RECORDS}",
  "replay_no_thinking": false,
  "faiss_serving_scope": "${FAISS_SERVING_SCOPE}",
  "browsecomp_max_turns": ${BROWSECOMP_MAX_TURNS},
  "browsecomp_request_timeout_seconds": ${BROWSECOMP_REQUEST_TIMEOUT_SECONDS},
  "native_component_state_exposed_to_gmm": false
}
EOF

if ((WORKLOAD_VALIDATION_STATUS != 0)); then
  echo "invalid workload result: ${RUN_DIR}/workload/summary.json" >&2
  exit "${WORKLOAD_VALIDATION_STATUS}"
fi
"${FAISS_PYTHON}" "${SCRIPT_DIR}/manage_component_profiles.py" freeze \
  --profiles "${PROFILE_DIR}" --deployment "${PROFILE_DEPLOYMENT}" \
  --output "${PROFILE_SNAPSHOT}" >/dev/null
echo "completed: ${RUN_DIR}"
