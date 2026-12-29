#!/usr/bin/env bash
# Build reusable CMM-private service/transition support for the split
# embedder + IVF deployment.  No LLM is started, so the two weight CMMs may
# safely visit their published domain endpoints.  Timed experiments consume
# the resulting directory through PROFILE_SEED_DIR.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_POLICY="${LOCAL_POLICY:-ours}"
GPU_IDS="${GPU_IDS:-${GPU_ID:-0}}"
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
if ((TP_SIZE != ${#GPU_ID_ROWS[@]})); then
  echo "TP_SIZE=${TP_SIZE} differs from GPU_IDS count=${#GPU_ID_ROWS[@]}" >&2
  exit 2
fi
LOGICAL_DEVICE_IDS="$(seq -s, 0 $((TP_SIZE - 1)))"
EMBEDDER_DEVICES="$(printf 'cuda:%s,' "${!GPU_ID_ROWS[@]}")"
EMBEDDER_DEVICES="${EMBEDDER_DEVICES%,}"
MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Qwen3-32B}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
FAISS_PYTHON="${FAISS_PYTHON:-/usr/bin/python3}"
EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
INDEX_PATH="${INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
NPROBE="${NPROBE:-512}"
INDEX_START_POOL="${INDEX_START_POOL:-6GB}"
INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES:-6442450944}"
EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES:-0}"
POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES:-11589526528}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"
COMPONENT_CONFIG="${COMPONENT_CONFIG:-${REPO_DIR}/orchestration/configs/retrieval_weight_components.json}"
PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-profile-v1}"
BATCH_SIZES="${BATCH_SIZES:-1,4,16}"
SAMPLES_PER_BATCH_SIZE="${SAMPLES_PER_BATCH_SIZE:-4}"
ALLOCATION_PASSES="${ALLOCATION_PASSES:-2}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-900}"

RUN_ID="${RUN_ID:-retrieval-weight-calibration-${LOCAL_POLICY}-$(date -u +%Y%m%d-%H%M%S)-$$}"
RUN_DIR="${RUN_DIR:-${REPO_DIR}/results/retrieval_calibration/${RUN_ID}}"
PROFILE_DIR="${RUN_DIR}/component-profiles"
PROFILE_DEPLOYMENT="${RUN_DIR}/profile-deployment.json"
PROFILE_SNAPSHOT="${RUN_DIR}/profile-snapshot"
DEMAND_PATH="${RUN_DIR}/empty-program-demand.json"
GMM_SOCKET="${GMM_SOCKET:-/tmp/gmm/retrieval-calibration-$$.sock}"
FAISS_TRACE_OUTPUT_DIR="${FAISS_TRACE_OUTPUT_DIR:-${RUN_DIR}/faiss-traces}"
FAISS_OBS_OUTPUT_DIR="${FAISS_OBS_OUTPUT_DIR:-${RUN_DIR}/faiss-observability}"

case "${LOCAL_POLICY}" in
  ours|naive) ;;
  *) echo "LOCAL_POLICY must be ours or naive" >&2; exit 2 ;;
esac

for path in "${MODEL_PATH}" "${EMBEDDER_MODEL_PATH}" "${INDEX_PATH}" "${CORPUS_PATH}" \
  "${COMPONENT_CONFIG}"; do
  [[ -e "${path}" ]] || { echo "required path not found: ${path}" >&2; exit 2; }
done
[[ -x "${FAISS_PYTHON}" ]] || { echo "Faiss Python not executable" >&2; exit 2; }
mkdir -p "${RUN_DIR}/gmm" "${PROFILE_DIR}" "${FAISS_TRACE_OUTPUT_DIR}" \
  "${FAISS_OBS_OUTPUT_DIR}" "$(dirname "${GMM_SOCKET}")"
if [[ "${REQUIRE_FULL_INITIAL_RESIDENCY:-0}" == "1" ]]; then
  "${FAISS_PYTHON}" - "${GPU_IDS}" "${RUN_DIR}/gpu-before-calibration.csv" <<'PY_IDLE_CHECK'
import pathlib, subprocess, sys
selected = {int(value) for value in sys.argv[1].split(",")}
rows = subprocess.check_output([
    "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
    "--format=csv,noheader,nounits",
], text=True, timeout=10)
pathlib.Path(sys.argv[2]).write_text(rows)
seen = set()
for row in rows.splitlines():
    gpu, memory, utilization = map(int, row.split(","))
    if gpu in selected:
        seen.add(gpu)
        if memory > 100 or utilization:
            raise SystemExit("Full retrieval calibration requires idle GPUs: " + row)
if seen != selected:
    raise SystemExit("selected calibration GPUs were not all observed")
PY_IDLE_CHECK
fi

PROFILE_RUNTIME_ARGS=()
if [[ -n "${RUNTIME_IDENTITY_JSON:-}" ]]; then
  [[ -f "${RUNTIME_IDENTITY_JSON}" ]] || { echo "runtime identity file missing" >&2; exit 2; }
  RUNTIME_IDENTITY_SHA256="$("${FAISS_PYTHON}" - "${RUNTIME_IDENTITY_JSON}" <<'PY_RUNTIME_IDENTITY'
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
PY_RUNTIME_IDENTITY
)"
  PROFILE_RUNTIME_ARGS+=(--identity "runtime_configuration_sha256=${RUNTIME_IDENTITY_SHA256}")
fi

PROFILE_DEPLOYMENT_FINGERPRINT="$(${FAISS_PYTHON} \
  "${SCRIPT_DIR}/manage_component_profiles.py" describe \
  --output "${PROFILE_DEPLOYMENT}" --gpu-ids "${GPU_IDS}" "${PROFILE_RUNTIME_ARGS[@]}" \
  --identity "profile_namespace=${PROFILE_NAMESPACE}" \
  --identity "gpu_ids=${GPU_IDS}" \
  --identity "tensor_parallel_size=${TP_SIZE}" \
  --identity "elastic_pool_budget_bytes=${POOL_BUDGET_BYTES}" \
  --identity "execution_mem_fraction_static=${MEM_FRACTION_STATIC}" \
  --identity "nprobe=${NPROBE}" \
  --identity "faiss_serving_scope=index" \
  --artifact "component_config=${COMPONENT_CONFIG}" \
  --artifact "execution_model=${MODEL_PATH}" \
  --artifact "embedder_model=${EMBEDDER_MODEL_PATH}" \
  --artifact "vector_index=${INDEX_PATH}" \
  --artifact "corpus=${CORPUS_PATH}")"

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

export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached${PYTHONPATH:+:${PYTHONPATH}}"

if curl --noproxy '*' --fail --silent --max-time 2 \
  "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/health" >/dev/null 2>&1; then
  echo "retrieval port ${RETRIEVAL_PORT} is already in use" >&2
  exit 2
fi

if [[ "${LOCAL_POLICY}" == "ours" ]]; then
  FAISS_STRATEGY_EFFECTIVE="ours"
  FAISS_SCHEDULER_TYPE_EFFECTIVE="${FAISS_SCHEDULER_TYPE:-fifo}"
  FAISS_EVICTION_POLICY_EFFECTIVE="${FAISS_EVICTION_POLICY:-lfu}"
  FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE="${FAISS_CLUSTER_POLICY_TYPE:-session_aware_unified_score}"
  FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE="${FAISS_ENABLE_CROSS_SESSION_HOT:-true}"
  FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE="${FAISS_ENABLE_SESSION_CLUSTERING:-true}"
  FAISS_STABLE_SWAP_ENABLED_EFFECTIVE="${FAISS_STABLE_SWAP_ENABLED:-true}"
  FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE="${FAISS_ACTIVATION_DECAY_INTERVAL:-64}"
else
  FAISS_STRATEGY_EFFECTIVE="naive"
  FAISS_SCHEDULER_TYPE_EFFECTIVE="fifo"
  FAISS_EVICTION_POLICY_EFFECTIVE="lfu"
  FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE="backend_lfu"
  FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE="false"
  FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE="false"
  FAISS_STABLE_SWAP_ENABLED_EFFECTIVE="false"
  FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE="0"
fi

env \
  CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  PYTHON="${FAISS_PYTHON}" \
  EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
  EMBEDDER_DEVICES="${EMBEDDER_DEVICES}" \
  FAISS_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
  FAISS_GPU_DEVICES="${LOGICAL_DEVICE_IDS}" \
  FAISS_EMBEDDING_DEVICES="${LOGICAL_DEVICE_IDS}" \
  FAISS_SERVING_SCOPE=index \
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
  FAISS_TRACE_BASENAME=faiss_trace \
  FAISS_OBS_ENABLED=true \
  FAISS_OBS_OUTPUT_DIR="${FAISS_OBS_OUTPUT_DIR}" \
  FAISS_OBS_BASENAME=faiss_obs \
  setsid bash "${SCRIPT_DIR}/launch_faiss_embedder_split.sh" \
    --gpu --strategy "${FAISS_STRATEGY_EFFECTIVE}" --port "${RETRIEVAL_PORT}" \
    --gpu-devices "${LOGICAL_DEVICE_IDS}" --gpu-pool-size "${INDEX_START_POOL}" \
    --gpu-temp-memory 512MB --index-path "${INDEX_PATH}" \
    --corpus-path "${CORPUS_PATH}" --model-path "${EMBEDDER_MODEL_PATH}" \
    --nprobe "${NPROBE}" --topk 5 --max-batch-size 16 \
    >"${RUN_DIR}/retrieval.server.log" 2>&1 &
RETRIEVAL_PID=$!
record_process "${RETRIEVAL_PID}"

elapsed=0
while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
  kill -0 "${RETRIEVAL_PID}" 2>/dev/null || {
    echo "retrieval service exited during startup" >&2
    exit 1
  }
  if curl --noproxy '*' --fail --silent --max-time 2 \
    "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done
((elapsed < STARTUP_TIMEOUT_SECONDS)) || { echo "retrieval startup timed out" >&2; exit 1; }

if [[ "${REQUIRE_FULL_INITIAL_RESIDENCY:-0}" == "1" ]]; then
  "${FAISS_PYTHON}" "${SCRIPT_DIR}/assert_full_retrieval_residency.py" \
    --base-url "http://127.0.0.1:${RETRIEVAL_PORT}" \
    --output "${RUN_DIR}/retrieval-residency-before.json"
fi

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

"${FAISS_PYTHON}" "${SCRIPT_DIR}/register_retrieval_components.py" \
  --socket "${GMM_SOCKET}" --device-ids "${LOGICAL_DEVICE_IDS}" \
  --embedder-device-ids "${LOGICAL_DEVICE_IDS}" \
  --embedder-initial-budget-bytes "${EMBEDDER_INITIAL_BUDGET_BYTES}" \
  --index-initial-budget-bytes "${INDEX_INITIAL_BUDGET_BYTES}" \
  --serving-sample-interval-ms 100 \
  >"${RUN_DIR}/registration.json"

PROFILE_SUMMARY_ARGS=()
if [[ -n "${FAISS_EMBEDDER_URL:-}" ]]; then
  PROFILE_SUMMARY_ARGS+=(--embedder-summary-base "${FAISS_EMBEDDER_URL}")
fi
"${FAISS_PYTHON}" "${SCRIPT_DIR}/calibrate_retrieval_weight_profiles.py" "${PROFILE_SUMMARY_ARGS[@]}" \
  --gmm-socket "${GMM_SOCKET}" \
  --component-config "${COMPONENT_CONFIG}" \
  --program-demand "${DEMAND_PATH}" \
  --profile-state-dir "${PROFILE_DIR}" \
  --retrieval-url "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/batch_search" \
  --summary-base "http://127.0.0.1:${RETRIEVAL_PORT}" \
  --pool-budget-bytes "${POOL_BUDGET_BYTES}" \
  --batch-sizes "${BATCH_SIZES}" \
  --samples-per-batch-size "${SAMPLES_PER_BATCH_SIZE}" \
  --allocation-passes "${ALLOCATION_PASSES}" \
  --output "${RUN_DIR}/calibration.json" \
  >"${RUN_DIR}/calibration.log" 2>&1

"${FAISS_PYTHON}" "${SCRIPT_DIR}/manage_component_profiles.py" freeze \
  --profiles "${PROFILE_DIR}" --deployment "${PROFILE_DEPLOYMENT}" \
  --output "${PROFILE_SNAPSHOT}" >/dev/null

cat >"${RUN_DIR}/manifest.json" <<EOF
{
  "schema_version": "ams.shared-weight-calibration-run.v1",
  "local_policy": "${LOCAL_POLICY}",
  "faiss_strategy": "${FAISS_STRATEGY_EFFECTIVE}",
  "faiss_scheduler_type": "${FAISS_SCHEDULER_TYPE_EFFECTIVE}",
  "faiss_eviction_policy": "${FAISS_EVICTION_POLICY_EFFECTIVE}",
  "faiss_cluster_policy_type": "${FAISS_CLUSTER_POLICY_TYPE_EFFECTIVE}",
  "faiss_cross_session_hot_enabled": ${FAISS_ENABLE_CROSS_SESSION_HOT_EFFECTIVE},
  "faiss_session_clustering_enabled": ${FAISS_ENABLE_SESSION_CLUSTERING_EFFECTIVE},
  "faiss_stable_swap_enabled": ${FAISS_STABLE_SWAP_ENABLED_EFFECTIVE},
  "faiss_activation_decay_interval": ${FAISS_ACTIVATION_DECAY_INTERVAL_EFFECTIVE},
  "profile_directory": "${PROFILE_DIR}",
  "profile_snapshot": "${PROFILE_SNAPSHOT}",
  "profile_deployment_fingerprint": "${PROFILE_DEPLOYMENT_FINGERPRINT}",
  "elastic_pool_budget_bytes": ${POOL_BUDGET_BYTES},
  "execution_mem_fraction_static": ${MEM_FRACTION_STATIC},
  "nprobe": ${NPROBE},
  "batch_sizes": "${BATCH_SIZES}",
  "samples_per_batch_size": ${SAMPLES_PER_BATCH_SIZE},
  "allocation_passes": ${ALLOCATION_PASSES},
  "native_component_state_exposed_to_gmm": false
}
EOF

echo "completed: ${RUN_DIR}"
echo "profile seed: ${PROFILE_SNAPSHOT}"
