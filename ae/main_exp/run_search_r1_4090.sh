#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_search_r1_4090.sh
# Unified AE runner for Multi-Component Search-R1 on 1x RTX 4090 (24 GB):
#   - Mosaic (ours_full): Qwen3-4B (KVCached CMM) + multilingual-e5-large +
#     80 GB IVF index dynamically managed by AMS + GMM inside conserved 4090 pool
#   - Baselines (sglang, ta, vllm): Qwen3-4B on GPU + CPU FAISS retrieval
#     (evaluation.tex Static Configurations: 80 GB IVF exceeds 24 GB 4090 VRAM)
# Corresponds to Paper Fig. 8 (Search-R1 Qwen3-4B) & Fig. 10 (4090 x 1).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ ( "${MOSAIC_PLATFORM:-}" == "rtx4090" || "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)" == *4090* ) && -f "${SCRIPT_DIR}/../env_4090.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/../env_4090.sh"
else
  # shellcheck source=ae/env.sh
  source "${SCRIPT_DIR}/../env.sh"
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached${PYTHONPATH:+:${PYTHONPATH}}"

SYSTEM="mosaic"        # mosaic | ta | sglang | vllm | hedrarag | vectorliterag
MODE="burst"        # smoke | burst | online
GPU_ID="${SINGLE_GPU_ID:-0}"
NUM_REQUESTS=""
CONCURRENCY="${CONCURRENCY:-256}"
RPS_LIST_OVERRIDE=""
RUN_TAG="4090-v1"
DRY_RUN=0
LLM_PORT="${LLM_PORT:-18000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
TA_PORT="${TA_PORT:-18301}"
POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES:-12884901888}"   # 12.00 GiB sealed profile-snapshot
PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-4090-qwen3-4b-v1}"
PROFILE_ROOT="${PROFILE_ROOT:-${REPO_DIR}/results/retrieval_calibration/4090-qwen3-4b-final}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system|--arm) SYSTEM="$2"; shift 2 ;;
    --mode)         MODE="$2"; shift 2 ;;
    --gpu|--gpus)          GPU_ID="$2"; shift 2 ;;
    --rps-list)            RPS_LIST_OVERRIDE="$2"; shift 2 ;;
    --num-requests|--limit) NUM_REQUESTS="$2"; shift 2 ;;
    --concurrency)  CONCURRENCY="$2"; shift 2 ;;
    --tag)          RUN_TAG="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  smoke)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-16}"
    CONCURRENCY=16
    ;;
  burst)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-500}"
    ;;
  online)
    RPS_CASES="${RPS_LIST_OVERRIDE:-0.5 1.5 3}"
    NUM_REQUESTS="${NUM_REQUESTS:-500}"
    ;;
  *) echo "Unsupported --mode '${MODE}'" >&2; exit 2 ;;
esac

AE_RESULTS_ROOT="${AE_RESULTS_ROOT:-${REPO_DIR}/results/ae}"
OUT_DIR="${AE_RESULTS_ROOT}/main_exp/search_r1_4090/${RUN_TAG}-${SYSTEM}-${MODE}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute Search-R1 4090 (${SYSTEM}/${MODE}, gpu=${GPU_ID}, rps='${RPS_CASES}') -> ${OUT_DIR}"
  exit 0
fi
mkdir -p "${OUT_DIR}" /tmp/embedder /tmp/gmm

declare -a OWNED_PIDS=()
declare -a OWNED_PGIDS=()
record_process() {
  local pid="$1" pgid
  pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
  OWNED_PIDS+=("${pid}")
  OWNED_PGIDS+=("${pid}")
  [[ -n "${pgid}" ]] && OWNED_PGIDS+=("${pgid}")
}
stop_services() {
  local i pgid pid
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" ]] || continue
    kill -TERM -- "-${pgid}" "${pgid}" 2>/dev/null || true
  done
  for _ in $(seq 1 50); do
    local alive=0
    for pid in "${OWNED_PIDS[@]}"; do
      kill -0 "${pid}" 2>/dev/null && alive=1
    done
    ((alive == 0)) && break
    sleep 0.2
  done
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" ]] || continue
    kill -KILL -- "-${pgid}" "${pgid}" 2>/dev/null || true
  done
  wait "${OWNED_PIDS[@]}" 2>/dev/null || true
  OWNED_PIDS=()
  OWNED_PGIDS=()
}
trap 'stop_services' EXIT INT TERM HUP

wait_http() {
  local pid="$1" url="$2" label="$3" timeout_s="${4:-1200}" elapsed=0
  while ((elapsed < timeout_s)); do
    kill -0 "${pid}" 2>/dev/null || { echo "${label} exited during startup" >&2; return 1; }
    if curl --noproxy '*' --fail --silent --max-time 3 "${url}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "Timed out waiting for ${label} at ${url}" >&2
  return 1
}

if [[ "${SYSTEM}" == "mosaic" ]]; then
  if [[ ! -f "${PROFILE_ROOT}/profile-snapshot/snapshot.json" ]]; then
    echo "[AE 4090] Calibrating frozen retrieval weight profile -> ${PROFILE_ROOT}"
    rm -rf "${PROFILE_ROOT}"
    env \
      GPU_IDS="${GPU_ID}" TP_SIZE=1 MODEL_PATH="${QWEN3_4B_MODEL}" \
      FAISS_PYTHON="${FAISS_PYTHON}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      NPROBE=512 MEM_FRACTION_STATIC=0.90 \
      POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
      INDEX_START_POOL=6GB \
      INDEX_INITIAL_BUDGET_BYTES=$((6 * 1024 * 1024 * 1024)) \
      EMBEDDER_INITIAL_BUDGET_BYTES=0 \
      PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" \
      BATCH_SIZES=1,4,16 SAMPLES_PER_BATCH_SIZE=6 \
      ALLOCATION_PASSES=3 RUN_DIR="${PROFILE_ROOT}" \
      bash "${REPO_DIR}/scripts/calibrate_retrieval_weight_profiles.sh"
  fi

  read -r -a rps_arr <<<"${RPS_CASES}"
  for rps in "${rps_arr[@]}"; do
    rps_tag="${rps//./p}"
    [[ "${rps}" == "-1" ]] && rps_tag="burst"
    case_dir="${OUT_DIR}/rps-${rps_tag}"
    rm -rf "${case_dir}"
    echo "[AE 4090] Running Search-R1 Mosaic RPS=${rps} -> ${case_dir}"
    env \
      ARM=ours_full WORKLOAD=search-r1 REPLAY_NO_THINKING=1 \
      GPU_IDS="${GPU_ID}" TP_SIZE=1 MODEL_PATH="${QWEN3_4B_MODEL}" \
      LLM_PORT="${LLM_PORT}" RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      SGLANG_PYTHON="${SGLANG_PYTHON}" FAISS_PYTHON="${FAISS_PYTHON}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
      CONTEXT_LENGTH=131072 MEM_FRACTION_STATIC=0.90 \
      POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
      EXECUTION_MINIMUM_UNITS="${EXECUTION_MINIMUM_UNITS:-28}" \
      INDEX_START_POOL=6GB \
      INDEX_INITIAL_BUDGET_BYTES=$((6 * 1024 * 1024 * 1024)) \
      EMBEDDER_INITIAL_BUDGET_BYTES=1119790080 \
      PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" \
      PROFILE_SEED_DIR="${PROFILE_ROOT}/profile-snapshot" \
      NPROBE=512 RETRIEVAL_CONCURRENCY=16 \
      NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" RPS="${rps}" \
      CONTROL_TIMEOUT_SECONDS=14400 TRANSITION_MEAN_SECONDS=1.0 \
      RUN_ID="${RUN_TAG}-mosaic-rps-${rps_tag}" RUN_DIR="${case_dir}" \
      bash "${REPO_DIR}/scripts/run_retrieval_ours_online_gmm.sh"
  done
  exit 0
fi

# Baselines: sglang | ta | vllm (CPU FAISS + GPU LLM), hedrarag (HedraRAG_AE speculative staged retriever + SGLang),
#            vectorliterag (SLO-partitioned hybrid GPU/CPU FAISS + vLLM)
case "${SYSTEM}" in
  sglang|ta|vllm|hedrarag|vectorliterag) ;;
  *) echo "Unsupported --system '${SYSTEM}' (expected: mosaic|sglang|ta|vllm|hedrarag|vectorliterag)" >&2; exit 2 ;;
esac

if [[ "${SYSTEM}" == "hedrarag" ]]; then
  if [[ -z "${HEDRARAG_REPO:-}" || ! -d "${HEDRARAG_REPO}/HedraRAG" ]]; then
    for _cand in \
      "${BASE_4090:-/opt/mosaic-ae}/HedraRAG_AE" \
      "${BASE_4090:-/opt/mosaic-ae}/HedraRAG-baseline" \
      "${BASE_4090:-/opt/mosaic-ae}/baselines/HedraRAG_AE" \
      "${BASE_4090:-/opt/mosaic-ae}/baselines/HedraRAG-baseline" \
      "${REPO_DIR}/../HedraRAG_AE" \
      "${REPO_DIR}/../HedraRAG-baseline"; do
      if [[ -d "${_cand}/HedraRAG" ]]; then
        HEDRARAG_REPO="${_cand}"
        break
      fi
    done
  fi
  HEDRARAG_REPO="${HEDRARAG_REPO:-${REPO_DIR}/../HedraRAG_AE}"
  HEDRARAG_PYTHON="${HEDRARAG_PYTHON:-${FAISS_PYTHON}}"
  HEDRARAG_FAISS_PY="${HEDRARAG_FAISS_PY:-${HEDRARAG_REPO}/faiss/build/faiss/python}"
  if [[ ! -d "${HEDRARAG_REPO}/HedraRAG" || ! -d "${HEDRARAG_FAISS_PY}/faiss" ]]; then
    echo "[AE 4090 ERROR] Built HedraRAG_AE not found at ${HEDRARAG_REPO} (missing HedraRAG/ or faiss/build/faiss/python/faiss/)." >&2
    exit 1
  fi
fi

if [[ "${SYSTEM}" == "vectorliterag" ]]; then
  VECTORLITERAG_REPO="${VECTORLITERAG_REPO:-${REPO_DIR}/../VectorLiteRAG-AE}"
  VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON:-${FAISS_PYTHON}}"
  VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY:-${REPO_DIR}/faiss/build/faiss/python}"
  VECTORLITERAG_PART_DIR="${VECTORLITERAG_PART_DIR:-${REPO_DIR}/results/retrieval_calibration/vectorliterag-search-r1-1x4090-slo400-budget3}"
  if [[ ! -f "${VECTORLITERAG_PART_DIR}/partition_meta.json" ]]; then
    echo "[AE 4090] Building VectorLiteRAG 1x4090 SLO-aware partition -> ${VECTORLITERAG_PART_DIR}"
    mkdir -p "${VECTORLITERAG_PART_DIR}"
    env \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}:${VECTORLITERAG_REPO}/tools/sr1${PYTHONPATH:+:${PYTHONPATH}}" \
      "${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_REPO}/tools/sr1/vlite_partition.py" \
        --task sr1 \
        --index "${WIKI_INDEX_PATH}" \
        --trace "${SEARCH_R1_RECORDS}" \
        --e5 "${EMBEDDER_MODEL}" \
        --ngpu 1 \
        --nprobe 512 \
        --sample_q 4000 \
        --search_slo_ms 400 \
        --exp_batch_size 8 \
        --gpu_index_budget_gb 3.0 \
        --out "${VECTORLITERAG_PART_DIR}" \
        2>&1 | tee "${VECTORLITERAG_PART_DIR}/build.log"
  fi
fi

read -r -a rps_arr <<<"${RPS_CASES}"
for rps in "${rps_arr[@]}"; do
  rps_tag="${rps//./p}"
  [[ "${rps}" == "-1" ]] && rps_tag="burst"
  case_dir="${OUT_DIR}/rps-${rps_tag}"
  rm -rf "${case_dir}"
  mkdir -p "${case_dir}/faiss_logs" "${case_dir}/faiss_trace" "${case_dir}/faiss_obs"

  if [[ "${SYSTEM}" == "hedrarag" ]]; then
    echo "[AE 4090] Starting HedraRAG_AE speculative staged retriever for RPS=${rps} -> ${case_dir}"
    env \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
      PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
      PYTHONPATH="${HEDRARAG_FAISS_PY}:${HEDRARAG_REPO}/HedraRAG${PYTHONPATH:+:${PYTHONPATH}}" \
      setsid "${HEDRARAG_PYTHON}" "${REPO_DIR}/scripts/hedrarag_search_server.py" \
        --hedrarag-repo "${HEDRARAG_REPO}" \
        --index "${WIKI_INDEX_PATH}" --corpus "${WIKI_CORPUS_PATH}" \
        --e5 "${EMBEDDER_MODEL}" --host 127.0.0.1 --port "${RETRIEVAL_PORT}" \
        --nprobe 512 --nprobe-minibatch 64 --spec-total-size 8 \
        --retrieval-batch-size 32 --topk 3 \
        --dispatcher-max-batch 16 --dispatcher-window-ms 5 \
        --gpu-onloading \
        >"${case_dir}/faiss.server.log" 2>&1 &
    FAISS_PID=$!
    record_process "${FAISS_PID}"
    wait_http "${FAISS_PID}" "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "hedrarag-ae" 1800
  elif [[ "${SYSTEM}" == "vectorliterag" ]]; then
    echo "[AE 4090] Starting VectorLiteRAG hybrid GPU/CPU retriever (3GB SLO shard) for RPS=${rps} -> ${case_dir}"
    env \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
      PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
      PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}${PYTHONPATH:+:${PYTHONPATH}}" \
      setsid "${VECTORLITERAG_PYTHON}" "${REPO_DIR}/scripts/vectorliterag_search_server.py" \
        --vectorliterag-repo "${VECTORLITERAG_REPO}" \
        --index "${WIKI_INDEX_PATH}" --part-dir "${VECTORLITERAG_PART_DIR}" \
        --e5 "${EMBEDDER_MODEL}" --host 127.0.0.1 --port "${RETRIEVAL_PORT}" \
        --ngpu 1 --nprobe 512 --topk 3 \
        --search-slo-ms 400 --dispatcher-max-batch 16 --dispatcher-window-ms 5 \
        >"${case_dir}/faiss.server.log" 2>&1 &
    FAISS_PID=$!
    record_process "${FAISS_PID}"
    wait_http "${FAISS_PID}" "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "vectorliterag-faiss" 1800
  else
    echo "[AE 4090] Starting CPU FAISS for system=${SYSTEM} RPS=${rps} -> ${case_dir}"
    env \
      CUDA_VISIBLE_DEVICES="" \
      OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
      PYTHON="${FAISS_PYTHON}" \
      FAISS_SERVER_PORT="${RETRIEVAL_PORT}" \
      FAISS_GPU_ENABLED=false FAISS_EMBEDDING_USE_CPU=true FAISS_RETRIEVAL_USE_FP16=false \
      FAISS_NPROBE=512 FAISS_MAX_BATCH_SIZE=8 \
      FAISS_LOG_DIR="${case_dir}/faiss_logs" \
      FAISS_TRACE_OUTPUT_DIR="${case_dir}/faiss_trace" \
      FAISS_OBS_OUTPUT_DIR="${case_dir}/faiss_obs" \
      FAISS_PLACEMENT=none FAISS_MISS_POLICY="" FAISS_EVICTION_POLICY=none \
      FAISS_INDEX_PATH="${WIKI_INDEX_PATH}" \
      FAISS_CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      FAISS_MODEL_PATH="${EMBEDDER_MODEL}" \
      setsid bash "${REPO_DIR}/scripts/launch_faiss.sh" \
        --no-gpu --strategy naive --embedding-cpu --no-fp16 \
        --port "${RETRIEVAL_PORT}" --nprobe 512 --max-batch-size 8 \
        >"${case_dir}/faiss.server.log" 2>&1 &
    FAISS_PID=$!
    record_process "${FAISS_PID}"
    wait_http "${FAISS_PID}" "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "cpu-faiss" 1800
  fi

  LLM_ENGINE="sglang"
  LLM_PROXY="none"
  SGL_MEM_FRAC="0.85"
  [[ "${SYSTEM}" == "hedrarag" ]] && SGL_MEM_FRAC="0.55"
  VLLM_MEM_UTIL="0.85"
  VLLM_EXTRA_ARGS=()
  if [[ "${SYSTEM}" == "vectorliterag" ]]; then
    VLLM_MEM_UTIL="0.68"
    VLLM_EXTRA_ARGS=(--enforce-eager)
  fi

  if [[ "${SYSTEM}" == "sglang" || "${SYSTEM}" == "ta" || "${SYSTEM}" == "hedrarag" ]]; then
    # Multi-component experiments do NOT enable HiCache (per paper Experimental Setup).
    env -u ENABLE_KVCACHED -u KVCACHED_AUTOPATCH -u KVCACHED_PATCH_FEATURES -u KVCACHED_PATCH_FEATURES_EXTRA -u SGLANG_SESSION_ENABLE \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
      setsid "${SGLANG_PYTHON}" -m sglang.launch_server \
        --model "${QWEN3_4B_MODEL}" --trust-remote-code \
        --host 127.0.0.1 --port "${LLM_PORT}" --tp 1 \
        --mem-fraction-static "${SGL_MEM_FRAC}" --context-length 32768 \
        --enable-cache-report --enable-metrics \
        >"${case_dir}/sglang.server.log" 2>&1 &
    SGL_PID=$!
    record_process "${SGL_PID}"
    wait_http "${SGL_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" "sglang-models" 600
    wait_http "${SGL_PID}" "http://127.0.0.1:${LLM_PORT}/health" "sglang-health" 600
    wait_http "${SGL_PID}" "http://127.0.0.1:${LLM_PORT}/get_server_info" "sglang-info" 600

    if [[ "${SYSTEM}" == "ta" ]]; then
      LLM_PROXY="thunderagent"
      mkdir -p "${case_dir}/ta_profile"
      env \
        CUDA_VISIBLE_DEVICES="" \
        setsid "${THUNDERAGENT_PYTHON}" -m ThunderAgent \
          --host 127.0.0.1 --port "${TA_PORT}" \
          --backend-type sglang --backends "http://127.0.0.1:${LLM_PORT}" \
          --router tr --profile --profile-dir "${case_dir}/ta_profile" --metrics \
          >"${case_dir}/thunderagent.log" 2>&1 &
      TA_PID=$!
      record_process "${TA_PID}"
      wait_http "${TA_PID}" "http://127.0.0.1:${TA_PORT}/health" "thunderagent" 180
    fi
  elif [[ "${SYSTEM}" == "vllm" || "${SYSTEM}" == "vectorliterag" ]]; then
    LLM_ENGINE="vllm"
    env \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_SERVER_DEV_MODE=1 PYTHONNOUSERSITE=1 \
      setsid "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server \
        --model "${QWEN3_4B_MODEL}" --served-model-name "${QWEN3_4B_MODEL}" \
        --host 127.0.0.1 --port "${LLM_PORT}" --tensor-parallel-size 1 \
        --gpu-memory-utilization "${VLLM_MEM_UTIL}" --max-model-len 32768 --max-num-batched-tokens 8192 \
        --enable-prefix-caching --enable-prompt-tokens-details --disable-log-stats \
        --structured-outputs-config '{"backend":"xgrammar"}' \
        --attention-backend FLASHINFER --disable-hybrid-kv-cache-manager \
        "${VLLM_EXTRA_ARGS[@]}" \
        >"${case_dir}/vllm.server.log" 2>&1 &
    VLLM_PID=$!
    record_process "${VLLM_PID}"
    wait_http "${VLLM_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" "vllm" 600
  fi

  echo "[AE 4090] Replaying Search-R1 system=${SYSTEM} RPS=${rps} tasks=${NUM_REQUESTS}..."
  (
    cd "${REPO_DIR}/agent_playground/Search-R1/scripts/inference_test"
    env \
      PYTHON="${FAISS_PYTHON}" \
      MODEL="${QWEN3_4B_MODEL}" \
      REPLAY_RECORDS="${SEARCH_R1_RECORDS}" \
      REPLAY_NO_THINKING=1 REPLAY_STOP_ON_MISMATCH=0 REPLAY_CONSTRAINT=ebnf \
      SGLANG_SESSION_ENABLE=0 \
      LLM_ENGINE="${LLM_ENGINE}" LLM_PROXY="${LLM_PROXY}" \
      LLM_PORT="${LLM_PORT}" THUNDERAGENT_PORT="${TA_PORT}" RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      RPS="${rps}" CONCURRENCY="${CONCURRENCY}" RETRIEVAL_CONCURRENCY=16 \
      NUM_REQUESTS="${NUM_REQUESTS}" \
      OUTPUT_DIR="${case_dir}/workload" \
      FLUSH_CACHE_BEFORE_RUN=0 \
      bash ./run_test.sh
  ) >"${case_dir}/workload.log" 2>&1

  if [[ -d "${case_dir}/workload_no_thinking" && ! -e "${case_dir}/workload" ]]; then
    ln -s workload_no_thinking "${case_dir}/workload"
  fi
  stop_services
done
