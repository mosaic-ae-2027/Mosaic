#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_deep_research.sh
# Unified AE runner for Multi-Component Deep Research / BrowseComp-Plus
# (Llama-3.3-70B TP4 ctx=131072 + 80GB IVF + Embedder on 4xA800).
# Corresponds to Paper Fig. 8 (Deep Research L-70B) & Fig. 10.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

SYSTEM="mosaic"        # mosaic | sglang | ta | vectorliterag
MODE="burst"        # smoke | burst | online | full
GPU_IDS="${FOUR_GPU_IDS}"
TP_SIZE=4
LLM_PORT="${LLM_PORT:-18000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
THUNDERAGENT_PORT="${THUNDERAGENT_PORT:-18301}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
NUM_REQUESTS=""
CONCURRENCY=""
RPS_LIST_OVERRIDE=""
DRY_RUN=0
RUN_TAG="deep-research-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/main_exp/run_deep_research.sh [options]

Options:
  --system <mosaic|sglang|ta|vectorliterag>  Target system (default: mosaic)
  --mode <smoke|burst|online|full>  Preset mode (default: burst)
                                      smoke:  4 tasks, RPS -1
                                      burst:  41 tasks, RPS -1 (Fig. 8, 2.43x)
                                      online: 41 tasks, RPS 0.005 0.01 (Fig. 10)
                                      full:   41 tasks, RPS -1 0.002 0.005 0.008 0.01
  --gpus <0,1,2,3>                  Four physical A800 GPU IDs
  --rps-list "<r1 r2 ...>"          Override RPS list (-1 = burst)
  --num-requests <N>                Override task count
  --tag <name>                      Output tag under AE_RESULTS_ROOT/main_exp/deep_research
  --dry-run                         Print resolved config without launching
  -h, --help                        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system)          SYSTEM="$2"; shift 2 ;;
    --mode)         MODE="$2"; shift 2 ;;
    --gpus|--gpu)         GPU_IDS="$2"; shift 2 ;;
    --rps-list)           RPS_LIST_OVERRIDE="$2"; shift 2 ;;
    --num-requests|--limit) NUM_REQUESTS="$2"; shift 2 ;;
    --tag)          RUN_TAG="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              ae_die "Unknown option: $1" ;;
  esac
done

case "${SYSTEM}" in
  mosaic|sglang|ta|vectorliterag) ;;
  *) ae_die "Unsupported --system '${SYSTEM}' (expected: mosaic|sglang|ta|vectorliterag)" ;;
esac

case "${MODE}" in
  smoke)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-4}"
    CONCURRENCY="${CONCURRENCY:-4}"
    ;;
  burst)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-41}"
    CONCURRENCY="${CONCURRENCY:-41}"
    ;;
  online)
    RPS_CASES="${RPS_LIST_OVERRIDE:-0.005 0.01}"
    NUM_REQUESTS="${NUM_REQUESTS:-41}"
    CONCURRENCY="${CONCURRENCY:-41}"
    ;;
  full)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1 0.002 0.005 0.008 0.01}"
    NUM_REQUESTS="${NUM_REQUESTS:-41}"
    CONCURRENCY="${CONCURRENCY:-41}"
    ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst|online|full)" ;;
esac

OUT_DIR="${AE_RESULTS_ROOT}/main_exp/deep_research/${RUN_TAG}-${SYSTEM}-${MODE}"

ae_require_path "Llama-3.3-70B model" "${LLAMA70B_MODEL}/config.json"
ae_require_path "Embedder model" "${EMBEDDER_MODEL}/config.json"
ae_require_path "Wikipedia IVF index" "${WIKI_INDEX_PATH}"
ae_require_path "Wikipedia corpus" "${WIKI_CORPUS_PATH}"
ae_require_path "Deep Research replay records" "${BROWSECOMP_RECORDS}"

ae_log "Deep Research AE run: system=${SYSTEM} mode=${MODE} gpus=${GPU_IDS} rps='${RPS_CASES}' tasks=${NUM_REQUESTS}"
ae_log "Output dir: ${OUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute Deep Research (${SYSTEM}/${MODE}) -> ${OUT_DIR}"
  exit 0
fi

mkdir -p "${OUT_DIR}"
read -r -a RPS_ARR <<<"${RPS_CASES}"

# ── Mosaic system: fresh stack per RPS via run_retrieval_ours_online_gmm.sh ─────
if [[ "${SYSTEM}" == "mosaic" ]]; then
  ae_require_path "Retrieval weight profile snapshot" "${RETRIEVAL_PROFILE_SEED_DIR}/snapshot.json"
  auto_cal="${AUTO_CALIBRATE_WEIGHT_PROFILES:-false}"
  first_gpu="${GPU_IDS%%,*}"
  gpu_model="$(nvidia-smi -i "${first_gpu}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [[ "${gpu_model}" != *A800* || "${GPU_IDS}" != "0,1,2,3" ]]; then
    auto_cal="true"
  fi
  for rps in "${RPS_ARR[@]}"; do
    rps_tag="${rps}"
    [[ "${rps}" == "-1" ]] && rps_tag="inf"
    case_dir="${OUT_DIR}/rps-${rps_tag}"
    ae_require_free_port "${LLM_PORT}"
    ae_require_free_port "${RETRIEVAL_PORT}"
    ae_log "Running Deep Research Mosaic RPS=${rps} -> ${case_dir}"
    env \
      ARM=ours_full WORKLOAD=browsecomp-plus \
      GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
      LLM_PORT="${LLM_PORT}" RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      MODEL_PATH="${LLAMA70B_MODEL}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" \
      CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      CONTEXT_LENGTH="${CONTEXT_LENGTH}" \
      POOL_BUDGET_BYTES=39728447488 MEM_FRACTION_STATIC=0.90 \
      INDEX_START_POOL=10GB INDEX_INITIAL_BUDGET_BYTES=9596567552 \
      EMBEDDER_INITIAL_BUDGET_BYTES=1120543744 NPROBE=512 \
      BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS}" \
      NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY=16 \
      BROWSECOMP_MAX_TURNS=0 BROWSECOMP_REQUEST_TIMEOUT_SECONDS=7200 \
      CONTROL_TIMEOUT_SECONDS=43200 RPS="${rps}" \
      PROFILE_SEED_DIR="${RETRIEVAL_PROFILE_SEED_DIR}" \
      AUTO_CALIBRATE_WEIGHT_PROFILES="${auto_cal}" \
      RUN_DIR="${case_dir}" \
      bash "${REPO_DIR}/scripts/run_retrieval_ours_online_gmm.sh"
  done
  ae_log "Deep Research Mosaic AE run completed: ${OUT_DIR}"
  exit 0
fi

# ── Baseline systems (sglang | ta | vectorliterag) ──────────────────────────────
declare -a OWNED_PGIDS=()
stop_case_services() {
  if ((${#OWNED_PGIDS[@]} > 0)); then
    ae_stop_pgids "${OWNED_PGIDS[@]}"
    OWNED_PGIDS=()
  fi
}
trap 'rc=$?; trap - EXIT INT TERM; stop_case_services; exit "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for rps in "${RPS_ARR[@]}"; do
  rps_tag="${rps}"
  [[ "${rps}" == "-1" ]] && rps_tag="inf"
  case_dir="${OUT_DIR}/rps-${rps_tag}"
  mkdir -p "${case_dir}"
  ae_require_free_port "${LLM_PORT}"
  ae_require_free_port "${RETRIEVAL_PORT}"
  [[ "${SYSTEM}" == "ta" ]] && ae_require_free_port "${THUNDERAGENT_PORT}"

  llm_target_port="${LLM_PORT}"
  declare -a replay_extra_args=()

  if [[ "${SYSTEM}" == "vectorliterag" ]]; then
    ae_require_path "VectorLiteRAG repo" "${VECTORLITERAG_REPO}"
    if [[ ! -f "${VECTORLITERAG_DR_PART_DIR}/partition_meta.json" ]]; then
      ae_log "Building VectorLiteRAG 4xA800 Deep Research SLO-aware partition -> ${VECTORLITERAG_DR_PART_DIR}"
      mkdir -p "${VECTORLITERAG_DR_PART_DIR}"
      env \
        CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}:${VECTORLITERAG_REPO}/tools/sr1${PYTHONPATH:+:${PYTHONPATH}}" \
        "${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_REPO}/tools/sr1/vlite_partition.py" \
          --task dr \
          --index "${WIKI_INDEX_PATH}" \
          --trace "${BROWSECOMP_RECORDS}" \
          --e5 "${EMBEDDER_MODEL}" \
          --ngpu "${TP_SIZE}" \
          --nprobe 512 \
          --sample_q 4000 \
          --search_slo_ms 400 \
          --exp_batch_size 8 \
          --gpu_index_budget_gb 12 \
          --out "${VECTORLITERAG_DR_PART_DIR}" \
          2>&1 | tee "${VECTORLITERAG_DR_PART_DIR}/build.log"
    fi
    ae_require_path "VectorLiteRAG DR partition dir" "${VECTORLITERAG_DR_PART_DIR}"
    ae_log "Starting VectorLiteRAG retrieval server for Deep Research (RPS=${rps})"
    setsid env \
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      MKL_THREADING_LAYER=GNU \
      PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
      PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}${PYTHONPATH:+:${PYTHONPATH}}" \
      "${VECTORLITERAG_PYTHON}" "${REPO_DIR}/scripts/vectorliterag_search_server.py" \
        --vectorliterag-repo "${VECTORLITERAG_REPO}" \
        --index "${WIKI_INDEX_PATH}" --part-dir "${VECTORLITERAG_DR_PART_DIR}" \
        --e5 "${EMBEDDER_MODEL}" --host 127.0.0.1 --port "${RETRIEVAL_PORT}" \
        --ngpu "${TP_SIZE}" --nprobe 512 --topk 5 \
        --search-slo-ms 400 --dispatcher-max-batch 16 --dispatcher-window-ms 5 \
        >"${case_dir}/retrieval.server.log" 2>&1 &
    retr_pid=$!
    OWNED_PGIDS+=("${retr_pid}")
    ae_wait_http "${retr_pid}" "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "vectorliterag-retrieval" 1800

    ae_log "Starting vLLM Llama-3.3-70B TP4 (ctx=${CONTEXT_LENGTH}) for VectorLiteRAG on port ${LLM_PORT}"
    setsid env \
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
      VLLM_SERVER_DEV_MODE=1 PYTHONNOUSERSITE=1 \
      "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server \
        --model "${LLAMA70B_MODEL}" --served-model-name "${LLAMA70B_MODEL}" \
        --host 127.0.0.1 --port "${LLM_PORT}" \
        --tensor-parallel-size "${TP_SIZE}" \
        --gpu-memory-utilization 0.66 \
        --max-model-len "${CONTEXT_LENGTH}" \
        --max-num-batched-tokens 8192 \
        --enable-prefix-caching --enable-prompt-tokens-details --disable-log-stats \
        --structured-outputs-config '{"backend":"xgrammar"}' \
        --attention-backend FLASHINFER \
        --disable-hybrid-kv-cache-manager --enforce-eager \
        >"${case_dir}/vllm.server.log" 2>&1 &
    vllm_pid=$!
    OWNED_PGIDS+=("${vllm_pid}")
    ae_wait_http "${vllm_pid}" "http://127.0.0.1:${LLM_PORT}/v1/models" "vllm-70b" 1200
    replay_extra_args+=(--constrain off --no-tools)
  else
    ae_log "Starting matched full-GPU retrieval stack for Deep Research (${SYSTEM}, RPS=${rps})"
    setsid env \
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      PYTHON="${FAISS_PYTHON}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      EMBEDDER_DEVICE=cuda:0 \
      EMBEDDER_DEVICES="cuda:0,cuda:1,cuda:2,cuda:3" \
      EMBEDDER_USE_FP16=1 \
      EMBEDDER_OFFLOAD=0 EMBEDDER_OFFLOAD_SHM=0 \
      AMS_WEIGHT_TRACKING_ENABLE=0 \
      FAISS_MODEL_PATH="${EMBEDDER_MODEL}" \
      FAISS_GPU_DEVICES="${GPU_IDS}" \
      FAISS_STABLE_SWAP_ENABLED=false \
      FAISS_ENABLE_CROSS_SESSION_HOT=false \
      FAISS_ENABLE_SESSION_CLUSTERING=false \
      bash "${REPO_DIR}/scripts/launch_faiss_embedder_split.sh" \
        --gpu --strategy naive --scheduler fifo \
        --port "${RETRIEVAL_PORT}" --gpu-devices "${GPU_IDS}" \
        --gpu-pool-size 21GB --gpu-temp-memory 512MB \
        --index-path "${WIKI_INDEX_PATH}" --corpus-path "${WIKI_CORPUS_PATH}" \
        --model-path "${EMBEDDER_MODEL}" \
        --nprobe 512 --topk 5 --max-batch-size 16 \
        --placement largest --miss-policy cpu_offload --eviction-policy none \
        >"${case_dir}/retrieval.server.log" 2>&1 &
    retr_pid=$!
    OWNED_PGIDS+=("${retr_pid}")
    ae_wait_http "${retr_pid}" "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "retrieval" 1200

    ae_log "Starting SGLang Llama-3.3-70B TP4 (ctx=${CONTEXT_LENGTH}) on port ${LLM_PORT}"
    setsid env -u ENABLE_KVCACHED -u KVCACHED_AUTOPATCH \
      -u KVCACHED_PATCH_FEATURES -u KVCACHED_PATCH_FEATURES_EXTRA \
      -u SGLANG_SESSION_ENABLE \
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
      "${SGLANG_PYTHON}" -m sglang.launch_server \
        --model "${LLAMA70B_MODEL}" --trust-remote-code \
        --host 127.0.0.1 --port "${LLM_PORT}" --tp "${TP_SIZE}" \
        --mem-fraction-static 0.90 --context-length "${CONTEXT_LENGTH}" \
        --enable-cache-report --enable-metrics --skip-server-warmup \
        >"${case_dir}/sglang.server.log" 2>&1 &
    sgl_pid=$!
    OWNED_PGIDS+=("${sgl_pid}")
    ae_wait_http "${sgl_pid}" "http://127.0.0.1:${LLM_PORT}/v1/models" "sglang-models" 1200
    ae_wait_http "${sgl_pid}" "http://127.0.0.1:${LLM_PORT}/health" "sglang-health" 600

    if [[ "${SYSTEM}" == "ta" ]]; then
      ae_log "Starting ThunderAgent proxy on port ${THUNDERAGENT_PORT}"
      setsid env \
        PATH="$(dirname "${THUNDERAGENT_PYTHON}"):/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
        LLM_ENGINE=sglang LLM_PORT="${LLM_PORT}" \
        THUNDERAGENT_PORT="${THUNDERAGENT_PORT}" \
        THUNDERAGENT_HOST=127.0.0.1 THUNDERAGENT_ROUTER=tr \
        THUNDERAGENT_METRICS=1 \
        THUNDERAGENT_PROFILE_DIR="${case_dir}/thunderagent-profile" \
        bash "${REPO_DIR}/scripts/start_thunderagent.sh" \
          >"${case_dir}/thunderagent.log" 2>&1 &
      ta_pid=$!
      OWNED_PGIDS+=("${ta_pid}")
      ae_wait_http "${ta_pid}" "http://127.0.0.1:${THUNDERAGENT_PORT}/health" "thunderagent" 300
      llm_target_port="${THUNDERAGENT_PORT}"
      replay_extra_args+=(--thunderagent-program-id)
    fi
  fi

  ae_log "Replaying Deep Research (${NUM_REQUESTS} tasks, RPS=${rps}) -> ${case_dir}/workload"
  "${FAISS_PYTHON}" \
    "${REPO_DIR}/agent_playground/BrowseComp-Plus/trace/replay_agent_trace.py" \
    --records "${BROWSECOMP_RECORDS}" \
    --llm-url "http://127.0.0.1:${llm_target_port}/v1/chat/completions" \
    --faiss-url "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/batch_search" \
    --model "${LLAMA70B_MODEL}" \
    --concurrency "${CONCURRENCY}" --rps "${rps}" \
    --retrieval-concurrency 16 \
    --limit "${NUM_REQUESTS}" --max-turns 0 --timeout 7200 \
    "${replay_extra_args[@]}" \
    --output "${case_dir}/workload" \
    >"${case_dir}/workload.log" 2>&1

  stop_case_services
  ae_log "Completed Deep Research (${SYSTEM}, RPS=${rps}): ${case_dir}/workload/summary.json"
done

if [[ "${SYSTEM}" == "vectorliterag" && "${VECTORLITERAG_DR_PART_DIR}" == /dev/shm/* ]]; then
  ae_log "Cleaning temporary /dev/shm VectorLiteRAG DR partition: ${VECTORLITERAG_DR_PART_DIR}"
  rm -rf "${VECTORLITERAG_DR_PART_DIR}"
fi

ae_log "Deep Research AE run completed: ${OUT_DIR}"
