#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_search_r1.sh
# Unified AE runner for Multi-Component Search-R1 (Llama-3.3-70B TP4 + 80GB IVF
# + Embedder on 4xA800). Corresponds to Paper Fig. 8 (Search-R1 L-70B) & Fig. 10.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

SYSTEM="mosaic"        # mosaic | sglang | ta | vectorliterag | vllm
MODE="burst"        # smoke | burst | online | full
GPU_IDS="${FOUR_GPU_IDS}"
TP_SIZE=4
NUM_REQUESTS=""
CONCURRENCY=""
RPS_LIST_OVERRIDE=""
DRY_RUN=0
RUN_TAG="search-r1-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/main_exp/run_search_r1.sh [options]

Options:
  --system <mosaic|sglang|ta|vectorliterag|vllm>  Target system (default: mosaic)
  --mode <smoke|burst|online|full>             Preset mode (default: burst)
                                                 smoke:  8 tasks, RPS -1
                                                 burst:  500 tasks, RPS -1 (Fig. 8)
                                                 online: 500 tasks, RPS 1 2 4 (Fig. 10)
                                                 full:   500 tasks, RPS -1 1 2 3 4
  --gpus <0,1,2,3>                             Four physical A800 GPU IDs
  --rps-list "<r1 r2 ...>"                     Override RPS list (-1 = burst)
  --num-requests <N>                           Override task count
  --tag <name>                                 Output tag under AE_RESULTS_ROOT/main_exp/search_r1
  --dry-run                                    Print resolved config without launching
  -h, --help                                   Show this help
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
  mosaic|sglang|ta|vectorliterag|vllm) ;;
  *) ae_die "Unsupported --system '${SYSTEM}' (expected: mosaic|sglang|ta|vectorliterag|vllm)" ;;
esac

case "${MODE}" in
  smoke)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-8}"
    CONCURRENCY="${CONCURRENCY:-8}"
    ;;
  burst)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1}"
    NUM_REQUESTS="${NUM_REQUESTS:-500}"
    CONCURRENCY="${CONCURRENCY:-500}"
    ;;
  online)
    RPS_CASES="${RPS_LIST_OVERRIDE:-1 2 4}"
    NUM_REQUESTS="${NUM_REQUESTS:-500}"
    CONCURRENCY="${CONCURRENCY:-500}"
    ;;
  full)
    RPS_CASES="${RPS_LIST_OVERRIDE:--1 1 2 3 4}"
    NUM_REQUESTS="${NUM_REQUESTS:-500}"
    CONCURRENCY="${CONCURRENCY:-500}"
    ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst|online|full)" ;;
esac

OUT_DIR="${AE_RESULTS_ROOT}/main_exp/search_r1/${RUN_TAG}-${SYSTEM}-${MODE}"

ae_require_path "Llama-3.3-70B model" "${LLAMA70B_MODEL}/config.json"
ae_require_path "Embedder model" "${EMBEDDER_MODEL}/config.json"
ae_require_path "Wikipedia IVF index" "${WIKI_INDEX_PATH}"
ae_require_path "Wikipedia corpus" "${WIKI_CORPUS_PATH}"
ae_require_path "Search-R1 replay records" "${SEARCH_R1_RECORDS}"

ae_log "Search-R1 AE run: system=${SYSTEM} mode=${MODE} gpus=${GPU_IDS} rps='${RPS_CASES}' tasks=${NUM_REQUESTS}"
ae_log "Output dir: ${OUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute Search-R1 (${SYSTEM}/${MODE}) -> ${OUT_DIR}"
  exit 0
fi

mkdir -p "${OUT_DIR}"
ae_require_free_port 18000
ae_require_free_port 18033

case "${SYSTEM}" in
  mosaic)
    ae_require_path "Retrieval weight profile snapshot" "${RETRIEVAL_PROFILE_SEED_DIR}/snapshot.json"
    auto_cal="${AUTO_CALIBRATE_WEIGHT_PROFILES:-false}"
    first_gpu="${GPU_IDS%%,*}"
    gpu_model="$(nvidia-smi -i "${first_gpu}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [[ "${gpu_model}" != *A800* || "${GPU_IDS}" != "0,1,2,3" ]]; then
      auto_cal="true"
    fi
    exec env \
      GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
      MODEL_PATH="${LLAMA70B_MODEL}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" \
      CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      POOL_BUDGET_BYTES=39728447488 MEM_FRACTION_STATIC=0.90 \
      INDEX_START_POOL=10GB INDEX_INITIAL_BUDGET_BYTES=9596567552 \
      EMBEDDER_INITIAL_BUDGET_BYTES=1120543744 NPROBE=512 \
      SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
      NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY=16 \
      RPS_CASES="${RPS_CASES}" \
      PROFILE_SEED_DIR="${RETRIEVAL_PROFILE_SEED_DIR}" \
      AUTO_CALIBRATE_WEIGHT_PROFILES="${auto_cal}" \
      SWEEP_ID="${RUN_TAG}-${SYSTEM}-${MODE}" \
      SWEEP_DIR="${OUT_DIR}" \
      bash "${REPO_DIR}/scripts/run_search_r1_llama70b_ours_full_sweep.sh"
    ;;
  sglang|ta|vllm)
    baseline_mode="${SYSTEM}"
    [[ "${SYSTEM}" == "sglang" ]] && baseline_mode="direct"
    [[ "${SYSTEM}" == "ta" ]] && baseline_mode="thunderagent"
    exec env \
      PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
      BASELINE_MODE="${baseline_mode}" \
      GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
      MODEL_PATH="${LLAMA70B_MODEL}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" \
      CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
      SGLANG_PYTHON="${SGLANG_PYTHON}" \
      FAISS_PYTHON="${FAISS_PYTHON}" \
      THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON}" \
      VLLM_PYTHON="${VLLM_PYTHON}" \
      NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY=16 NPROBE=512 \
      RPS_CASES="${RPS_CASES}" \
      SWEEP_ID="${RUN_TAG}-${SYSTEM}-${MODE}" \
      SWEEP_DIR="${OUT_DIR}" \
      bash "${REPO_DIR}/scripts/run_search_r1_llama70b_naive_thunderagent_fullgpu_sweep.sh"
    ;;
  vectorliterag)
    ae_require_path "VectorLiteRAG repo" "${VECTORLITERAG_REPO}"
    if [[ ! -f "${VECTORLITERAG_PART_DIR}/partition_meta.json" ]]; then
      ae_log "Building VectorLiteRAG 4xA800 SLO-aware partition -> ${VECTORLITERAG_PART_DIR}"
      mkdir -p "${VECTORLITERAG_PART_DIR}"
      env \
        CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}:${VECTORLITERAG_REPO}/tools/sr1${PYTHONPATH:+:${PYTHONPATH}}" \
        "${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_REPO}/tools/sr1/vlite_partition.py" \
          --task sr1 \
          --index "${WIKI_INDEX_PATH}" \
          --trace "${SEARCH_R1_RECORDS}" \
          --e5 "${EMBEDDER_MODEL}" \
          --ngpu "${TP_SIZE}" \
          --nprobe 512 \
          --sample_q 4000 \
          --search_slo_ms 400 \
          --exp_batch_size 8 \
          --gpu_index_budget_gb 3 \
          --out "${VECTORLITERAG_PART_DIR}" \
          2>&1 | tee "${VECTORLITERAG_PART_DIR}/build.log"
    fi
    ae_require_path "VectorLiteRAG partition meta" "${VECTORLITERAG_PART_DIR}/partition_meta.json"
    read -r -a rps_arr <<<"${RPS_CASES}"
    for rps in "${rps_arr[@]}"; do
      rps_tag="${rps//./p}"
      case_dir="${OUT_DIR}/rps-${rps}"
      ae_log "Running VectorLiteRAG Search-R1 RPS=${rps} -> ${case_dir}"
      env \
        PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
        VECTORLITERAG_REPO="${VECTORLITERAG_REPO}" \
        VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON}" \
        VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY}" \
        VECTORLITERAG_PART_DIR="${VECTORLITERAG_PART_DIR}" \
        MODEL_PATH="${LLAMA70B_MODEL}" \
        EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
        INDEX_PATH="${WIKI_INDEX_PATH}" \
        SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
        VLLM_PYTHON="${VLLM_PYTHON}" \
        FAISS_PYTHON="${FAISS_PYTHON}" \
        GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
        NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
        RETRIEVAL_CONCURRENCY=16 NPROBE=512 RPS="${rps}" \
        RUN_ID="${RUN_TAG}-vlite-rps${rps_tag}" \
        RUN_DIR="${case_dir}" \
        bash "${REPO_DIR}/scripts/run_search_r1_llama70b_vectorliterag.sh"
    done
    if [[ "${VECTORLITERAG_PART_DIR}" == /dev/shm/* ]]; then
      ae_log "Cleaning temporary /dev/shm VectorLiteRAG partition: ${VECTORLITERAG_PART_DIR}"
      rm -rf "${VECTORLITERAG_PART_DIR}"
    fi
    ;;
esac

ae_log "Search-R1 AE run completed: ${OUT_DIR}"
