#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_bfcl.sh
# Unified AE runner for Single-Component BFCL (multi_turn_long_context,
# Qwen3-32B TP=2 on 2xA800 with 80GB/rank CPU KV offloading).
# Corresponds to Paper Fig. 9 (BFCL), Fig. 12 (BFCL), and Fig. 13 (BFCL).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

SYSTEM="mosaic"        # mosaic | sglang | ta | vllm
MODE="burst"        # smoke | burst | online | full
MODEL_PRESET="qwen32b"  # qwen4b | qwen32b | llama70b
GPU_ID=""
TP_SIZE=""
MODEL_PATH=""
BFCL_MODEL_NAME=""
PRESET_EXPLICIT=0
TEST_CATEGORY="multi_turn_long_context"
SGL_PORT="${SGL_PORT:-8000}"
TA_PORT="${TA_PORT:-8301}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
HICACHE_SIZE="${HICACHE_SIZE:-80}"
RPS_LIST_OVERRIDE=""
LIMIT_OVERRIDE=""
DRY_RUN=0
RUN_TAG="bfcl-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/main_exp/run_bfcl.sh [options]

Options:
  --system <mosaic|sglang|ta|vllm>     Target system (default: mosaic)
  --mode <smoke|burst|online|full>  Preset mode (default: burst)
                                      smoke:  4 tasks burst (--run-ids)
                                      burst:  RPS inf (Fig. 9)
                                      online: RPS 0.1 0.2 0.3 (Fig. 12 & Fig. 13)
                                      full:   RPS inf 0.05 0.1 0.15 0.2 0.25 0.3
  --model-preset <qwen4b|qwen32b|llama70b>
                                    Model/GPU preset (default: qwen32b -> 2xA800 TP2; qwen4b -> 1x4090 TP1; llama70b -> 4xA800 TP4)
  --gpu <ids>                       Physical GPU ID(s) (default: TWO_GPU_IDS or FOUR_GPU_IDS)
  --tp <N>                          Tensor parallel size (default: 2 for qwen32b, 4 for llama70b)
  --model <path>                    Local model path
  --bfcl-model <name>               BFCL model ID (default: Qwen/Qwen3-32B-FC or meta-llama/Llama-3.3-70B-Instruct-FC)
  --rps-list "<r1 r2 ...>"          Override RPS list (use 'inf' for burst)
  --tag <name>                      Output tag under AE_RESULTS_ROOT/main_exp/bfcl[_llama70b]
  --dry-run                         Print resolved config without launching
  -h, --help                        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system)          SYSTEM="$2"; shift 2 ;;
    --mode)         MODE="$2"; shift 2 ;;
    --model-preset) MODEL_PRESET="$2"; PRESET_EXPLICIT=1; shift 2 ;;
    --gpu|--gpus)   GPU_ID="$2"; shift 2 ;;
    --tp)           TP_SIZE="$2"; shift 2 ;;
    --model)        MODEL_PATH="$2"; shift 2 ;;
    --bfcl-model)   BFCL_MODEL_NAME="$2"; shift 2 ;;
    --rps-list)     RPS_LIST_OVERRIDE="$2"; shift 2 ;;
    --num-requests|--limit) LIMIT_OVERRIDE="$2"; shift 2 ;;
    --tag)          RUN_TAG="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              ae_die "Unknown option: $1" ;;
  esac
done

if [[ "${PRESET_EXPLICIT}" == "0" ]]; then
  if [[ "${MODEL_PATH,,}" == *llama*70b* || "${BFCL_MODEL_NAME,,}" == *llama*70b* ]]; then
    MODEL_PRESET="llama70b"
  elif [[ "${MODEL_PATH,,}" == *qwen3-4b* || "${BFCL_MODEL_NAME,,}" == *qwen3-4b* ]]; then
    MODEL_PRESET="qwen4b"
  fi
fi

case "${MODEL_PRESET}" in
  qwen4b)
    MODEL_PATH="${MODEL_PATH:-${QWEN3_4B_MODEL}}"
    BFCL_MODEL_NAME="${BFCL_MODEL_NAME:-Qwen/Qwen3-4B-FC}"
    TP_SIZE="${TP_SIZE:-1}"
    GPU_ID="${GPU_ID:-${SINGLE_GPU_ID}}"
    WORKLOAD_SUBDIR="bfcl_qwen4b"
    ;;
  qwen32b)
    MODEL_PATH="${MODEL_PATH:-${QWEN3_32B_MODEL}}"
    BFCL_MODEL_NAME="${BFCL_MODEL_NAME:-Qwen/Qwen3-32B-FC}"
    TP_SIZE="${TP_SIZE:-2}"
    GPU_ID="${GPU_ID:-${TWO_GPU_IDS}}"
    WORKLOAD_SUBDIR="bfcl"
    ;;
  llama70b)
    MODEL_PATH="${MODEL_PATH:-${LLAMA70B_MODEL}}"
    BFCL_MODEL_NAME="${BFCL_MODEL_NAME:-meta-llama/Llama-3.3-70B-Instruct-FC}"
    TP_SIZE="${TP_SIZE:-4}"
    GPU_ID="${GPU_ID:-${FOUR_GPU_IDS}}"
    WORKLOAD_SUBDIR="bfcl_llama70b"
    ;;
  *)
    ae_die "Unsupported --model-preset '${MODEL_PRESET}' (expected: qwen4b|qwen32b|llama70b)"
    ;;
esac

case "${SYSTEM}" in
  mosaic|sglang|ta|vllm) ;;
  *) ae_die "Unsupported --system '${SYSTEM}' (expected: mosaic|sglang|ta|vllm)" ;;
esac

case "${MODE}" in
  smoke)  RPS_LIST="${RPS_LIST_OVERRIDE:-inf}"; SMOKE_LIMIT="${LIMIT_OVERRIDE:-4}" ;;
  burst)  RPS_LIST="${RPS_LIST_OVERRIDE:-inf}"; SMOKE_LIMIT="${LIMIT_OVERRIDE:-}" ;;
  online) RPS_LIST="${RPS_LIST_OVERRIDE:-0.1 0.2 0.3}"; SMOKE_LIMIT="${LIMIT_OVERRIDE:-}" ;;
  full)   RPS_LIST="${RPS_LIST_OVERRIDE:-inf 0.05 0.1 0.15 0.2 0.25 0.3}"; SMOKE_LIMIT="${LIMIT_OVERRIDE:-}" ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst|online|full)" ;;
esac

OUT_DIR="${AE_RESULTS_ROOT}/main_exp/${WORKLOAD_SUBDIR}/${RUN_TAG}-${SYSTEM}-${MODE}"
BFCL_DIR="${REPO_DIR}/agent_playground/gorilla/berkeley-function-call-leaderboard"

ae_require_path "Model config" "${MODEL_PATH}/config.json"
ae_require_path "BFCL replay records" "${BFCL_REPLAY_RECORDS}"
ae_require_path "BFCL CLI" "${BFCL_BIN}"

ae_log "BFCL AE run: system=${SYSTEM} mode=${MODE} gpu=${GPU_ID} tp=${TP_SIZE} model=${MODEL_PATH} rps='${RPS_LIST}'"
ae_log "Output dir: ${OUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute BFCL (${SYSTEM}/${MODE}) -> ${OUT_DIR}"
  exit 0
fi

mkdir -p "${OUT_DIR}"
ae_require_free_port "${SGL_PORT}"
[[ "${SYSTEM}" == "ta" ]] && ae_require_free_port "${TA_PORT}"

declare -a OWNED_PGIDS=()
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if ((${#OWNED_PGIDS[@]} > 0)); then
    ae_log "Stopping BFCL servers (pgids: ${OWNED_PGIDS[*]})"
    ae_stop_pgids "${OWNED_PGIDS[@]}"
  fi
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

BFCL_BACKEND="sglang"
FLUSH_ENDPOINT="/flush_cache"

if [[ "${SYSTEM}" == "mosaic" ]]; then
  ae_log "Starting Mosaic single-component SGLang server on GPU(s) ${GPU_ID} (TP=${TP_SIZE}), port ${SGL_PORT} (HiCache=${HICACHE_SIZE}GB/rank)"
  setsid env -u SGL_PORT -u SGLANG_PORT \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    PYTHON="${SGLANG_PYTHON}" \
    USE_HICACHE=1 HICACHE_SIZE="${HICACHE_SIZE}" \
    CONTEXT_LENGTH="${CONTEXT_LENGTH}" \
    PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached${PYTHONPATH:+:${PYTHONPATH}}" \
    bash "${REPO_DIR}/scripts/start_sglang_server_agent_single.sh" \
      --model "${MODEL_PATH}" --port "${SGL_PORT}" --tp "${TP_SIZE}" \
      >"${OUT_DIR}/sglang_mosaic.log" 2>&1 &
  sgl_pid=$!
  OWNED_PGIDS+=("${sgl_pid}")
  ae_wait_sglang_ready "${sgl_pid}" "${SGL_PORT}" "sglang-mosaic" 900
elif [[ "${SYSTEM}" == "vllm" ]]; then
  BFCL_BACKEND="vllm"
  FLUSH_ENDPOINT="/reset_prefix_cache"
  ae_require_path "vLLM+LMCache Python" "${VLLM_LMCACHE_PYTHON}"
  total_lmcache_gb=$((HICACHE_SIZE * TP_SIZE))
  ae_log "Starting vLLM+LMCache server on GPU(s) ${GPU_ID} (TP=${TP_SIZE}), port ${SGL_PORT} (LMCache=${total_lmcache_gb}GB)"
  declare -a VLLM_ROPE_ARGS=()
  if [[ "${MODEL_PATH,,}" == *qwen3* ]]; then
    hf_overrides='{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":3.2,"original_max_position_embeddings":40960}}'
    VLLM_ROPE_ARGS=(--hf-overrides "${hf_overrides}")
  fi
  mkdir -p /tmp/ae_lmcache
  TMPDIR="/tmp/ae_lmcache" \
  CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_SERVER_DEV_MODE=1 \
  LMCACHE_LOG_LEVEL=WARNING LMCACHE_MAX_LOCAL_CPU_SIZE="${HICACHE_SIZE}" \
  PYTHONNOUSERSITE=1 \
    setsid "${VLLM_LMCACHE_PYTHON}" -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" --served-model-name "${MODEL_PATH}" \
      --host 127.0.0.1 --port "${SGL_PORT}" --tensor-parallel-size "${TP_SIZE}" \
      --gpu-memory-utilization 0.85 \
      --max-model-len "${CONTEXT_LENGTH}" \
      "${VLLM_ROPE_ARGS[@]}" \
      --structured-outputs-config '{"backend": "xgrammar"}' \
      --enable-prompt-tokens-details --enable-prefix-caching --disable-log-stats \
      --kv-offloading-backend lmcache --kv-offloading-size "${total_lmcache_gb}" \
      --disable-hybrid-kv-cache-manager --attention-backend FLASHINFER \
      >"${OUT_DIR}/vllm_lmcache.log" 2>&1 &
  sgl_pid=$!
  OWNED_PGIDS+=("${sgl_pid}")
  ae_wait_http "${sgl_pid}" "http://127.0.0.1:${SGL_PORT}/v1/models" "vllm-lmcache" 900
else
  ae_log "Starting SGLang server on GPU(s) ${GPU_ID} (TP=${TP_SIZE}), port ${SGL_PORT} (HiCache=${HICACHE_SIZE}GB/rank)"
  setsid env -u SGL_PORT -u SGLANG_PORT -u ENABLE_KVCACHED -u KVCACHED_AUTOPATCH \
    -u KVCACHED_PATCH_FEATURES -u KVCACHED_PATCH_FEATURES_EXTRA \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    "${SGLANG_PYTHON}" -m sglang.launch_server \
      --model "${MODEL_PATH}" --trust-remote-code \
      --port "${SGL_PORT}" --tp "${TP_SIZE}" \
      --enable-cache-report --enable-metrics --skip-server-warmup \
      --context-length "${CONTEXT_LENGTH}" \
      --enable-hierarchical-cache --hicache-size "${HICACHE_SIZE}" \
      >"${OUT_DIR}/sglang_naive.log" 2>&1 &
  sgl_pid=$!
  OWNED_PGIDS+=("${sgl_pid}")
  ae_wait_sglang_ready "${sgl_pid}" "${SGL_PORT}" "sglang-${SYSTEM}" 900
fi

declare -a TA_FLAGS=()
if [[ "${SYSTEM}" == "ta" ]]; then
  ae_log "Starting ThunderAgent proxy on port ${TA_PORT} -> SGLang ${SGL_PORT}"
  env \
    PATH="$(dirname "${THUNDERAGENT_PYTHON}"):/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    LLM_ENGINE=sglang LLM_PORT="${SGL_PORT}" \
    THUNDERAGENT_PORT="${TA_PORT}" \
    THUNDERAGENT_HOST=127.0.0.1 THUNDERAGENT_ROUTER=tr \
    THUNDERAGENT_METRICS=1 \
    THUNDERAGENT_PROFILE_DIR="${OUT_DIR}/thunderagent-profile" \
    setsid bash "${REPO_DIR}/scripts/start_thunderagent.sh" \
      >"${OUT_DIR}/thunderagent.log" 2>&1 &
  ta_pid=$!
  OWNED_PGIDS+=("${ta_pid}")
  ae_wait_http "${ta_pid}" "http://127.0.0.1:${TA_PORT}/health" "thunderagent" 300
  TA_FLAGS=(--enable-thunderagent)
fi

read -r -a RPS_ARR <<<"${RPS_LIST}"
for rps in "${RPS_ARR[@]}"; do
  case_dir="${OUT_DIR}/rps-${rps}"
  mkdir -p "${case_dir}"
  curl --noproxy '*' -sS -X POST "http://127.0.0.1:${SGL_PORT}${FLUSH_ENDPOINT}" >/dev/null || true
  ae_log "Running BFCL (${SYSTEM}) RPS=${rps} -> ${case_dir}"

  declare -a SMOKE_FLAGS=()
  if [[ -n "${SMOKE_LIMIT}" ]]; then
    "${SGLANG_PYTHON}" - "${BFCL_REPLAY_RECORDS}" "${TEST_CATEGORY}" "${SMOKE_LIMIT}" "${case_dir}/test_case_ids_to_generate.json" <<'PY'
import json, sys
records_path, category, limit, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ids = []
with open(records_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        ids.append(json.loads(line)["id"])
        if len(ids) >= limit:
            break
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({category: ids}, f, indent=2)
PY
    SMOKE_FLAGS=(--run-ids)
    ae_log "BFCL smoke mode: running first ${SMOKE_LIMIT} tasks via --run-ids"
  fi

  (
    cd "${BFCL_DIR}"
    env \
      PYTHONPATH="${BFCL_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
      BFCL_PROJECT_ROOT="${case_dir}" \
      THUNDER_AGENT_PORT="${TA_PORT}" \
      LOCAL_SERVER_ENDPOINT=127.0.0.1 \
      "${BFCL_BIN}" generate \
        --model "${BFCL_MODEL_NAME}" \
        --backend "${BFCL_BACKEND}" \
        --local-model-path "${MODEL_PATH}" \
        --replay-records "${BFCL_REPLAY_RECORDS}" \
        --test-category "${TEST_CATEGORY}" \
        --local-server-port "${SGL_PORT}" \
        --skip-server-setup \
        --temperature 1.0 \
        --allow-overwrite \
        --request-rps "${rps}" \
        --result-dir "${case_dir}/result" \
        "${SMOKE_FLAGS[@]}" \
        "${TA_FLAGS[@]}"
  ) 2>&1 | tee "${case_dir}/bfcl.log"
done

ae_log "BFCL AE run completed: ${OUT_DIR}"
