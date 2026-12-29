#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_mini_swe.sh
# Unified AE runner for Single-Component mini-swe-agent (SWE-Bench-Lite,
# Qwen3-32B TP=2 on 2xA800 with 80GB/rank CPU KV offloading).
# Corresponds to Paper Fig. 9 (SWE Agent), Fig. 12 (SWE Agent), and Fig. 13.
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
PRESET_EXPLICIT=0
SGL_PORT="${SGL_PORT:-8000}"
TA_PORT="${TA_PORT:-8301}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
HICACHE_SIZE="${HICACHE_SIZE:-80}"
WORKERS=""
RANDOM_N=""
RPS_LIST_OVERRIDE=""
MOCK_TOOLS=1
MOCK_TOOL_DELAY_S="${MSWEA_MOCK_TOOL_DELAY_S:-0.7}"
DRY_RUN=0
RUN_TAG="mini-swe-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/main_exp/run_mini_swe.sh [options]

Options:
  --system <mosaic|sglang|ta|vllm>     Target system (default: mosaic)
  --mode <smoke|burst|online|full>  Preset mode (default: burst)
                                      smoke:  4 instances, burst (rps=0), workers=4
                                      burst:  100 instances, rps=0 (Fig. 9)
                                      online: 100 instances, rps 0.04 0.08 0.12 (Fig. 12 & 13)
                                      full:   100 instances, rps 0 0.04 0.06 0.08 0.10 0.12
  --model-preset <qwen4b|qwen32b|llama70b>
                                    Model/GPU preset (default: qwen32b -> 2xA800 TP2; qwen4b -> 1x4090 TP1; llama70b -> 4xA800 TP4)
  --gpu, --gpus <ids>               Physical GPU ID(s) (default: TWO_GPU_IDS or FOUR_GPU_IDS)
  --tp <N>                          Tensor parallel size (default: 2 for qwen32b, 4 for llama70b)
  --model <path>                    Local model path
  --rps-list "<r1 r2 ...>"          Override RPS list (0 = burst)
  --workers <N>                     Override parallel workers
  --random-n, --num-requests, --limit <N>
                                    Override instance count (uses first N from instance list)
  --mock-tools                      Docker-free mode (default): replay recorded tool outputs with sleep
  --real-docker                     Execute live SWE-bench Docker containers instead of --mock-tools
  --mock-tool-delay <sec>           Per-tool sleep delay in --mock-tools mode (default: 0.7)
  --tag <name>                      Output tag under AE_RESULTS_ROOT/main_exp/mini_swe[_llama70b]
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
    --rps-list)     RPS_LIST_OVERRIDE="$2"; shift 2 ;;
    --workers)      WORKERS="$2"; shift 2 ;;
    --random-n|--num-requests|--limit) RANDOM_N="$2"; shift 2 ;;
    --mock-tools)      MOCK_TOOLS=1; shift ;;
    --real-docker)     MOCK_TOOLS=0; shift ;;
    --mock-tool-delay) MOCK_TOOL_DELAY_S="$2"; shift 2 ;;
    --tag)             RUN_TAG="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          ae_die "Unknown option: $1" ;;
  esac
done

if [[ "${PRESET_EXPLICIT}" == "0" ]]; then
  if [[ "${MODEL_PATH,,}" == *llama*70b* ]]; then
    MODEL_PRESET="llama70b"
  elif [[ "${MODEL_PATH,,}" == *qwen3-4b* ]]; then
    MODEL_PRESET="qwen4b"
  fi
fi

case "${MODEL_PRESET}" in
  qwen4b)
    MODEL_PATH="${MODEL_PATH:-${QWEN3_4B_MODEL}}"
    TP_SIZE="${TP_SIZE:-1}"
    GPU_ID="${GPU_ID:-${SINGLE_GPU_ID}}"
    WORKLOAD_SUBDIR="mini_swe_qwen4b"
    ;;
  qwen32b)
    MODEL_PATH="${MODEL_PATH:-${QWEN3_32B_MODEL}}"
    TP_SIZE="${TP_SIZE:-2}"
    GPU_ID="${GPU_ID:-${TWO_GPU_IDS}}"
    WORKLOAD_SUBDIR="mini_swe"
    ;;
  llama70b)
    MODEL_PATH="${MODEL_PATH:-${LLAMA70B_MODEL}}"
    TP_SIZE="${TP_SIZE:-4}"
    GPU_ID="${GPU_ID:-${FOUR_GPU_IDS}}"
    WORKLOAD_SUBDIR="mini_swe_llama70b"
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
  smoke)
    RPS_LIST="${RPS_LIST_OVERRIDE:-0}"
    WORKERS="${WORKERS:-4}"
    RANDOM_N="${RANDOM_N:-4}"
    ;;
  burst)
    RPS_LIST="${RPS_LIST_OVERRIDE:-0}"
    WORKERS="${WORKERS:-100}"
    ;;
  online)
    RPS_LIST="${RPS_LIST_OVERRIDE:-0.04 0.08 0.12}"
    WORKERS="${WORKERS:-100}"
    ;;
  full)
    RPS_LIST="${RPS_LIST_OVERRIDE:-0 0.04 0.06 0.08 0.10 0.12}"
    WORKERS="${WORKERS:-100}"
    ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst|online|full)" ;;
esac

OUT_DIR="${AE_RESULTS_ROOT}/main_exp/${WORKLOAD_SUBDIR}/${RUN_TAG}-${SYSTEM}-${MODE}"
MINI_SWE_DIR="${REPO_DIR}/agent_playground/mini-swe-agent"
SWEBENCH_CONFIG="${MINI_SWE_DIR}/scripts/reproduce/swebench_sglang_naive.yaml"

ae_require_path "Model config" "${MODEL_PATH}/config.json"
ae_require_path "mini-swe-agent config" "${SWEBENCH_CONFIG}"
ae_require_path "mini-swe-agent traj root" "${MINI_SWE_TRAJ_ROOT}/swebench_output_kimi"
ae_require_path "mini-swe-agent instance list" "${MINI_SWE_INSTANCE_LIST}"
ae_require_path "mini-swe-agent CLI" "${MINI_EXTRA_BIN}"

ae_log "mini-swe-agent AE run: system=${SYSTEM} mode=${MODE} gpu=${GPU_ID} tp=${TP_SIZE} model=${MODEL_PATH} rps='${RPS_LIST}' workers=${WORKERS} limit=${RANDOM_N:-100}"
ae_log "Output dir: ${OUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute mini-swe-agent (${SYSTEM}/${MODE}) -> ${OUT_DIR}"
  exit 0
fi

mkdir -p "${OUT_DIR}"
ae_require_free_port "${SGL_PORT}"
[[ "${SYSTEM}" == "ta" ]] && ae_require_free_port "${TA_PORT}"

RUN_LABEL="minisweagent-ae-${RUN_TAG}-$$"
declare -a OWNED_PGIDS=()
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if command -v docker >/dev/null 2>&1; then
    local ids
    ids="$(docker ps -aq --filter "label=minisweagent.run_label=${RUN_LABEL}" 2>/dev/null || true)"
    [[ -n "${ids}" ]] && docker rm -f ${ids} >/dev/null 2>&1 || true
  fi
  if ((${#OWNED_PGIDS[@]} > 0)); then
    ae_log "Stopping mini-swe-agent servers (pgids: ${OWNED_PGIDS[*]})"
    ae_stop_pgids "${OWNED_PGIDS[@]}"
  fi
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MODEL_CLASS="sglang"
FLUSH_ENDPOINT="/flush_cache"

start_vllm_lmcache_server() {
  local log_path="$1"
  local total_lmcache_gb=$((HICACHE_SIZE * TP_SIZE))
  ae_log "Starting fresh vLLM+LMCache server on GPU(s) ${GPU_ID} (TP=${TP_SIZE}), port ${SGL_PORT} (LMCache=${total_lmcache_gb}GB) -> ${log_path}"
  local -a vllm_rope_args=()
  if [[ "${MODEL_PATH,,}" == *qwen3* ]]; then
    local hf_overrides='{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":3.2,"original_max_position_embeddings":40960}}'
    vllm_rope_args=(--hf-overrides "${hf_overrides}")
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
      "${vllm_rope_args[@]}" \
      --structured-outputs-config '{"backend": "xgrammar"}' \
      --enable-prompt-tokens-details --enable-prefix-caching --disable-log-stats \
      --kv-offloading-backend lmcache --kv-offloading-size "${total_lmcache_gb}" \
      --disable-hybrid-kv-cache-manager --attention-backend FLASHINFER \
      >"${log_path}" 2>&1 &
  VLLM_CUR_PID=$!
  VLLM_CUR_PGID="${VLLM_CUR_PID}"
  OWNED_PGIDS+=("${VLLM_CUR_PGID}")
  ae_wait_http "${VLLM_CUR_PID}" "http://127.0.0.1:${SGL_PORT}/v1/models" "vllm-lmcache" 900
}

VLLM_CUR_PID=""
VLLM_CUR_PGID=""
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
  MODEL_CLASS="vllm"
  FLUSH_ENDPOINT="/reset_prefix_cache"
  ae_require_path "vLLM+LMCache Python" "${VLLM_LMCACHE_PYTHON}"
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

CLIENT_BASE_URL="http://127.0.0.1:${SGL_PORT}/v1"
TA_ENV_FLAG=0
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
  CLIENT_BASE_URL="http://127.0.0.1:${TA_PORT}/v1"
  TA_ENV_FLAG=1
fi

INSTANCE_FILE="${MINI_SWE_INSTANCE_LIST}"
if [[ -n "${RANDOM_N}" ]]; then
  INSTANCE_FILE="${OUT_DIR}/instances_${RANDOM_N}.txt"
  head -n "${RANDOM_N}" "${MINI_SWE_INSTANCE_LIST}" > "${INSTANCE_FILE}"
fi

read -r -a RPS_ARR <<<"${RPS_LIST}"
for rps in "${RPS_ARR[@]}"; do
  rps_label="${rps}"
  [[ "${rps}" == "0" || "${rps}" == "inf" ]] && { rps="0"; rps_label="burst"; }
  case_dir="${OUT_DIR}/rps-${rps_label}"
  mkdir -p "${case_dir}"
  if [[ "${SYSTEM}" == "vllm" ]]; then
    start_vllm_lmcache_server "${case_dir}/vllm_lmcache.log"
  else
    curl --noproxy '*' -sS -X POST "http://127.0.0.1:${SGL_PORT}${FLUSH_ENDPOINT}" >/dev/null || true
  fi
  ae_log "Running mini-swe-agent (${SYSTEM}) RPS=${rps_label} -> ${case_dir}"

  declare -a ENV_CLASS_ARGS=()
  if [[ "${MOCK_TOOLS}" == "1" ]]; then
    ENV_CLASS_ARGS=(--environment-class replay_mock)
  fi

  (
    cd "${MINI_SWE_DIR}"
    env \
      PYTHONPATH="${MINI_SWE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
      MSWEA_SGLANG_BASE_URL="${CLIENT_BASE_URL}" \
      MSWEA_VLLM_BASE_URL="${CLIENT_BASE_URL}" \
      MSWEA_THUNDERAGENT_PROGRAM_ID="${TA_ENV_FLAG}" \
      MSWEA_CONTAINER_RUN_LABEL="${RUN_LABEL}" \
      MSWEA_MOCK_TOOL_DELAY_S="${MOCK_TOOL_DELAY_S}" \
      "${MINI_EXTRA_BIN}" swebench \
        --subset "${SWEBENCH_LITE_DATASET}" --split test \
        --workers "${WORKERS}" \
        --output "${case_dir}" \
        --config "${SWEBENCH_CONFIG}" \
        --model-class "${MODEL_CLASS}" \
        --model "${MODEL_PATH}" \
        --instance-list-file "${INSTANCE_FILE}" \
        --traj-replay-enable \
        --traj-replay-root "${MINI_SWE_TRAJ_ROOT}" \
        --rps "${rps}" \
        "${ENV_CLASS_ARGS[@]}"
  ) 2>&1 | tee "${case_dir}/mini_swe.log"

  "${SGLANG_PYTHON}" - "${case_dir}/run_request_metrics.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(f"Missing mini-swe-agent metrics file: {p}")
data = json.loads(p.read_text())
summary = data.get("summary") or {}
req_summary = data.get("request_summary") or {}
completed = int(summary.get("instance_count") or (len(data.get("instances", [])) if isinstance(data.get("instances"), list) else 0))
if completed <= 0:
    raise SystemExit(f"mini-swe-agent completed 0 instances (see mini_swe.log): {summary}")
api_errors = sum(
    1 for tf in p.parent.glob("*/*.traj.json")
    if json.loads(tf.read_text()).get("info", {}).get("exit_status") in ("APIError", "RetryError")
)
if api_errors > 0:
    raise SystemExit(f"mini-swe-agent encountered {api_errors}/{completed} APIError/RetryError trajectories in {p.parent}")
print(
    f"[AE OK] mini-swe-agent metrics: instances={completed}, "
    f"throughput={summary.get('throughput_instances_per_s')}, "
    f"avg_latency_s={summary.get('avg_latency_s')}, "
    f"p90_latency_s={summary.get('p90_latency_s')}, "
    f"hit_rate={req_summary.get('weighted_cache_hit_rate') or req_summary.get('avg_cache_hit_rate')}"
)
PY
  if [[ "${SYSTEM}" == "vllm" && -n "${VLLM_CUR_PGID}" ]]; then
    ae_stop_pgids "${VLLM_CUR_PGID}"
    VLLM_CUR_PGID=""
    VLLM_CUR_PID=""
    sleep 2
  fi
done

ae_log "mini-swe-agent AE run completed: ${OUT_DIR}"
