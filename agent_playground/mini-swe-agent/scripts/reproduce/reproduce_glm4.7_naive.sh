#!/usr/bin/env bash


# cd /share_data/zengwen/AGInf-Mem/agent_playground/mini-swe-agent

# export SGLANG_BASE_URL="http://localhost:8000/v1"

# bash scripts/reproduce/reproduce_glm4.7_naive.sh --random-n 5
# bash scripts/reproduce/reproduce_glm4.7_naive.sh --with-thunderagent --random-n 5

set -euo pipefail

# Run SWE-bench with mini-swe-agent against an existing SGLang server.
# Optionally starts ThunderAgent in front of the existing backend. Run from this mini-swe-agent repository root.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MINI_EXTRA_PYTHON="${MINI_EXTRA_PYTHON:-python3}"
MINI_EXTRA_CMD="${MINI_EXTRA_CMD:-mini-extra}"
# SGLang-native config.
SWEBENCH_CONFIG="${SCRIPT_DIR}/swebench_sglang_naive.yaml"

# =========================
# User-facing configuration
# =========================
# Existing SGLang OpenAI-compatible endpoint and model served there.
SGLANG_BASE_URL="${SGLANG_BASE_URL:-http://localhost:8010/v1}"
SGLANG_MODEL_NAME="${SGLANG_MODEL_NAME:-Qwen3-32B}"
INFERENCE_ENGINE="${INFERENCE_ENGINE:-sglang}"
FLUSH_CACHE_BEFORE_RUN="${FLUSH_CACHE_BEFORE_RUN:-${SGLANG_FLUSH_CACHE_BEFORE_RUN:-1}}"

# Optional ThunderAgent router in front of the existing backend.
ENABLE_THUNDERAGENT="${ENABLE_THUNDERAGENT:-0}"
TA_PORT="${TA_PORT:-8030}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-1800}"
THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-}"
THUNDERAGENT_BACKEND_TYPE="${THUNDERAGENT_BACKEND_TYPE:-}"
THUNDERAGENT_BACKEND_URL="${THUNDERAGENT_BACKEND_URL:-}"
THUNDERAGENT_BASE_URL="${THUNDERAGENT_BASE_URL:-http://localhost:${TA_PORT}/v1}"

# SWE-bench run
SWEBENCH_SUBSET="lite"
SWEBENCH_SPLIT="test"
SWEBENCH_RPS="0.12"
# Lower than local-serving scripts: API providers often rate-limit parallel workers.
SWEBENCH_WORKERS="${SWEBENCH_WORKERS:-100}"
SWEBENCH_OUTPUT="./sglang-logs/swebench_output_Qwen_naive_${SWEBENCH_WORKERS}_${SWEBENCH_RPS}session"
SWEBENCH_SHUFFLE_SEED="${SWEBENCH_SHUFFLE_SEED:-42}"
MSWEA_CONTAINER_RUN_LABEL="${MSWEA_CONTAINER_RUN_LABEL:-minisweagent-run-$(date +%s)-$$}"

# Optional: only run a random N instances from the dataset (empty means run all).
# Use via script arg:  --random-n 50
RANDOM_N=""
DEFAULT_INSTANCE_LIST_FILE="${REPO_ROOT}/logs/instances_swebench_output_Qwen_naive_100_0.12_by_start_ts.txt"
INSTANCE_LIST_FILE=""
INSTANCE_LIST_FILE_EXPLICIT="0"

LOG_DIR="./logs"
ROUTER_DIR="${ROUTER_DIR:-${LOG_DIR}/router_metrics}"
TA_LOG="${TA_LOG:-${LOG_DIR}/thunderagent_${TA_PORT}.log}"
TA_HEALTH_URL="http://localhost:${TA_PORT}/health"
TA_PID=""

strip_v1_suffix() {
  local base_url="$1"
  base_url="${base_url%/}"
  if [[ "${base_url}" == */v1 ]]; then
    printf '%s\n' "${base_url%/v1}"
  else
    printf '%s\n' "${base_url}"
  fi
}

default_cache_flush_path() {
  case "${INFERENCE_ENGINE}" in
    sglang)
      printf '%s\n' "/flush_cache"
      ;;
    vllm|vllm-continuum|continuum)
      printf '%s\n' "/reset_prefix_cache"
      ;;
    *)
      die "Unsupported INFERENCE_ENGINE: ${INFERENCE_ENGINE} (expected: sglang, vllm, or vllm-continuum)"
      ;;
  esac
}

INFERENCE_ADMIN_BASE_URL="$(strip_v1_suffix "${SGLANG_BASE_URL}")"
DEFAULT_CACHE_FLUSH_PATH="$(default_cache_flush_path)"
CACHE_FLUSH_URL="${CACHE_FLUSH_URL:-${SGLANG_FLUSH_CACHE_URL:-${INFERENCE_ADMIN_BASE_URL}${DEFAULT_CACHE_FLUSH_PATH}}}"

log_info() {
  echo "[INFO] $*"
}

log_error() {
  echo "[ERROR] $*" >&2
}

die() {
  log_error "$*"
  exit 1
}

require_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    die "Missing required command: ${cmd}"
  fi
}

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

cleanup_swe_containers() {
  set +e
  if command -v docker >/dev/null 2>&1; then
    if [[ -z "${MSWEA_CONTAINER_RUN_LABEL:-}" ]]; then
      log_info "Skipping container cleanup because MSWEA_CONTAINER_RUN_LABEL is empty."
      return
    fi
    local ids
    ids="$(docker ps -aq --filter "label=minisweagent.run_label=${MSWEA_CONTAINER_RUN_LABEL}" 2>/dev/null || true)"
    if [[ -n "${ids}" ]]; then
      log_info "Cleaning up mini-swe-agent containers for run label ${MSWEA_CONTAINER_RUN_LABEL}."
      docker rm -f ${ids} >/dev/null 2>&1 || true
    fi
  fi
}

cleanup_thunderagent() {
  set +e
  if [[ -n "${TA_PID}" ]] && kill -0 "${TA_PID}" 2>/dev/null; then
    kill "${TA_PID}" 2>/dev/null || true
  fi
}

cleanup() {
  set +e
  cleanup_thunderagent
  cleanup_swe_containers
}

wait_for_health() {
  local url="$1"
  local name="$2"
  local timeout_s="${3:-600}"

  local start now out
  start="$(date +%s)"

  while true; do
    out=""
    if out="$(curl -sS -m 2 "${url}" 2>&1)"; then
      return 0
    fi

    now="$(date +%s)"
    if (( now - start >= timeout_s )); then
      log_error "${name} health check failed: timeout after ${timeout_s}s"
      log_error "last curl output: ${out}"
      return 1
    fi

    sleep 2
  done
}

flush_backend_cache() {
  if [[ "${FLUSH_CACHE_BEFORE_RUN}" == "0" ]]; then
    log_info "Skipping backend cache flush before run (FLUSH_CACHE_BEFORE_RUN=0)."
    return
  fi
  require_cmd curl
  log_info "Flushing ${INFERENCE_ENGINE} cache via ${CACHE_FLUSH_URL}"
  local response=""
  if ! response="$(curl -sS -f -X POST "${CACHE_FLUSH_URL}")"; then
    die "Failed to flush ${INFERENCE_ENGINE} cache via ${CACHE_FLUSH_URL}"
  fi
  if [[ -n "${response}" ]]; then
    log_info "${INFERENCE_ENGINE} cache flush response: ${response}"
  else
    log_info "${INFERENCE_ENGINE} cache flushed successfully."
  fi
}

default_thunderagent_backend_type() {
  case "${INFERENCE_ENGINE}" in
    sglang)
      printf '%s\n' "sglang"
      ;;
    vllm|vllm-continuum|continuum)
      printf '%s\n' "vllm"
      ;;
    *)
      die "Unsupported INFERENCE_ENGINE: ${INFERENCE_ENGINE} (expected: sglang, vllm, or vllm-continuum)"
      ;;
  esac
}

resolve_thunderagent_python() {
  if [[ -n "${THUNDERAGENT_PYTHON}" ]]; then
    printf '%s\n' "${THUNDERAGENT_PYTHON}"
  elif command -v python >/dev/null 2>&1; then
    printf '%s\n' "python"
  else
    printf '%s\n' "python3"
  fi
}

start_thunderagent() {
  local backend_type="${THUNDERAGENT_BACKEND_TYPE}"
  local backend_url="${THUNDERAGENT_BACKEND_URL}"
  local thunderagent_python=""

  if [[ -z "${backend_type}" ]]; then
    backend_type="$(default_thunderagent_backend_type)"
  fi
  if [[ -z "${backend_url}" ]]; then
    backend_url="$(strip_v1_suffix "${SGLANG_BASE_URL}")"
  fi
  thunderagent_python="$(resolve_thunderagent_python)"

  require_cmd "${thunderagent_python}"
  require_cmd curl

  mkdir -p "${ROUTER_DIR}"

  log_info "Starting ThunderAgent on port ${TA_PORT} (log: ${TA_LOG})"
  log_info "ThunderAgent backend (${backend_type}): ${backend_url}"
  log_info "ThunderAgent profile directory: ${ROUTER_DIR}"
  nohup "${thunderagent_python}" -m ThunderAgent \
    --backend-type "${backend_type}" \
    --backends "${backend_url}" \
    --port "${TA_PORT}" \
    --profile \
    --metrics \
    --profile-dir "${ROUTER_DIR}" \
    >"${TA_LOG}" 2>&1 &
  TA_PID="$!"

  log_info "Waiting for ThunderAgent health: ${TA_HEALTH_URL}"
  wait_for_health "${TA_HEALTH_URL}" "ThunderAgent" "${HEALTH_TIMEOUT_S}"
}

usage() {
  cat <<'EOF'
Usage:
  bash scripts/reproduce/reproduce_glm4.7_naive.sh [--with-thunderagent] [--random-n N]
  bash scripts/reproduce/reproduce_glm4.7_naive.sh --instance-list-file IDS.txt

Environment:
  SGLANG_BASE_URL                         Optional; default http://localhost:8010/v1.
  SGLANG_MODEL_NAME                       Optional; default Qwen3-32B.
  INFERENCE_ENGINE                        Optional; supported: sglang, vllm, vllm-continuum.
  MSWEA_VLLM_GRAMMAR_FORMAT              Optional; default structured_outputs, or guided_grammar for vllm-continuum.
  FLUSH_CACHE_BEFORE_RUN                  Optional; default 1. Set 0 to disable flush.
  CACHE_FLUSH_URL                         Optional; override cache flush endpoint directly.
  SGLANG_FLUSH_CACHE_BEFORE_RUN           Legacy alias for FLUSH_CACHE_BEFORE_RUN.
  SGLANG_FLUSH_CACHE_URL                  Legacy alias for CACHE_FLUSH_URL.
                                         Default endpoint:
                                           sglang -> <SGLANG_BASE_URL without /v1>/flush_cache
                                           vllm*  -> <SGLANG_BASE_URL without /v1>/reset_prefix_cache
  SWEBENCH_WORKERS                        Optional; default 100.
  SWEBENCH_SHUFFLE_SEED                   Optional; default 42. Used with --random-n.
  MSWEA_CONTAINER_RUN_LABEL              Optional; unique cleanup label for this run.
  MSWEA_SHUFFLE_SEED                      Optional legacy override for the underlying swebench shuffle seed.
  INSTANCE_LIST_FILE                      Optional; default logs/instances_swebench_output_Qwen_naive_100_0.12_by_start_ts.txt.
  ENABLE_THUNDERAGENT                     Optional; set 1 to enable ThunderAgent without CLI flag.
  TA_PORT                                 Optional; default 8030.
  THUNDERAGENT_BACKEND_TYPE               Optional; default inferred from INFERENCE_ENGINE.
  THUNDERAGENT_BACKEND_URL                Optional; default <SGLANG_BASE_URL without /v1>.
  THUNDERAGENT_BASE_URL                   Optional; default http://localhost:<TA_PORT>/v1.
  THUNDERAGENT_PYTHON                     Optional; default python if available, otherwise python3.
  ROUTER_DIR                              Optional; default ./logs/router_metrics.
  MINI_EXTRA_CMD                          Optional; default mini-extra.
  MINI_EXTRA_PYTHON                       Optional fallback when mini-extra is unavailable; default python3.

Options:
  --with-thunderagent     Start ThunderAgent on TA_PORT and route inference through it.
  --random-n N            Run only a random N instances (uses --shuffle + --slice).
  --instance-list-file F   Run exactly the instance IDs listed in F (one ID per line).
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --random-n)
        [[ $# -ge 2 ]] || die "Missing value for --random-n"
        RANDOM_N="$2"
        shift 2
        ;;
      --instance-list-file)
        [[ $# -ge 2 ]] || die "Missing value for --instance-list-file"
        INSTANCE_LIST_FILE="$2"
        INSTANCE_LIST_FILE_EXPLICIT="1"
        shift 2
        ;;
      --with-thunderagent|--enable-thunderagent)
        ENABLE_THUNDERAGENT="1"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown argument: $1 (use --help)"
        ;;
    esac
  done
}

run_swebench() {
  log_info "Running local mini-extra swebench (config: ${SWEBENCH_CONFIG}, model: ${SGLANG_MODEL_NAME}, base_url: ${MSWEA_SGLANG_BASE_URL})"
  local extra_args=()
  local mini_extra_cmd=()
  local model_class=""

  if [[ -z "${INSTANCE_LIST_FILE}" && -z "${RANDOM_N}" ]]; then
    INSTANCE_LIST_FILE="${DEFAULT_INSTANCE_LIST_FILE}"
  fi

  if [[ -n "${INSTANCE_LIST_FILE}" && -n "${RANDOM_N}" ]]; then
    if [[ "${INSTANCE_LIST_FILE_EXPLICIT}" == "1" ]]; then
      die "--instance-list-file cannot be combined with --random-n"
    fi
    INSTANCE_LIST_FILE=""
  fi

  if [[ -n "${INSTANCE_LIST_FILE}" ]]; then
    [[ -f "${INSTANCE_LIST_FILE}" ]] || die "Missing instance list file: ${INSTANCE_LIST_FILE}"
    extra_args+=(--instance-list-file "${INSTANCE_LIST_FILE}")
    log_info "Fixed instance order enabled from ${INSTANCE_LIST_FILE}"
  elif [[ -n "${RANDOM_N}" ]]; then
    if ! [[ "${RANDOM_N}" =~ ^[0-9]+$ ]] || [[ "${RANDOM_N}" -le 0 ]]; then
      die "--random-n must be a positive integer, got: ${RANDOM_N}"
    fi
    export MSWEA_SHUFFLE_SEED="${MSWEA_SHUFFLE_SEED:-${SWEBENCH_SHUFFLE_SEED}}"
    extra_args+=(--shuffle --slice "0:${RANDOM_N}")
    log_info "Random subset enabled: N=${RANDOM_N}, seed=${MSWEA_SHUFFLE_SEED}"
  fi

  if command -v "${MINI_EXTRA_CMD}" >/dev/null 2>&1; then
    mini_extra_cmd=("${MINI_EXTRA_CMD}" swebench)
  else
    require_cmd "${MINI_EXTRA_PYTHON}"
    mini_extra_cmd=("${MINI_EXTRA_PYTHON}" -m minisweagent.run.mini_extra swebench)
  fi

  case "${INFERENCE_ENGINE}" in
    sglang|vllm)
      model_class="${INFERENCE_ENGINE}"
      ;;
    vllm-continuum|continuum)
      model_class="vllm"
      export MSWEA_VLLM_GRAMMAR_FORMAT="${MSWEA_VLLM_GRAMMAR_FORMAT:-guided_grammar}"
      ;;
    *)
      die "Unsupported INFERENCE_ENGINE: ${INFERENCE_ENGINE} (expected: sglang, vllm, or vllm-continuum)"
      ;;
  esac

  PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    "${mini_extra_cmd[@]}" \
    --subset "${SWEBENCH_SUBSET}" \
    --split "${SWEBENCH_SPLIT}" \
    --workers "${SWEBENCH_WORKERS}" \
    --output "${SWEBENCH_OUTPUT}" \
    --config "${SWEBENCH_CONFIG}" \
    --model-class "${model_class}" \
    --model "${SGLANG_MODEL_NAME}" \
    --traj-replay-enable \
    --traj-replay-root . \
    --rps "${SWEBENCH_RPS}" \
    "${extra_args[@]}"
}

main() {
  parse_args "$@"
  [[ "$(pwd -P)" == "${REPO_ROOT}" ]] || die "Please run from repository root: ${REPO_ROOT}"
  [[ -f "${SWEBENCH_CONFIG}" ]] || die "Missing config: ${SWEBENCH_CONFIG}"

  export MSWEA_CONTAINER_RUN_LABEL

  mkdir -p "${LOG_DIR}"

  # Always cleanup SWE containers, even on errors or Ctrl-C.
  trap cleanup EXIT
  trap 'cleanup; exit 130' INT
  trap 'cleanup; exit 143' TERM

  flush_backend_cache
  if is_enabled "${ENABLE_THUNDERAGENT}"; then
    start_thunderagent
    export MSWEA_SGLANG_BASE_URL="${THUNDERAGENT_BASE_URL}"
    export MSWEA_THUNDERAGENT_PROGRAM_ID=1
  else
    export MSWEA_SGLANG_BASE_URL="${SGLANG_BASE_URL}"
    unset MSWEA_THUNDERAGENT_PROGRAM_ID
  fi
  run_swebench

  if is_enabled "${ENABLE_THUNDERAGENT}"; then
    log_info "Done. Output: ${SWEBENCH_OUTPUT}; ThunderAgent log: ${TA_LOG}"
  else
    log_info "Done. Output: ${SWEBENCH_OUTPUT}"
  fi
}

main "$@"
