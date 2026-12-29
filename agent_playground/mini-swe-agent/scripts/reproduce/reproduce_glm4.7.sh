#!/usr/bin/env bash
set -euo pipefail

# Run SWE-bench via existing SGLang backend + ThunderAgent + mini-swe-agent.
# Run this script from repository root.

# =========================
# User-facing configuration
# =========================
# Existing SGLang inference service base URL (OpenAI-compatible server or backend exposed to ThunderAgent).
# If your SGLang server exposes OpenAI endpoints at /v1, you can use:
#   SGLANG_URL="http://localhost:8000/v1"
# Otherwise use the host:port root:
#   SGLANG_URL="http://localhost:8000"
SGLANG_URL="http://localhost:8000"

# Runtime services
TA_PORT="8010"
HEALTH_TIMEOUT_S="1800"

# SWE-bench run
SWEBENCH_SUBSET="lite"
SWEBENCH_SPLIT="test"
SWEBENCH_WORKERS="128"
SWEBENCH_OUTPUT="./swebench_output_GLM"

# Optional: only run a random N instances from the dataset (empty means run all).
# Use via script arg:  --random-n 50
RANDOM_N=""

# All logs are stored under repo-root ./logs.
LOG_DIR="./logs"
ROUTER_DIR="${LOG_DIR}/router_metrics"

# =========================
# Internal wiring
# =========================
TA_LOG="${LOG_DIR}/thunderagent_${TA_PORT}.log"

TA_HEALTH_URL="http://localhost:${TA_PORT}/health"

TA_PID=""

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

cleanup_swe_containers() {
  set +e
  if command -v docker >/dev/null 2>&1; then
    # mini-swe-agent's DockerEnvironment uses container_name="minisweagent-<8hex>".
    local ids
    ids="$(docker ps -aq --filter "name=minisweagent-" 2>/dev/null || true)"
    if [[ -n "${ids}" ]]; then
      log_info "Cleaning up mini-swe-agent containers (minisweagent-*)."
      docker rm -f ${ids} >/dev/null 2>&1 || true
    fi
  fi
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

usage() {
  cat <<'EOF'
Usage:
  bash examples/inference/mini-swe-agent/scripts/reproduce/reproduce_glm4.7.sh [--random-n N]

Options:
  --random-n N   Run only a random N instances (uses --shuffle + --slice).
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

cleanup() {
  set +e
  if [[ -n "${TA_PID}" ]] && kill -0 "${TA_PID}" 2>/dev/null; then
    kill "${TA_PID}" 2>/dev/null
  fi
}
trap cleanup EXIT

start_thunderagent() {
  log_info "Starting ThunderAgent on port ${TA_PORT} (log: ${TA_LOG})"
  log_info "ThunderAgent profile directory: ${ROUTER_DIR}"
  nohup python -m ThunderAgent \
    --backends "${SGLANG_URL}" \
    --port "${TA_PORT}" \
    --metrics \
    --profile \
    --profile-dir "${ROUTER_DIR}" \
    >"${TA_LOG}" 2>&1 &
  TA_PID="$!"

  log_info "Waiting for ThunderAgent health: ${TA_HEALTH_URL}"
  wait_for_health "${TA_HEALTH_URL}" "ThunderAgent" "${HEALTH_TIMEOUT_S}"
}

run_swebench() {
  log_info "Running mini-extra swebench"
  local extra_args=()
  if [[ -n "${RANDOM_N}" ]]; then
    if ! [[ "${RANDOM_N}" =~ ^[0-9]+$ ]] || [[ "${RANDOM_N}" -le 0 ]]; then
      die "--random-n must be a positive integer, got: ${RANDOM_N}"
    fi
    # Ensure shuffle differs across runs (mini-extra reads this env var; see swebench.py patch).
    export MSWEA_SHUFFLE_SEED="${MSWEA_SHUFFLE_SEED:-$(date +%s)}"
    extra_args+=(--shuffle --slice "0:${RANDOM_N}")
    log_info "Random subset enabled: N=${RANDOM_N}, seed=${MSWEA_SHUFFLE_SEED}"
  fi

  mini-extra swebench \
    --subset "${SWEBENCH_SUBSET}" \
    --split "${SWEBENCH_SPLIT}" \
    --workers "${SWEBENCH_WORKERS}" \
    --output "${SWEBENCH_OUTPUT}" \
    "${extra_args[@]}"
}

main() {
  parse_args "$@"
  [[ -d "./examples/inference/mini-swe-agent" ]] || die "Please run from repository root."

  require_cmd curl
  require_cmd mini-extra
  require_cmd python

  mkdir -p "${LOG_DIR}"
  mkdir -p "${ROUTER_DIR}"

  # Always cleanup SWE containers, even on errors or Ctrl-C.
  trap cleanup_swe_containers EXIT INT TERM

  start_thunderagent
  run_swebench

  log_info "Done. Logs: ${TA_LOG}"
}

main "$@"
