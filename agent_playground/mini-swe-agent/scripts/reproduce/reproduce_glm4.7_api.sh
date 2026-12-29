#!/usr/bin/env bash


# cd ThunderAgent

# export OPENAI_API_KEY="$API_KEY"
# export OPENAI_API_BASE="https://api.example.com/maas/v1"
# export LITELLM_MODEL="openai/minimax-m2.5"

# bash examples/inference/mini-swe-agent/scripts/reproduce/reproduce_glm4.7_api.sh --random-n 5

set -euo pipefail

# Run SWE-bench with mini-swe-agent against a hosted OpenAI-compatible API (API key only).
# Does not start SGLang or ThunderAgent. Run from ThunderAgent repository root.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# LiteLLM-friendly config (no vLLM base_url/api_key fields — those break LitellmModel).
SWEBENCH_CONFIG="${SCRIPT_DIR}/swebench_litellm_api.yaml"

# =========================
# User-facing configuration
# =========================
# Authentication: set OPENAI_API_KEY or MSWEA_MODEL_API_KEY in the environment before running,
# or assign here (avoid committing real keys).
# Optional: OPENAI_API_BASE for Azure, Zhipu, or other OpenAI-compatible endpoints (LiteLLM reads it).

# LiteLLM model id (e.g. openai/gpt-4o-mini, anthropic/claude-sonnet-4-5-20250929 — requires matching provider env vars).
LITELLM_MODEL="${LITELLM_MODEL:-openai/gpt-4o-mini}"

# SWE-bench run
SWEBENCH_SUBSET="lite"
SWEBENCH_SPLIT="test"
# Lower than local-serving scripts: API providers often rate-limit parallel workers.
SWEBENCH_WORKERS="${SWEBENCH_WORKERS:-4}"
SWEBENCH_OUTPUT="./swebench_output_kimi"

# Optional: only run a random N instances from the dataset (empty means run all).
# Use via script arg:  --random-n 50
RANDOM_N=""

LOG_DIR="./logs"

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

ensure_api_key() {
  if [[ -n "${MSWEA_MODEL_API_KEY:-}" || -n "${OPENAI_API_KEY:-}" ]]; then
    if [[ -z "${MSWEA_MODEL_API_KEY:-}" ]]; then
      export MSWEA_MODEL_API_KEY="${OPENAI_API_KEY}"
    fi
    return 0
  fi
  # LiteLLM also reads provider env vars (e.g. ANTHROPIC_API_KEY) when MSWEA_MODEL_API_KEY is unset.
  if [[ -n "${ANTHROPIC_API_KEY:-}${AZURE_API_KEY:-}${GEMINI_API_KEY:-}" ]]; then
    return 0
  fi
  die "Set an API key for LiteLLM (e.g. export OPENAI_API_KEY or MSWEA_MODEL_API_KEY, or provider keys like ANTHROPIC_API_KEY)."
}

usage() {
  cat <<'EOF'
Usage:
  bash examples/inference/mini-swe-agent/scripts/reproduce/reproduce_glm4.7_api.sh [--random-n N]

Environment:
  OPENAI_API_KEY or MSWEA_MODEL_API_KEY   Common for OpenAI-compatible APIs (MSWEA_MODEL_API_KEY is injected into model kwargs).
  ANTHROPIC_API_KEY / others              LiteLLM provider keys when the vars above are unset (match LITELLM_MODEL provider).
  OPENAI_API_BASE                         Optional; custom OpenAI-compatible base URL.
  LITELLM_MODEL                           Optional; default openai/gpt-4o-mini.
  SWEBENCH_WORKERS                        Optional; default 16.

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

run_swebench() {
  log_info "Running mini-extra swebench (config: ${SWEBENCH_CONFIG}, model: ${LITELLM_MODEL})"
  local extra_args=()
  if [[ -n "${RANDOM_N}" ]]; then
    if ! [[ "${RANDOM_N}" =~ ^[0-9]+$ ]] || [[ "${RANDOM_N}" -le 0 ]]; then
      die "--random-n must be a positive integer, got: ${RANDOM_N}"
    fi
    export MSWEA_SHUFFLE_SEED="${MSWEA_SHUFFLE_SEED:-$(date +%s)}"
    extra_args+=(--shuffle --slice "0:${RANDOM_N}")
    log_info "Random subset enabled: N=${RANDOM_N}, seed=${MSWEA_SHUFFLE_SEED}"
  fi

  mini-extra swebench \
    --subset "${SWEBENCH_SUBSET}" \
    --split "${SWEBENCH_SPLIT}" \
    --workers "${SWEBENCH_WORKERS}" \
    --output "${SWEBENCH_OUTPUT}" \
    --config "${SWEBENCH_CONFIG}" \
    --model "${LITELLM_MODEL}" \
    "${extra_args[@]}"
}

main() {
  parse_args "$@"
  [[ -d "./examples/inference/mini-swe-agent" ]] || die "Please run from repository root."
  [[ -f "${SWEBENCH_CONFIG}" ]] || die "Missing config: ${SWEBENCH_CONFIG}"

  ensure_api_key
  require_cmd mini-extra

  mkdir -p "${LOG_DIR}"

  # Always cleanup SWE containers, even on errors or Ctrl-C.
  trap cleanup_swe_containers EXIT INT TERM

  run_swebench

  log_info "Done. Output: ${SWEBENCH_OUTPUT}"
}

main "$@"
