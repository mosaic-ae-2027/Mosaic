#!/usr/bin/env bash
set -euo pipefail

# ── Load .env file if exists ─────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_DOTENV=""
# Search order: project root → Search-R1 dir → agent_playground dir
# SCRIPT_DIR = .../AGInf-Mem/agent_playground/Search-R1/scripts/inference_test
# ../../../../.env = AGInf-Mem/.env (project root)
if [ -f "$SCRIPT_DIR/../../../../.env" ]; then
  _DOTENV="$SCRIPT_DIR/../../../../.env"
elif [ -f "$SCRIPT_DIR/../../../.env" ]; then
  _DOTENV="$SCRIPT_DIR/../../../.env"
elif [ -f "$SCRIPT_DIR/../../.env" ]; then
  _DOTENV="$SCRIPT_DIR/../../.env"
elif [ -f "$SCRIPT_DIR/../.env" ]; then
  _DOTENV="$SCRIPT_DIR/../.env"
elif [ -f "$SCRIPT_DIR/.env" ]; then
  _DOTENV="$SCRIPT_DIR/.env"
fi
if [ -n "$_DOTENV" ]; then
  # set -a: auto-export all variables so child processes (python) can see them
  set -a
  # shellcheck source=/dev/null
  source "$_DOTENV"
  set +a
fi

# ── Defaults (can be overridden via env or .env) ──────────────────────────────
# Resolve LLM port from base URL environment variables if not explicitly set.
# REPLAY_LLM_PORT takes precedence over VLLM_BASE_URL / SGL_BASE_URL.
if [ -n "${REPLAY_LLM_PORT:-}" ]; then
  LLM_PORT=${LLM_PORT:-$REPLAY_LLM_PORT}
elif [ -n "${VLLM_BASE_URL:-}" ]; then
  LLM_PORT=${LLM_PORT:-$(echo "$VLLM_BASE_URL" | grep -oP ":\K[0-9]+" | head -1)}
elif [ -n "${SGL_BASE_URL:-}" ]; then
  LLM_PORT=${LLM_PORT:-$(echo "$SGL_BASE_URL" | grep -oP ":\K[0-9]+" | head -1)}
else
  LLM_PORT=${LLM_PORT:-8000}
fi

# Retrieval port from RETRIEVAL_SERVER_URL if not explicitly set
if [ -n "${RETRIEVAL_SERVER_URL:-}" ]; then
  RETRIEVAL_PORT=${RETRIEVAL_PORT:-$(echo "$RETRIEVAL_SERVER_URL" | grep -oP ":\K[0-9]+" | head -1)}
else
  RETRIEVAL_PORT=${RETRIEVAL_PORT:-8011}
fi

# Model from REPLAY_MODEL or MODEL_NAME
if [ -n "${REPLAY_MODEL:-}" ]; then
  MODEL=${MODEL:-$REPLAY_MODEL}
elif [ -n "${MODEL_NAME:-}" ]; then
  MODEL=${MODEL:-$MODEL_NAME}
else
  MODEL=${MODEL:-Qwen/Qwen3-32B}
fi

DATASET_PATH=${DATASET_PATH:-/path/to/dataset.json}
RPS=${RPS:-4.0}
CONCURRENCY=${CONCURRENCY:-256}
RETRIEVAL_CONCURRENCY=${RETRIEVAL_CONCURRENCY:-16}
LLM_ENGINE=${LLM_ENGINE:-${REPLAY_LLM_ENGINE:-vllm}}
REPLAY_CONSTRAINT=${REPLAY_CONSTRAINT:-}
REPLAY_RECORDS=${REPLAY_RECORDS:-/share_data/mosaic-ae/projects/AGInf-Mem/data/Agent_test_trajectory/Search-R1/records-1.jsonl}
FLUSH_CACHE_BEFORE_RUN=${FLUSH_CACHE_BEFORE_RUN:-1}
PYTHON_BIN=${PYTHON:-python3}

# ── ThunderAgent proxy (optional) ─────────────────────────────────────────────
LLM_PROXY=${LLM_PROXY:-none}                       # none | thunderagent
THUNDERAGENT_PORT=${THUNDERAGENT_PORT:-8301}
if [[ "$LLM_PROXY" == "thunderagent" ]]; then
  if [[ "$LLM_ENGINE" == "continuum" ]]; then
    echo "[error] LLM_PROXY=thunderagent is incompatible with LLM_ENGINE=continuum" >&2
    exit 2
  fi
  THUNDERAGENT_BASE_URL=${THUNDERAGENT_BASE_URL:-http://127.0.0.1:${THUNDERAGENT_PORT}}
  LLM_INFER_BASE_URL="${THUNDERAGENT_BASE_URL%/}/v1"
else
  THUNDERAGENT_BASE_URL=""
  LLM_INFER_BASE_URL="http://127.0.0.1:$LLM_PORT/v1"
fi

# ── Output directory with LLM engine and RPS tag ───────────────────────────────
# Extract model basename for log naming (e.g., Qwen3-32B from /path/to/Qwen3-32B/)
MODEL_BASENAME=$(basename "${MODEL}" | tr '/' '_')
# Format RPS: use integer if whole number, otherwise keep decimal
if [[ "$RPS" == "${RPS%.*}" ]]; then
  RPS_TAG="rps${RPS}"
else
  RPS_TAG="rps${RPS}"
fi
# Construct output directory name: results_{engine}[_{proxy}]_{model}_{rps}
PROXY_TAG=""
if [[ "$LLM_PROXY" != "none" && -n "$LLM_PROXY" ]]; then
  PROXY_TAG="_${LLM_PROXY}"
fi
OUTPUT_DIR=${OUTPUT_DIR:-"${SCRIPT_DIR}/results_${LLM_ENGINE}${PROXY_TAG}_${MODEL_BASENAME}_${RPS_TAG}"}

case "$LLM_ENGINE" in
  auto|openai|sglang|vllm|continuum) ;;
  *)
    echo "Unsupported LLM_ENGINE: $LLM_ENGINE" >&2
    exit 2
    ;;
esac

EXTRA_ARGS=()
if [[ "$LLM_ENGINE" == "sglang" ]]; then
  # ThunderAgent's program-aware scheduling supersedes SGLang radix sessions —
  # disable session creation when proxying through it.
  if [[ "$LLM_PROXY" == "thunderagent" ]]; then
    unset SGLANG_SESSION_ENABLE || true
  else
    export SGLANG_SESSION_ENABLE=${SGLANG_SESSION_ENABLE:-1}
  fi
  if [[ -z "$REPLAY_CONSTRAINT" ]]; then
    REPLAY_CONSTRAINT=ebnf
  fi
  if [[ "$FLUSH_CACHE_BEFORE_RUN" == "1" || "$FLUSH_CACHE_BEFORE_RUN" == "true" ]]; then
    EXTRA_ARGS+=(--flush-cache-url http://127.0.0.1:$LLM_PORT/flush_cache)
  fi
elif [[ "$LLM_ENGINE" == "vllm" || "$LLM_ENGINE" == "continuum" ]]; then
  unset SGLANG_SESSION_ENABLE || true
  if [[ -z "$REPLAY_CONSTRAINT" ]]; then
    REPLAY_CONSTRAINT=ebnf
  fi
  if [[ "$FLUSH_CACHE_BEFORE_RUN" == "1" || "$FLUSH_CACHE_BEFORE_RUN" == "true" ]]; then
    EXTRA_ARGS+=(--flush-cache-url http://127.0.0.1:$LLM_PORT/reset_prefix_cache)
  fi
else
  unset SGLANG_SESSION_ENABLE || true
  if [[ -z "$REPLAY_CONSTRAINT" ]]; then
    REPLAY_CONSTRAINT=regex
  fi
fi

# Keep the retrieval service independently bounded from agent/LLM concurrency.
[[ "${RETRIEVAL_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]] || {
  echo "RETRIEVAL_CONCURRENCY must be a positive integer" >&2
  exit 2
}
EXTRA_ARGS+=(--retrieval-concurrency "${RETRIEVAL_CONCURRENCY}")

if [[ -n "$REPLAY_RECORDS" ]]; then
  # Default NUM_REQUESTS=0 => replay every replayable row in the jsonl (run.py).
  REPLAY_NUM_REQUESTS="${NUM_REQUESTS:-0}"
  REPLAY_EXTRA=(--replay-use-recorded-information --replay-constraint "$REPLAY_CONSTRAINT")
  if [[ "${REPLAY_STOP_ON_MISMATCH:-0}" == "1" || "${REPLAY_STOP_ON_MISMATCH:-}" == "true" ]]; then
    REPLAY_EXTRA+=(--replay-stop-on-mismatch)
  fi
  # No-thinking replay: strips <think>...</think> client-side + tells the server
  # to skip the Qwen3 auto-<think> injection via chat_template_kwargs.
  # Python side also appends "_no_thinking" to OUTPUT_DIR — no shell change needed.
  if [[ "${REPLAY_NO_THINKING:-0}" == "1" || "${REPLAY_NO_THINKING:-}" == "true" ]]; then
    REPLAY_EXTRA+=(--no-thinking)
  fi
  "$PYTHON_BIN" run.py \
    --replay-records "$REPLAY_RECORDS" \
    "${REPLAY_EXTRA[@]}" \
    --llm-engine "$LLM_ENGINE" \
    --llm-base-url "$LLM_INFER_BASE_URL" \
    --thunderagent-base-url "$THUNDERAGENT_BASE_URL" \
    --llm-model $MODEL \
    --retrieval-url http://127.0.0.1:$RETRIEVAL_PORT/api/v1/batch_search \
    --num-requests "$REPLAY_NUM_REQUESTS" \
    --rps $RPS \
    --concurrency $CONCURRENCY \
    --max-tokens 2048 \
    --top-k 3 \
    --out-dir "$OUTPUT_DIR" \
    --include-trace \
    "${EXTRA_ARGS[@]}"
else
  NUM_REQUESTS="${NUM_REQUESTS:-500}"
  "$PYTHON_BIN" run.py \
    --dataset $DATASET_PATH \
    --num-requests $NUM_REQUESTS \
    --rps $RPS \
    --concurrency $CONCURRENCY \
    --max-iterations 10 \
    --temperature 1.0 \
    --max-tokens 2048 \
    --top-k 3 \
    --llm-engine "$LLM_ENGINE" \
    --llm-base-url "$LLM_INFER_BASE_URL" \
    --thunderagent-base-url "$THUNDERAGENT_BASE_URL" \
    --llm-model $MODEL \
    --retrieval-url http://127.0.0.1:$RETRIEVAL_PORT/api/v1/batch_search \
    --out-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}" \
    --include-trace
fi
