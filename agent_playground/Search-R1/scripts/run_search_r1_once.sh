#!/usr/bin/env bash
set -euo pipefail

# Unified launcher for Search-R1 inference/replay.
# It forwards user-friendly CLI args to scripts/inference_test/run_test.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TEST_SH="${SCRIPT_DIR}/inference_test/run_test.sh"

RUN_TEST_DIR="$(dirname "${RUN_TEST_SH}")"

if [[ ! -f "${RUN_TEST_SH}" ]]; then
  echo "[error] run_test.sh not found: ${RUN_TEST_SH}" >&2
  exit 2
fi

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_search_r1_once.sh [options]

Required:
  --model MODEL_NAME_OR_PATH          LLM model passed to run.py (--llm-model)

Replay mode (default):
  --replay-records PATH               Input records.jsonl with trace_turns

Dataset mode (new trace generation):
  --dataset PATH                      Input dataset JSON path
  --no-replay                         Force dataset mode (clear REPLAY_RECORDS)

Ports / engine:
  --llm-port PORT                     LLM OpenAI-compatible service port (default: 8000)
  --retrieval-port PORT               Retrieval service port (default: 8011)
  --llm-engine ENGINE                 sglang | vllm | continuum | openai | auto

Load / output:
  --rps FLOAT                         Request rate, -1 means offline burst (default: 1)
  --concurrency INT                   Concurrency (default: 128)
  --num-requests INT                  Num requests (dataset) / replay rows (replay) (default: 100)
  --out-dir DIR                       Output dir for records.jsonl + summary.json

Flags:
  --thunderagent                      Route to ThunderAgent proxy
  --thunderagent-port PORT            ThunderAgent port (default: 8301)
  --flush-cache                       Flush a pre-existing engine before replay
  --skip-flush-cache                  Do not flush (default; use for fresh engines)
  --stop-on-mismatch                  Replay: stop current request on first mismatch
  --disable-include-trace             Disable trace fields in output
  -h, --help                          Show this help

Examples:
  # Replay with explicit ports/model
  bash scripts/run_search_r1_once.sh \
    --model Qwen/Qwen3-32B \
    --replay-records /path/to/records-1.jsonl \
    --llm-engine sglang \
    --llm-port 30000 \
    --retrieval-port 8011 \
    --rps 2 --concurrency 256

  # Dataset mode: generate new traces from dataset
  bash scripts/run_search_r1_once.sh \
    --model Qwen/Qwen3-32B \
    --dataset /path/to/dataset.json \
    --no-replay \
    --llm-port 30000 --retrieval-port 8011 \
    --num-requests 200 --rps 1
EOF
}
MODEL="/share_data/public_models/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
# MODEL="/share_data/public_models/SearchR1-nq_hotpotqa_train-qwen2.5-32b-em-grpo-v0.3"
DATASET_PATH="/share_data/public_data/FlashRAG_datasets/hotpotqa/dev.jsonl"
REPLAY_RECORDS="/share_data/mosaic-ae/projects/AGInf-Mem/data/Agent_test_trajectory/Search-R1/hotpotqa-2.jsonl"
USE_REPLAY=0

LLM_PORT=8090
RETRIEVAL_PORT=8011
LLM_ENGINE="sglang"

RPS="4"
CONCURRENCY="128"
NUM_REQUESTS="500"
OUTPUT_DIR=""

LLM_PROXY="none"
THUNDERAGENT_PORT="8301"
REPLAY_STOP_ON_MISMATCH="0"
INCLUDE_TRACE="1"
# A fresh engine already has an empty cache. Keeping cache reset in the
# orchestration layer avoids racing SGLang's optional delayed self-warmup.
FLUSH_CACHE_BEFORE_RUN="${FLUSH_CACHE_BEFORE_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || { echo "[error] --model requires a value" >&2; exit 2; }
      MODEL="$2"
      shift 2
      ;;
    --dataset)
      [[ $# -ge 2 ]] || { echo "[error] --dataset requires a value" >&2; exit 2; }
      DATASET_PATH="$2"
      shift 2
      ;;
    --replay-records)
      [[ $# -ge 2 ]] || { echo "[error] --replay-records requires a value" >&2; exit 2; }
      REPLAY_RECORDS="$2"
      USE_REPLAY=1
      shift 2
      ;;
    --no-replay)
      USE_REPLAY=0
      shift
      ;;
    --llm-port)
      [[ $# -ge 2 ]] || { echo "[error] --llm-port requires a value" >&2; exit 2; }
      LLM_PORT="$2"
      shift 2
      ;;
    --retrieval-port)
      [[ $# -ge 2 ]] || { echo "[error] --retrieval-port requires a value" >&2; exit 2; }
      RETRIEVAL_PORT="$2"
      shift 2
      ;;
    --llm-engine)
      [[ $# -ge 2 ]] || { echo "[error] --llm-engine requires a value" >&2; exit 2; }
      LLM_ENGINE="$2"
      shift 2
      ;;
    --rps)
      [[ $# -ge 2 ]] || { echo "[error] --rps requires a value" >&2; exit 2; }
      RPS="$2"
      shift 2
      ;;
    --concurrency)
      [[ $# -ge 2 ]] || { echo "[error] --concurrency requires a value" >&2; exit 2; }
      CONCURRENCY="$2"
      shift 2
      ;;
    --num-requests)
      [[ $# -ge 2 ]] || { echo "[error] --num-requests requires a value" >&2; exit 2; }
      NUM_REQUESTS="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "[error] --out-dir requires a value" >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --thunderagent)
      LLM_PROXY="thunderagent"
      shift
      ;;
    --thunderagent-port)
      [[ $# -ge 2 ]] || { echo "[error] --thunderagent-port requires a value" >&2; exit 2; }
      THUNDERAGENT_PORT="$2"
      shift 2
      ;;
    --flush-cache)
      FLUSH_CACHE_BEFORE_RUN="1"
      shift
      ;;
    --skip-flush-cache)
      FLUSH_CACHE_BEFORE_RUN="0"
      shift
      ;;
    --stop-on-mismatch)
      REPLAY_STOP_ON_MISMATCH="1"
      shift
      ;;
    --disable-include-trace)
      INCLUDE_TRACE="0"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[error] unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "[error] --model is required" >&2
  usage
  exit 2
fi

if [[ "${USE_REPLAY}" == "0" && -z "${DATASET_PATH}" ]]; then
  echo "[error] dataset mode requires --dataset PATH" >&2
  exit 2
fi

if [[ "${USE_REPLAY}" == "1" && -z "${REPLAY_RECORDS}" ]]; then
  echo "[error] replay mode requires --replay-records PATH" >&2
  exit 2
fi

if ! [[ "${LLM_PORT}" =~ ^[0-9]+$ ]]; then
  echo "[error] --llm-port must be an integer: ${LLM_PORT}" >&2
  exit 2
fi
if ! [[ "${RETRIEVAL_PORT}" =~ ^[0-9]+$ ]]; then
  echo "[error] --retrieval-port must be an integer: ${RETRIEVAL_PORT}" >&2
  exit 2
fi
if ! [[ "${THUNDERAGENT_PORT}" =~ ^[0-9]+$ ]]; then
  echo "[error] --thunderagent-port must be an integer: ${THUNDERAGENT_PORT}" >&2
  exit 2
fi
if ! [[ "${NUM_REQUESTS}" =~ ^-?[0-9]+$ ]]; then
  echo "[error] --num-requests must be an integer: ${NUM_REQUESTS}" >&2
  exit 2
fi

case "${LLM_ENGINE}" in
  auto|openai|sglang|vllm|continuum) ;;
  *)
    echo "[error] --llm-engine must be one of: auto/openai/sglang/vllm/continuum" >&2
    exit 2
    ;;
esac

if [[ "${USE_REPLAY}" == "1" && ! -f "${REPLAY_RECORDS}" ]]; then
  echo "[error] replay records file not found: ${REPLAY_RECORDS}" >&2
  exit 2
fi
if [[ "${USE_REPLAY}" == "0" && ! -f "${DATASET_PATH}" ]]; then
  echo "[error] dataset file not found: ${DATASET_PATH}" >&2
  exit 2
fi

if [[ "${LLM_PROXY}" == "thunderagent" ]]; then
  THUNDERAGENT_BASE_URL="http://127.0.0.1:${THUNDERAGENT_PORT}"
else
  THUNDERAGENT_BASE_URL=""
fi

echo "========== Search-R1 Launcher =========="
echo "MODE            : $([[ "${USE_REPLAY}" == "1" ]] && echo "replay" || echo "dataset")"
echo "MODEL           : ${MODEL}"
echo "LLM_ENGINE      : ${LLM_ENGINE}"
echo "LLM_PORT        : ${LLM_PORT}"
echo "RETRIEVAL_PORT  : ${RETRIEVAL_PORT}"
echo "RPS             : ${RPS}"
echo "CONCURRENCY     : ${CONCURRENCY}"
echo "NUM_REQUESTS    : ${NUM_REQUESTS}"
echo "OUTPUT_DIR      : ${OUTPUT_DIR:-<auto>}"
if [[ "${USE_REPLAY}" == "1" ]]; then
  echo "REPLAY_RECORDS  : ${REPLAY_RECORDS}"
  echo "STOP_ON_MISMATCH: ${REPLAY_STOP_ON_MISMATCH}"
else
  echo "DATASET_PATH    : ${DATASET_PATH}"
fi
echo "INCLUDE_TRACE   : ${INCLUDE_TRACE}"
echo "LLM_PROXY       : ${LLM_PROXY}"
echo "========================================"

export LLM_PORT
export RETRIEVAL_PORT
export MODEL
export LLM_ENGINE
export RPS
export CONCURRENCY
export NUM_REQUESTS
export REPLAY_STOP_ON_MISMATCH
export FLUSH_CACHE_BEFORE_RUN
export LLM_PROXY
export THUNDERAGENT_PORT
export THUNDERAGENT_BASE_URL

if [[ -n "${OUTPUT_DIR}" ]]; then
  export OUTPUT_DIR
fi

if [[ "${INCLUDE_TRACE}" == "0" ]]; then
  # run_test.sh always passes --include-trace, so for full control users should
  # run run.py directly. Here we keep behavior explicit.
  echo "[warn] run_test.sh always enables --include-trace; this flag is informative only." >&2
fi

if [[ "${USE_REPLAY}" == "1" ]]; then
  export REPLAY_RECORDS
else
  export REPLAY_RECORDS=""
  export DATASET_PATH
fi

(
  cd "${RUN_TEST_DIR}"
  bash "${RUN_TEST_SH}"
)
