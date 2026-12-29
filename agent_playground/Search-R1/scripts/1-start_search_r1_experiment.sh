#!/usr/bin/env bash
# =============================================================================
# 2-start_search_r1_experiment.sh — Batch Search-R1 replay experiments.
#
# Iterates over TRACE_DIRS × RPS_LIST, launching one replay experiment per
# combination with a 3-second gap between tasks.
#
# Usage:
#   bash scripts/2-start_search_r1_experiment.sh
#
# All other settings (MODEL, LLM_PORT, RETRIEVAL_PORT, LLM_ENGINE, etc.) are
# picked up from the environment or defaults inside run_test.sh.
# =============================================================================
set -euo pipefail

# ── Configuration: edit these two lists ───────────────────────────────────────

TRACE_DIRS=(
    "/share_data/mosaic-ae/projects/AGInf-Mem/data/Agent_test_trajectory/Search-R1/records-1.jsonl"
    # "/share_data/mosaic-ae/projects/AGInf-Mem/agent_playground/Search-R1/scripts/inference_test/results_sglang_SearchR1-nq_hotpotqa_train-qwen2.5-32b-em-grpo-v0.3_rps4/records-hotpotqa.jsonl"
    # "/share_data/mosaic-ae/projects/AGInf-Mem/agent_playground/Search-R1/scripts/inference_test/results_sglang_SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo_rps4/records.jsonl"
)

RPS_LIST=(
    -1
    8
    4
    2
    1
    0.5
    0.25
)

# ── Faiss Trace Configuration ─────────────────────────────────────────────────
FAISS_TRACE_ENABLED=${FAISS_TRACE_ENABLED:-1}
FAISS_TRACE_OUTPUT_DIR=${FAISS_TRACE_OUTPUT_DIR:-/share_data/mosaic-ae/projects/AGInf-Mem/traces/faiss}

# ── LLM Backend (can be overridden via env) ───────────────────────────────────
# Supported engines: vllm, sglang, continuum
LLM_ENGINE=${LLM_ENGINE:-sglang}

# ── ThunderAgent proxy (optional) ─────────────────────────────────────────────
# LLM_PROXY=thunderagent routes all chat/completions through ThunderAgent's
# program-aware scheduler. Start it first via scripts/start_thunderagent.sh.
LLM_PROXY=${LLM_PROXY:-none}                       # none | thunderagent
THUNDERAGENT_PORT=${THUNDERAGENT_PORT:-8301}
THUNDERAGENT_BASE_URL=${THUNDERAGENT_BASE_URL:-http://127.0.0.1:${THUNDERAGENT_PORT}}
if [[ "$LLM_PROXY" == "thunderagent" ]]; then
  if [[ "$LLM_ENGINE" == "continuum" ]]; then
    echo "[error] LLM_PROXY=thunderagent is incompatible with LLM_ENGINE=continuum" >&2
    exit 2
  fi
  echo "[thunderagent] proxy=on  base_url=${THUNDERAGENT_BASE_URL}"
  echo "[thunderagent] make sure ThunderAgent is already running (scripts/start_thunderagent.sh)"
fi
export LLM_PROXY THUNDERAGENT_PORT THUNDERAGENT_BASE_URL

# ── Defaults (can be overridden via env) ──────────────────────────────────────
GAP_SECONDS=${GAP_SECONDS:-5}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_SCRIPT="${SCRIPT_DIR}/inference_test/run_test.sh"
RUN_DIR="$(dirname "$RUN_SCRIPT")"

# ── Validate run script exists ────────────────────────────────────────────────
if [ ! -f "$RUN_SCRIPT" ]; then
    echo "[error] run_test.sh not found at: $RUN_SCRIPT" >&2
    exit 1
fi

# ── Helper: rotate Faiss trace file before each experiment ────────────────────
_rotate_faiss_traces() {
    local url="${RETRIEVAL_SERVER_URL:-http://localhost:8011}"
    local basename="$1"
    echo "[trace] Rotating Faiss traces to basename=${basename} ..."
    curl -sf -X POST "${url}/api/v1/rotate_traces" \
        -H "Content-Type: application/json" \
        -d "{\"basename\":\"${basename}\"}" || echo "[trace] warning: rotate endpoint unavailable"
}

# ── Run experiments ───────────────────────────────────────────────────────────
total=$((${#TRACE_DIRS[@]} * ${#RPS_LIST[@]}))
current=0

for trace_dir in "${TRACE_DIRS[@]}"; do
    trace_basename=$(basename "${trace_dir}" .jsonl)
    for rps in "${RPS_LIST[@]}"; do
        current=$((current + 1))
        echo "========================================"
        echo "[experiment] ${current}/${total}  trace=${trace_dir}  rps=${rps}"
        echo "========================================"

        # Rotate Faiss trace file for this experiment
        _rotate_faiss_traces "searchr1_${trace_basename}_rps${rps}"

        REPLAY_RECORDS="$trace_dir" \
        RPS="$rps" \
        RETRIEVAL_PORT=8012 \
        LLM_ENGINE="$LLM_ENGINE" \
        LLM_PROXY="$LLM_PROXY" \
        THUNDERAGENT_PORT="$THUNDERAGENT_PORT" \
        THUNDERAGENT_BASE_URL="$THUNDERAGENT_BASE_URL" \
        REPLAY_NO_THINKING="${REPLAY_NO_THINKING:-0}" \
        bash -c "cd '$RUN_DIR' && bash '$RUN_SCRIPT'"

        if [ "$current" -lt "$total" ]; then
            echo "[experiment] waiting ${GAP_SECONDS}s before next task ..."
            sleep "$GAP_SECONDS"
        fi
    done
done

echo ""
echo "[experiment] All ${total} experiments completed."
