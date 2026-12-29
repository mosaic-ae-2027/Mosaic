#!/usr/bin/env bash
# run_collect_trace.sh — Launch the BrowseComp-Plus trace collector with the
# e5 IVF retriever and the minimax-m2.5 LLM (via .env), wiring up the python
# 3.10 venv + AGInf-Mem heavy deps (faiss/torch/transformers) + CUDA libs.
#
# Usage:
#   bash trace/run_collect_trace.sh --query topics-qrels/queries.tsv \
#       --output-dir runs/e5_ivf/minimax_m2_5 --num-sessions 500 --num-threads 8
#
# Any extra flags are passed through to trace/collect_trace.py.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACE_PY="${TRACE_PY:-/opt/mosaic-ae/trace_venv/bin/python}"
AGINF_SP="${AGINF_SP:-/opt/mosaic-ae/AGInf-Mem/.venv/lib/python3.10/site-packages}"

# CUDA runtime libs ship inside the torch wheel (nvidia-* packages) + torch/lib.
NVLIBS="$(find "$AGINF_SP/nvidia" -name lib -type d 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="${NVLIBS}${AGINF_SP}/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${AGINF_SP}:${REPO_ROOT}:${PYTHONPATH:-}"

# Use local model weights only (e5 + Qwen3-0.6B snippet tokenizer must be cached).
export HF_HOME="${HF_HOME:-/opt/mosaic-ae/cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

exec "$TRACE_PY" "$REPO_ROOT/trace/collect_trace.py" \
    --searcher-type e5_ivf \
    "$@"
