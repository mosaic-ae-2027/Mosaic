#!/usr/bin/env bash
# run_faiss_server.sh — Launch the BrowseComp-Plus /retrieve server with the
# e5 IVF searcher, wiring the python3.10 venv + AGInf heavy deps + CUDA libs.
# Used as a replay target for trace/replay_trace.py --protocol retrieve.
#
# Usage: bash trace/run_faiss_server.sh [--port 8001] [extra collect args...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACE_PY="${TRACE_PY:-/opt/mosaic-ae/trace_venv/bin/python}"
AGINF_SP="${AGINF_SP:-/opt/mosaic-ae/AGInf-Mem/.venv/lib/python3.10/site-packages}"

NVLIBS="$(find "$AGINF_SP/nvidia" -name lib -type d 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="${NVLIBS}${AGINF_SP}/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${AGINF_SP}:${REPO_ROOT}:${REPO_ROOT}/searcher:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/opt/mosaic-ae/cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

exec "$TRACE_PY" "$REPO_ROOT/searcher/search_r1_server.py" \
    --searcher-type e5_ivf \
    "$@"
