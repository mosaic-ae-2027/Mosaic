#!/bin/bash
# launch_embedder_server.sh — start the standalone embedder serving component.
#
# Phase 1: serves the query embedder (multilingual-e5-large) over a Unix domain
# socket (default) or TCP, faithfully reproducing the in-process faiss Encoder.
# Reused by the sidecar supervisor (Phase 3) and standalone mode.
#
# Usage:
#   bash scripts/launch_embedder_server.sh
#   EMBEDDER_UDS=/run/embedder/embed.sock EMBEDDER_DEVICE=cuda:0 \
#     bash scripts/launch_embedder_server.sh
#
# Every knob has an EMBEDDER_* env override (see embedder_server/__main__.py).

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
PYTHON_BIN="${PYTHON:-python}"

# ─── HF cache exports (inherited by the child) ───────────────────────────────
export HF_HOME="${HF_HOME:-/opt/mosaic-ae/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/opt/mosaic-ae/cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/opt/mosaic-ae/cache/huggingface/transformers}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# ─── repo on PYTHONPATH so `python -m embedder.server` resolves ──────────────
case ":${PYTHONPATH:-}:" in
    *":${REPO_ROOT}:"*) ;;
    *) export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

# ─── Defaults (every var overridable) ────────────────────────────────────────
export EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
export EMBEDDER_DEVICE="${EMBEDDER_DEVICE:-cuda:0}"
export EMBEDDER_DEVICES="${EMBEDDER_DEVICES:-}"
export EMBEDDER_POOLING="${EMBEDDER_POOLING:-mean}"
export EMBEDDER_MAX_LENGTH="${EMBEDDER_MAX_LENGTH:-512}"
export EMBEDDER_USE_FP16="${EMBEDDER_USE_FP16:-1}"
export EMBEDDER_LOG_LEVEL="${EMBEDDER_LOG_LEVEL:-info}"
UDS="${EMBEDDER_UDS:-/tmp/embedder/embed.sock}"

echo "[embedder_server] model=${EMBEDDER_MODEL_PATH} device=${EMBEDDER_DEVICE} devices=${EMBEDDER_DEVICES:-single} " \
     "pooling=${EMBEDDER_POOLING} fp16=${EMBEDDER_USE_FP16} uds=${UDS}" >&2

exec "$PYTHON_BIN" -m embedder.server --uds "$UDS"
