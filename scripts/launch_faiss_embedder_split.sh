#!/bin/bash
# launch_faiss_embedder_split.sh — composed launcher for the serving split (mode B).
#
# Starts a standalone embedder server (launch_embedder_server.sh over UDS) and,
# once it is ready, starts the Faiss server (launch_faiss.sh) with
# FAISS_EMBEDDER_MODE=remote so its Encoder becomes a UDS client (no local model
# load). The sidecar supervisor binds both lifecycles (readiness gate, handshake,
# PDEATHSIG, teardown).
#
# Usage:
#   bash scripts/launch_faiss_embedder_split.sh --gpu --strategy naive --port 8011 [faiss args...]
#   EMBEDDER_DEVICE=cuda:0 FAISS_EMBEDDER_URL=unix:/tmp/embedder/embed.sock \
#     bash scripts/launch_faiss_embedder_split.sh --gpu ...
#
# All args after the script name are passed through to launch_faiss.sh.
# In particular, this wrapper deliberately does not duplicate Faiss's
# session-aware residency knobs.  ``--strategy ours`` is resolved by the
# downstream launcher into both session-aware victim selection and stable-swap
# onload; FAISS_STABLE_SWAP_ENABLED=false remains an explicit ablation.
# Consistency: EMBEDDER_USE_FP16 must match Faiss retrieval_use_fp16, EMBEDDER_
# POOLING=mean must match the index; the RemoteEmbedderClient handshake enforces it.

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# HF cache (shared with both children)
export HF_HOME="${HF_HOME:-/opt/mosaic-ae/cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# Embedder server placement + serving contract (must match the Faiss index).
export EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-${FAISS_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}}"
export EMBEDDER_DEVICE="${EMBEDDER_DEVICE:-cuda:0}"
export EMBEDDER_POOLING="${EMBEDDER_POOLING:-mean}"
export EMBEDDER_USE_FP16="${EMBEDDER_USE_FP16:-1}"
# The split launcher is the heterogeneous CMM deployment: the embedder owns a
# whole-weight budget domain and both weight CMMs receive AMS call identities.
# These hooks are local bookkeeping only; no GMM policy runs in either server.
export EMBEDDER_OFFLOAD="${EMBEDDER_OFFLOAD:-1}"
export EMBEDDER_OFFLOAD_SHM="${EMBEDDER_OFFLOAD_SHM:-1}"
export AMS_WEIGHT_TRACKING_ENABLE="${AMS_WEIGHT_TRACKING_ENABLE:-1}"
export AMS_EMBEDDER_COMPONENT_ID="${AMS_EMBEDDER_COMPONENT_ID:-embedder}"
export AMS_INDEX_COMPONENT_ID="${AMS_INDEX_COMPONENT_ID:-vector-index}"
# Publish Faiss MOCI counters for the local IVF stage only.  The standalone
# embedder publishes its own service counters; pipeline-scoped Faiss counters
# would otherwise charge embedding work twice in the global objective.
export FAISS_SERVING_SCOPE="${FAISS_SERVING_SCOPE:-index}"
UDS="${FAISS_EMBEDDER_URL:-unix:/tmp/embedder/embed.sock}"
SOCK="${UDS#unix:}"
export EMBEDDER_UDS="$SOCK"

# Remove a stale socket from a hard-killed previous run.
[ -S "$SOCK" ] && rm -f "$SOCK" 2>/dev/null || true

if [ -z "${PYTHON:-}" ] && [ -x /usr/bin/python3 ]; then
    PYTHON=/usr/bin/python3
fi
PYTHON_BIN="${PYTHON:-python}"
export PYTHON="$PYTHON_BIN"
export FAISS_REQUIRE_IN_TREE_BUILD="${FAISS_REQUIRE_IN_TREE_BUILD:-1}"

# Configure the same native runtime before the supervisor imports its HTTP
# client. The downstream launcher repeats this idempotently before importing
# Faiss itself.
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
# shellcheck source=faiss_runtime_env.sh
source "${SCRIPT_DIR}/faiss_runtime_env.sh"
faiss_configure_runtime "$REPO_ROOT" "$PYTHON_BIN"

echo "[split] embedder: model=${EMBEDDER_MODEL_PATH} dev=${EMBEDDER_DEVICE} fp16=${EMBEDDER_USE_FP16} uds=${SOCK}" >&2
echo "[split] faiss (remote client): $* " >&2

# The supervisor injects FAISS_EMBEDDER_MODE=remote + FAISS_EMBEDDER_URL into the
# downstream (faiss) env; launch_faiss.sh then arms the remote-client patch.
supervisor_args=(
    --embedder-arg=bash
    --embedder-arg="${SCRIPT_DIR}/launch_embedder_server.sh"
    --embedder-url "$UDS"
    --ready-timeout "${EMBEDDER_READY_TIMEOUT_S:-120}"
    --restart-policy "${EMBEDDER_RESTART_POLICY:-restart}"
    --downstream-arg=bash
    --downstream-arg="${SCRIPT_DIR}/launch_faiss.sh"
)
for arg in "$@"; do
    supervisor_args+=(--downstream-arg="$arg")
done
exec "$PYTHON_BIN" "${SCRIPT_DIR}/faiss_sidecar_supervisor.py" "${supervisor_args[@]}"
