#!/usr/bin/env bash
# =============================================================================
# start_thunderagent.sh — Launch the ThunderAgent program-aware proxy.
#
# ThunderAgent sits between evaluation clients and the underlying
# vLLM/SGLang server, doing program-aware KV-cache scheduling. Start the
# underlying inference server first (e.g. start_sglang_server_*.sh or
# start_vllm_server.sh), then run this script.
#
# Usage:
#   bash scripts/start_thunderagent.sh
#
# Environment overrides (or use .env):
#   LLM_ENGINE             vllm | sglang  (continuum NOT supported)
#   LLM_PORT               Underlying inference server port (default: 8000)
#   THUNDERAGENT_PORT      Port to expose ThunderAgent on (default: 8301)
#   THUNDERAGENT_HOST      Bind host (default: 0.0.0.0)
#   THUNDERAGENT_ROUTER    Router mode: tr | default (default: tr)
#   THUNDERAGENT_PROFILE_DIR  CSV profile output dir (default: /tmp/thunderagent_profiles)
#   THUNDERAGENT_BACKENDS  Override --backends entirely; comma-separated URLs
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Load .env if present ─────────────────────────────────────────────────────
for _candidate in \
    "$SCRIPT_DIR/../.env" \
    "$SCRIPT_DIR/.env"; do
    if [ -f "$_candidate" ]; then
        set -a
        # shellcheck source=/dev/null
        source "$_candidate"
        set +a
        break
    fi
done

LLM_ENGINE=${LLM_ENGINE:-sglang}
LLM_PORT=${LLM_PORT:-8000}
THUNDERAGENT_PORT=${THUNDERAGENT_PORT:-8301}
THUNDERAGENT_HOST=${THUNDERAGENT_HOST:-0.0.0.0}
THUNDERAGENT_ROUTER=${THUNDERAGENT_ROUTER:-tr}
THUNDERAGENT_PROFILE_DIR=${THUNDERAGENT_PROFILE_DIR:-/tmp/thunderagent_profiles}
# Backend-side metrics polling (GET /metrics on the underlying server). Disabled
# by default because sglang only serves /metrics when launched with
# --enable-metrics; otherwise it floods the log with 404s. Set =1 to enable.
THUNDERAGENT_METRICS=${THUNDERAGENT_METRICS:-1}

case "$LLM_ENGINE" in
    vllm|sglang|skyrl) ;;
    continuum)
        echo "[error] ThunderAgent does not support backend-type=continuum." >&2
        echo "        Set LLM_ENGINE=vllm or sglang, or run experiments without ThunderAgent." >&2
        exit 2
        ;;
    *)
        echo "[error] Unsupported LLM_ENGINE='$LLM_ENGINE' for ThunderAgent." >&2
        exit 2
        ;;
esac

BACKENDS=${THUNDERAGENT_BACKENDS:-"http://127.0.0.1:${LLM_PORT}"}

mkdir -p "$THUNDERAGENT_PROFILE_DIR"

echo "[thunderagent] backend-type=${LLM_ENGINE}  backends=${BACKENDS}"
echo "[thunderagent] listening on ${THUNDERAGENT_HOST}:${THUNDERAGENT_PORT}  router=${THUNDERAGENT_ROUTER}"
echo "[thunderagent] profile dir=${THUNDERAGENT_PROFILE_DIR}"
echo "[thunderagent] health check: curl http://127.0.0.1:${THUNDERAGENT_PORT}/health"

EXTRA_ARGS=()
case "$THUNDERAGENT_METRICS" in
    1|true|yes|on) EXTRA_ARGS+=(--metrics) ;;
esac

exec python -m ThunderAgent \
    --host "$THUNDERAGENT_HOST" \
    --port "$THUNDERAGENT_PORT" \
    --backend-type "$LLM_ENGINE" \
    --backends "$BACKENDS" \
    --router "$THUNDERAGENT_ROUTER" \
    --profile \
    --profile-dir "$THUNDERAGENT_PROFILE_DIR" \
    "${EXTRA_ARGS[@]}"
