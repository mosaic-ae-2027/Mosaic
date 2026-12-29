#!/usr/bin/env bash
# run_collect_resilient.sh — Run a collection to completion, auto-restarting the
# (resumable) collector if the process dies silently (transient API drops have
# been observed to kill the process with no traceback). Collection resumes from
# records.jsonl each restart, so no work is lost.
#
# Usage: bash trace/run_collect_resilient.sh --target N --output-dir DIR [collector args...]
#   --target N   : stop once records.jsonl has N lines (required)
#   remaining args are passed straight to trace/run_collect_trace.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TARGET=""
OUT_DIR=""
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --output-dir) OUT_DIR="$2"; PASS_ARGS+=("$1" "$2"); shift 2 ;;
    *) PASS_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$TARGET" || -z "$OUT_DIR" ]]; then
  echo "[resilient] need --target N and --output-dir DIR" >&2; exit 2
fi

REC="$OUT_DIR/records.jsonl"
MAX_RESTARTS=30
attempt=0
while :; do
  have=$(wc -l < "$REC" 2>/dev/null || echo 0)
  if [[ "$have" -ge "$TARGET" ]]; then
    echo "[resilient] reached target: $have/$TARGET"; break
  fi
  attempt=$((attempt+1))
  if [[ "$attempt" -gt "$MAX_RESTARTS" ]]; then
    echo "[resilient] gave up after $MAX_RESTARTS restarts at $have/$TARGET" >&2; break
  fi
  echo "[resilient] attempt $attempt: have $have/$TARGET, (re)launching collector ..."
  bash "$REPO_ROOT/trace/run_collect_trace.sh" "${PASS_ARGS[@]}"
  echo "[resilient] collector exited (code $?); checking progress ..."
  sleep 3
done
