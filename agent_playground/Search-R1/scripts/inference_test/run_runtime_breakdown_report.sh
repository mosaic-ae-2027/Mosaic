#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEARCH_R1_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SEARCH_R1_DIR/../.." && pwd)"

OUT_DIR="${OUT_DIR:-$SEARCH_R1_DIR/docs/runtime_reports}"
OUT_PREFIX="${OUT_PREFIX:-runtime_breakdown_$(date -u +%Y%m%d_%H%M%S)}"

RECORDS_GLOBS=()
FAISS_GLOBS=()
INFUMA_TRACE="${INFUMA_TRACE:-}"

usage() {
  cat <<'EOF'
Usage:
  run_runtime_breakdown_report.sh [options]

Options:
  --records-glob PATTERN   Search-R1 records.jsonl glob/path. Repeatable.
  --faiss-glob PATTERN     Faiss JSONL trace glob/path. Repeatable.
  --infuma-trace PATH      InfUMA trace directory or memory_stats.jsonl path.
  --out-dir DIR            Output directory. Default: docs/runtime_reports.
  --out-prefix NAME        Output basename without extension.
  -h, --help               Show this help.

Environment:
  OUT_DIR, OUT_PREFIX, INFUMA_TRACE may also be set.

If no --records-glob is passed, the script uses:
  scripts/inference_test/results_*/records.jsonl
  scripts/inference_test/ours/*/records.jsonl
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --records-glob)
      RECORDS_GLOBS+=("$2")
      shift 2
      ;;
    --faiss-glob)
      FAISS_GLOBS+=("$2")
      shift 2
      ;;
    --infuma-trace)
      INFUMA_TRACE="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --out-prefix)
      OUT_PREFIX="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ${#RECORDS_GLOBS[@]} -eq 0 ]]; then
  RECORDS_GLOBS+=("$SCRIPT_DIR/results_*/records.jsonl")
  RECORDS_GLOBS+=("$SCRIPT_DIR/ours/*/records.jsonl")
fi

ANALYZER="$SCRIPT_DIR/analyze_runtime_breakdown.py"
OUT_MD="$OUT_DIR/${OUT_PREFIX}.md"
OUT_JSON="$OUT_DIR/${OUT_PREFIX}.json"

ARGS=()
for pattern in "${RECORDS_GLOBS[@]}"; do
  ARGS+=(--records-glob "$pattern")
done
for pattern in "${FAISS_GLOBS[@]}"; do
  ARGS+=(--faiss-glob "$pattern")
done
if [[ -n "$INFUMA_TRACE" ]]; then
  ARGS+=(--infuma-trace "$INFUMA_TRACE")
fi

python3 "$ANALYZER"   "${ARGS[@]}"   --out-md "$OUT_MD"   --out-json "$OUT_JSON"

echo "Wrote:"
echo "  $OUT_MD"
echo "  $OUT_JSON"
