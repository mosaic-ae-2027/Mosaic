#!/bin/bash
# Initialize InfUMA budgets for one Faiss component and one KVCached component.
# The script always applies shrinking budget changes before expanding changes.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SOCKET_PATH="${INFUMA_SOCKET:-/tmp/infuma/infuma.sock}"
FAISS_NAME="${FAISS_NAME:-}"
KVCACHED_NAME="${KVCACHED_COMPONENT_NAME:-${KVCACHED_FULL_NAME:-}}"
FAISS_BUDGET="${FAISS_BUDGET:-${FAISS_INITIAL_BUDGET:-}}"
KVCACHED_BUDGET="${KVCACHED_BUDGET:-${KVCACHED_INITIAL_BUDGET:-}}"
TRACE_ROOT="${INFUMA_INIT_BUDGET_TRACE_ROOT:-${INFUMA_QUICKSTART_TRACE_ROOT:-${PROJECT_ROOT}/traces/infuma}}"
TRACE_DIR="${INFUMA_INIT_BUDGET_TRACE_DIR:-}"
REDIRECT_LOGS="${INFUMA_INIT_BUDGET_REDIRECT_LOGS:-true}"
SGLANG_URL="${SGLANG_URL:-${SGL_URL:-http://127.0.0.1:${SGLANG_PORT:-30000}}}"
SGLANG_FLUSH_CACHE="${SGLANG_FLUSH_CACHE:-true}"
SGLANG_FLUSH_TIMEOUT="${SGLANG_FLUSH_TIMEOUT:-30}"
SGLANG_FLUSH_SETTLE_SEC="${SGLANG_FLUSH_SETTLE_SEC:-1}"
DRY_RUN=""

_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

usage() {
    cat <<'EOF'
Initialize InfUMA budgets for exactly two components: one Faiss and one KVCached.
Shrinks are always applied before expansions.

Usage:
  init_budget.sh --faiss-budget SIZE --kv-budget SIZE [options]

Options:
  --socket PATH          InfUMA daemon socket (default: $INFUMA_SOCKET or /tmp/infuma/infuma.sock)
  --faiss-name NAME      Faiss component name (default: auto-detect unique faiss component)
  --kv-name NAME         KVCached component name (default: auto-detect unique kvcached component)
  --faiss-budget SIZE    Target Faiss budget, e.g. 8GB
  --kv-budget SIZE       Target KVCached budget, e.g. 20GB
  --trace-dir PATH       Post-init InfUMA observability directory
  --trace-root PATH      Parent directory for auto-created post-init logs
  --sgl-url URL          SGLang server root URL (default: http://127.0.0.1:8090)
  --skip-sgl-flush       Do not call SGLang /flush_cache before budget init
  --no-redirect-logs     Do not redirect InfUMA observability logs after init
  --dry-run              Print the ordered operations without applying them
  -h, --help             Show this help

Environment variables:
  INFUMA_SOCKET, FAISS_NAME, KVCACHED_COMPONENT_NAME, KVCACHED_FULL_NAME,
  FAISS_BUDGET, KVCACHED_BUDGET, FAISS_INITIAL_BUDGET, KVCACHED_INITIAL_BUDGET,
  INFUMA_INIT_BUDGET_TRACE_DIR, INFUMA_INIT_BUDGET_TRACE_ROOT,
  INFUMA_INIT_BUDGET_REDIRECT_LOGS, SGLANG_URL, SGL_URL, SGLANG_PORT,
  SGLANG_FLUSH_CACHE, SGLANG_FLUSH_TIMEOUT, SGLANG_FLUSH_SETTLE_SEC
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --socket)        SOCKET_PATH="$2"; shift 2 ;;
        --faiss-name)    FAISS_NAME="$2"; shift 2 ;;
        --kv-name)       KVCACHED_NAME="$2"; shift 2 ;;
        --faiss-budget)  FAISS_BUDGET="$2"; shift 2 ;;
        --kv-budget)     KVCACHED_BUDGET="$2"; shift 2 ;;
        --trace-dir)     TRACE_DIR="$2"; shift 2 ;;
        --trace-root)    TRACE_ROOT="$2"; shift 2 ;;
        --sgl-url)       SGLANG_URL="$2"; shift 2 ;;
        --skip-sgl-flush) SGLANG_FLUSH_CACHE="false"; shift ;;
        --no-redirect-logs) REDIRECT_LOGS="false"; shift ;;
        --dry-run)       DRY_RUN="true"; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               _error "Unknown option: $1"; usage; exit 1 ;;
    esac
done

_parse_size_bytes() {
    python3 - "$1" <<'PY'
import re
import sys

value = sys.argv[1].strip()
match = re.fullmatch(r"(\d+)\s*([KMGT]?B?|B)?", value, re.IGNORECASE)
if not match:
    raise SystemExit(f"invalid size: {value}")
number = int(match.group(1))
suffix = (match.group(2) or "B").upper()
multipliers = {
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
}
print(number * multipliers[suffix])
PY
}

_component_names_by_type() {
    local comp_type="$1"
    infuma component list --json --socket "$SOCKET_PATH" \
        | python3 -c '
import json
import sys

target = sys.argv[1]
components = json.load(sys.stdin)
for component in components:
    if component.get("type") == target:
        print(component.get("name", ""))
' "$comp_type"
}

_detect_unique_component() {
    local comp_type="$1"
    local names
    names="$(_component_names_by_type "$comp_type")"
    local count
    count="$(printf '%s\n' "$names" | sed '/^$/d' | wc -l)"
    if [ "$count" -ne 1 ]; then
        _error "Expected exactly one $comp_type component, found $count"
        if [ -n "$names" ]; then
            printf '%s\n' "$names" >&2
        fi
        return 1
    fi
    printf '%s\n' "$names" | sed '/^$/d'
}

_device_count_for_component() {
    local component="$1"
    infuma component list --json --socket "$SOCKET_PATH" \
        | python3 -c '
import json
import sys

target = sys.argv[1]
components = json.load(sys.stdin)
for component in components:
    if component.get("name") != target:
        continue
    # Try common shapes; component may expose device_ids directly or under a config dict.
    device_ids = (
        component.get("device_ids")
        or (component.get("config") or {}).get("device_ids")
        or (component.get("ipc_config") or {}).get("device_ids")
        or []
    )
    print(max(1, len(device_ids)))
    raise SystemExit(0)
print(1)
' "$component"
}

_current_budget_bytes() {
    # Returns the per-device elastic pool budget. `infuma memory stats --json`
    # exposes `desired_budget_bytes` as the SUM across managed devices, but
    # `infuma memory set-budget X SIZE` writes SIZE to every device's SHM.
    # Comparing user-supplied per-device target against the aggregate triggers
    # spurious shrinks (e.g. target=10GB vs current=20GB on a 2-GPU pool),
    # which hits the C++ pollLoop short-circuit when rawBudget == lastObserved
    # and times out with `target=0 status=PENDING`. Divide by device count to
    # restore per-device semantics.
    local component="$1"
    local dev_count
    dev_count="$(_device_count_for_component "$component")"
    [ -n "$dev_count" ] && [ "$dev_count" -ge 1 ] 2>/dev/null || dev_count=1
    infuma memory stats --component "$component" --json --socket "$SOCKET_PATH" \
        | python3 -c '
import json
import sys

dev_count = max(1, int(sys.argv[1]))
stats = json.load(sys.stdin)
for key in ("desired_budget_bytes", "elastic_budget_bytes", "total_bytes"):
    value = int(stats.get(key) or 0)
    if value > 0:
        print(value // dev_count)
        raise SystemExit(0)
raise SystemExit("could not read current budget")
' "$dev_count"
}

_format_gb() {
    python3 - "$1" <<'PY'
import sys
print(f"{int(sys.argv[1]) / (1024 ** 3):.2f}GB")
PY
}

_apply_budget() {
    local component="$1"
    local target_label="$2"
    local reason="$3"

    if [ -n "$DRY_RUN" ]; then
        _info "[dry-run][$reason] infuma memory set-budget $component $target_label --socket $SOCKET_PATH"
        return 0
    fi

    _info "[$reason] Setting $component budget to $target_label"
    infuma memory set-budget "$component" "$target_label" --socket "$SOCKET_PATH"
}

_flush_sglang_kvcache() {
    [ "$SGLANG_FLUSH_CACHE" = "true" ] || return 0

    local flush_url="${SGLANG_URL%/}/flush_cache"
    if [ -n "$DRY_RUN" ]; then
        _info "[dry-run] POST $flush_url"
        return 0
    fi

    _info "Flushing SGLang KV cache: POST $flush_url"
    python3 - "$flush_url" "$SGLANG_FLUSH_TIMEOUT" <<'PY'
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
timeout = float(sys.argv[2])
req = urllib.request.Request(
    url,
    data=b"{}",
    method="POST",
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read(200).decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise SystemExit(f"HTTP {resp.status}: {body}")
except urllib.error.HTTPError as exc:
    body = exc.read(200).decode("utf-8", errors="replace")
    raise SystemExit(f"HTTP {exc.code}: {body}")
except Exception as exc:
    raise SystemExit(str(exc))
PY
    if [ "$SGLANG_FLUSH_SETTLE_SEC" != "0" ]; then
        sleep "$SGLANG_FLUSH_SETTLE_SEC"
    fi
}

_redirect_infuma_logs() {
    [ "$REDIRECT_LOGS" = "true" ] || return 0

    if [ -z "$TRACE_DIR" ]; then
        TRACE_DIR="${TRACE_ROOT%/}/init-budget-$(date +%Y-%m-%d-%H-%M-%S)"
    fi

    local memory_log_path="${TRACE_DIR%/}/memory_stats.jsonl"
    local serving_log_path="${TRACE_DIR%/}/serving_stats.jsonl"

    if [ -n "$DRY_RUN" ]; then
        _info "[dry-run] redirect InfUMA observability logs to $TRACE_DIR via daemon RPC"
        return 0
    fi

    mkdir -p "$TRACE_DIR"
    _info "Redirecting InfUMA observability logs to $TRACE_DIR"
    local redirect_output
    if redirect_output=$(python3 - "$SOCKET_PATH" "$memory_log_path" "$serving_log_path" 2>&1 <<'PY'
import json
import socket
import sys

socket_path, memory_log_path, serving_log_path = sys.argv[1:4]
request = {
    "jsonrpc": "2.0",
    "method": "redirect_observability_logs",
    "params": {
        "memory_log_path": memory_log_path,
        "serving_log_path": serving_log_path,
    },
    "id": 1,
}

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
    sock.connect(socket_path)
    data = json.dumps(request).encode()
    sock.sendall(len(data).to_bytes(4, "big") + data)
    length = int.from_bytes(sock.recv(4), "big")
    payload = b""
    while len(payload) < length:
        chunk = sock.recv(length - len(payload))
        if not chunk:
            raise RuntimeError("daemon closed connection")
        payload += chunk

response = json.loads(payload.decode())
if "error" in response:
    raise SystemExit(response["error"].get("message", "redirect failed"))
PY
    ); then
        _info "InfUMA observability logs redirected"
        _info "Memory log:  $memory_log_path"
        _info "Serving log: $serving_log_path"
        return 0
    fi

    if [[ "$redirect_output" == *"Method not found"* ]]; then
        _warn "Running InfUMA daemon does not support runtime log redirection"
        _warn "Budget init has completed; observability logs remain on the daemon's current paths"
        _warn "Restart InfUMA with the updated code to enable automatic post-init log redirection"
        return 0
    fi

    _error "Failed to redirect InfUMA observability logs: $redirect_output"
    return 1
}

if [ -z "$FAISS_BUDGET" ] || [ -z "$KVCACHED_BUDGET" ]; then
    _error "Both --faiss-budget and --kv-budget are required"
    usage
    exit 1
fi

_flush_sglang_kvcache

if [ -z "$FAISS_NAME" ]; then
    FAISS_NAME="$(_detect_unique_component faiss)"
fi
if [ -z "$KVCACHED_NAME" ]; then
    KVCACHED_NAME="$(_detect_unique_component kvcached)"
fi

FAISS_TARGET_BYTES="$(_parse_size_bytes "$FAISS_BUDGET")"
KVCACHED_TARGET_BYTES="$(_parse_size_bytes "$KVCACHED_BUDGET")"
FAISS_CURRENT_BYTES="$(_current_budget_bytes "$FAISS_NAME")"
KVCACHED_CURRENT_BYTES="$(_current_budget_bytes "$KVCACHED_NAME")"

_info "Faiss:    $FAISS_NAME current=$(_format_gb "$FAISS_CURRENT_BYTES") target=$FAISS_BUDGET"
_info "KVCached: $KVCACHED_NAME current=$(_format_gb "$KVCACHED_CURRENT_BYTES") target=$KVCACHED_BUDGET"

# Tolerance: treat a target within this many bytes of current as "already at
# target". Matches the Faiss connector's _BUDGET_TARGET_TOLERANCE_BYTES (64 MiB)
# so a no-op set-budget never hits the C++ pollLoop short-circuit that publishes
# no status and times out.
BUDGET_TOLERANCE_BYTES=$((64 * 1024 * 1024))

shrink_ops=()
expand_ops=()

_faiss_delta=$(( FAISS_TARGET_BYTES - FAISS_CURRENT_BYTES ))
_faiss_abs=${_faiss_delta#-}
if [ "$_faiss_abs" -le "$BUDGET_TOLERANCE_BYTES" ]; then
    _info "Faiss budget within tolerance ($(_format_gb "$BUDGET_TOLERANCE_BYTES")); skipping"
elif [ "$_faiss_delta" -lt 0 ]; then
    shrink_ops+=("$FAISS_NAME|$FAISS_BUDGET")
else
    expand_ops+=("$FAISS_NAME|$FAISS_BUDGET")
fi

_kv_delta=$(( KVCACHED_TARGET_BYTES - KVCACHED_CURRENT_BYTES ))
_kv_abs=${_kv_delta#-}
if [ "$_kv_abs" -le "$BUDGET_TOLERANCE_BYTES" ]; then
    _info "KVCached budget within tolerance ($(_format_gb "$BUDGET_TOLERANCE_BYTES")); skipping"
elif [ "$_kv_delta" -lt 0 ]; then
    shrink_ops+=("$KVCACHED_NAME|$KVCACHED_BUDGET")
else
    expand_ops+=("$KVCACHED_NAME|$KVCACHED_BUDGET")
fi

if [ "${#expand_ops[@]}" -gt 0 ] && [ "${#shrink_ops[@]}" -eq 0 ]; then
    _warn "No shrinking operation is needed before expansion"
fi

for op in "${shrink_ops[@]}"; do
    IFS='|' read -r comp budget <<< "$op"
    _apply_budget "$comp" "$budget" "shrink-first"
done

for op in "${expand_ops[@]}"; do
    IFS='|' read -r comp budget <<< "$op"
    _apply_budget "$comp" "$budget" "expand-after-shrink"
done

_redirect_infuma_logs
_info "Budget initialization complete"
