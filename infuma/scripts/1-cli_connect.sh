#!/bin/bash
# InfUMA CLI — daemon startup, multi-component registration & strategy configuration
#
# Usage:
#   cli_connect.sh <command> [options]
#
# Commands:
#   start              Start InfUMA daemon
#   register           Register a component (Faiss or KVCached) with InfUMA
#   strategy           Configure allocation strategy & trigger rebalance
#   status             Show daemon, component, and memory status
#   stop               Stop InfUMA daemon
#   quickstart         All-in-one: start + register Faiss + register KVCached
#
# Environment variables (override defaults):
#   INFUMA_SOCKET          Unix socket path        (default: /tmp/infuma/infuma.sock)
#   FAISS_NAME             Faiss component name     (default: faiss-index-0)
#   FAISS_DEVICE_IDS       Comma-separated GPU IDs  (default: 0)
#   FAISS_PRIORITY         Priority tier             (default: high)
#   FAISS_MIN_MEM          Min memory guarantee      (default: 2GB)
#   FAISS_MAX_MEM          Max memory limit          (default: 16GB)
#   KVCACHED_NAME          KVCached component name   (default: kvcached-0)
#   KVCACHED_BACKEND       LLM backend: SGLang|vLLM  (default: SGLang)
#   KVCACHED_TP_SIZE       Tensor parallel size       (default: 1)
#   KVCACHED_IPC_NAME      IPC segment name           (default: auto-detect)
#   KVCACHED_DEVICE_IDS    Comma-separated GPU IDs    (default: 0)
#   KVCACHED_PRIORITY      Priority tier               (default: normal)
#   KVCACHED_MIN_MEM       Min memory guarantee        (default: 4GB)
#   KVCACHED_MAX_MEM       Max memory limit            (default: 32GB)
#   INFUMA_STRATEGY        Allocation strategy         (default: cooperative)
#   MEMORY_LOG             Enable memory logging       (default: false)
#   MEMORY_LOG_INTERVAL    Log interval (seconds)      (default: 5.0)

set -euo pipefail

# ─── Defaults ────────────────────────────────────────────────────────────────
SOCKET_PATH="${INFUMA_SOCKET:-/tmp/infuma/infuma.sock}"
FAISS_NAME="${FAISS_NAME:-faiss-index-0}"
FAISS_DEVICE_IDS="${FAISS_DEVICE_IDS:-0}"
FAISS_PRIORITY="${FAISS_PRIORITY:-high}"
FAISS_MIN_MEM="${FAISS_MIN_MEM:-2GB}"  # NOTE: 2GB is the minimum memory guarantee for Faiss(TemporaryMemoryBuffer).
FAISS_MAX_MEM="${FAISS_MAX_MEM:-16GB}"
STRATEGY="${INFUMA_STRATEGY:-cooperative}"
MEMORY_LOG="${MEMORY_LOG:-false}"
MEMORY_LOG_INTERVAL="${MEMORY_LOG_INTERVAL:-5.0}"

# ─── KVCached Defaults ───────────────────────────────────────────────────────
KVCACHED_NAME="${KVCACHED_NAME:-kvcached-0}"
KVCACHED_BACKEND="${KVCACHED_BACKEND:-SGLang}"
KVCACHED_TP_SIZE="${KVCACHED_TP_SIZE:-1}"
KVCACHED_IPC_NAME="${KVCACHED_IPC_NAME:-}"        # auto-detect if empty
KVCACHED_DEVICE_IDS="${KVCACHED_DEVICE_IDS:-0}"
KVCACHED_PRIORITY="${KVCACHED_PRIORITY:-normal}"
KVCACHED_MIN_MEM="${KVCACHED_MIN_MEM:-4GB}"
KVCACHED_MAX_MEM="${KVCACHED_MAX_MEM:-32GB}"

# ─── Logging helpers ─────────────────────────────────────────────────────────
_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

# Build repeated --device-ids flags for Typer CLI (which expects one flag per value).
# Usage: cmd $(_device_ids_flags "0 1 2")  ->  --device-ids 0 --device-ids 1 --device-ids 2
_device_ids_flags() {
    local ids="$1"
    local flags=""
    for id in $ids; do
        flags+=" --device-ids $id"
    done
    echo "$flags"
}

# ─── Usage ───────────────────────────────────────────────────────────────────
usage() {
    cat <<'EOF'
InfUMA CLI — daemon startup, multi-component registration & strategy configuration

Usage: cli_connect.sh <command> [options]

Commands:
  start              Start InfUMA daemon
  register           Register a component (Faiss or KVCached) with InfUMA
  strategy           Configure allocation strategy & trigger rebalance
  status             Show daemon, component, and memory status
  stop               Stop InfUMA daemon
  quickstart         All-in-one: start + register Faiss + register KVCached

Options for 'start':
  --socket PATH             Unix socket path (default: $INFUMA_SOCKET)
  --memory-log              Enable memory capacity logging
  --memory-log-interval N   Memory log interval in seconds (default: 5.0)

Options for 'register':
  --type TYPE               Component type: faiss|kvcached (default: faiss)
  --name NAME               Component name (default: $FAISS_NAME or $KVCACHED_NAME)
  --device-ids IDS          Comma-separated GPU device IDs
  --priority TIER           Priority: critical|high|normal|low
  --min-mem SIZE            Min memory guarantee, e.g. 4GB
  --max-mem SIZE            Max memory limit, e.g. 16GB
  --backend NAME            LLM backend: sglang|vllm (kvcached, default: SGLang)
  --tp-size N               Tensor parallel size (kvcached, default: 1)
  --ipc-name NAME           KVCached IPC segment name (auto-detect if empty)

Options for 'strategy':
  --strategy NAME           Strategy: cooperative|priority|proportional (default: $INFUMA_STRATEGY)
  --dry-run                 Preview rebalance plan without executing
  --execute                 Execute rebalance (override --dry-run)
  --budget COMP SIZE        Set memory budget for a single component

Options for 'quickstart':
  Faiss options:
    --name, --device-ids, --priority, --min-mem, --max-mem
  KVCached options (registration attempted by default):
    --kv-name NAME            Component name (default: $KVCACHED_NAME)
    --kv-backend NAME         LLM backend: sglang|vllm (default: SGLang)
    --kv-tp-size N            Tensor parallel size (default: 1)
    --kv-ipc-name NAME        IPC segment name (auto-detect if empty)
    --kv-device-ids IDS       GPU device IDs
    --kv-priority TIER        Priority (default: normal)
    --kv-min-mem SIZE         Min memory (default: 4GB)
    --kv-max-mem SIZE         Max memory (default: 32GB)
    --no-kvcached             Skip KVCached registration
  Daemon options:
    --memory-log, --memory-log-interval

Common:
  --socket PATH             Override socket path for any subcommand
  -h, --help                Show this help

Environment variables:
  INFUMA_SOCKET, FAISS_NAME, FAISS_DEVICE_IDS, FAISS_PRIORITY,
  FAISS_MIN_MEM, FAISS_MAX_MEM,
  KVCACHED_NAME, KVCACHED_BACKEND, KVCACHED_TP_SIZE, KVCACHED_IPC_NAME,
  KVCACHED_DEVICE_IDS, KVCACHED_PRIORITY, KVCACHED_MIN_MEM, KVCACHED_MAX_MEM,
  INFUMA_STRATEGY, MEMORY_LOG, MEMORY_LOG_INTERVAL
EOF
}

# ─── Wait for daemon readiness ───────────────────────────────────────────────
wait_for_daemon() {
    local max_attempts="${1:-15}"
    local attempt=0
    _info "Waiting for daemon to be ready..."
    while [ "$attempt" -lt "$max_attempts" ]; do
        if infuma daemon status --socket "$SOCKET_PATH" >/dev/null 2>&1; then
            _info "Daemon is ready"
            return 0
        fi
        attempt=$((attempt + 1))
        sleep 1
    done
    _error "Daemon did not become ready after ${max_attempts}s"
    return 1
}

# ─── KVCached IPC auto-detection ─────────────────────────────────────────────
detect_kvcached_ipc_names() {
    # Scan /dev/shm for MemInfoStruct-sized files matching kvcached_* pattern.
    # MemInfoStruct.SHM_SIZE == 24 bytes (3 x int64).
    # Mirrors kvcached/cli/kvtop.py:_detect_kvcache_ipc_names() in pure bash.
    local candidates=()
    for f in /dev/shm/kvcached_*; do
        [ -f "$f" ] || continue
        local bname
        bname=$(basename "$f")
        # Skip non-MemInfo segments (hotness control, serving info)
        [[ "$bname" == *_hotness_ctrl ]] && continue
        [[ "$bname" == *serving_info* ]] && continue
        # MemInfoStruct.SHM_SIZE == 24 bytes
        local fsize
        fsize=$(stat -c%s "$f" 2>/dev/null || echo "0")
        [ "$fsize" -eq 24 ] 2>/dev/null || continue
        candidates+=("$bname")
    done
    if [ ${#candidates[@]} -eq 0 ]; then
        return 0
    fi
    printf '%s\n' "${candidates[@]}" | sort
}

select_kvcached_ipc_name() {
    # Auto-detect kvcached IPC segments and prompt if multiple found.
    # Returns one IPC name per line (may be multiple if user selects "all").
    local ipc_names
    ipc_names=$(detect_kvcached_ipc_names)
    if [ -z "$ipc_names" ]; then
        _warn "No kvcached IPC segments found in /dev/shm/"
        return 1
    fi

    local count
    count=$(echo "$ipc_names" | wc -l)

    if [ "$count" -eq 1 ]; then
        echo "$ipc_names"
        return 0
    fi

    # Multiple segments — prompt user to select
    _info "Multiple kvcached IPC segments detected:"
    local i=1
    while IFS= read -r name; do
        echo "  [$i] $name"
        i=$((i + 1))
    done <<< "$ipc_names"
    echo "  [a] All of the above"
    echo ""
    read -rp "Select (1-${count}/a): " choice

    if [ "$choice" = "a" ]; then
        echo "$ipc_names"
        return 0
    fi

    local selected
    selected=$(echo "$ipc_names" | sed -n "${choice}p")
    if [ -n "$selected" ]; then
        echo "$selected"
        return 0
    fi

    _error "Invalid selection: $choice"
    return 1
}

# ─── Faiss MemInfo SHM auto-detection ─────────────────────────────────────────
detect_faiss_meminfo_shms() {
    # Scan /dev/shm for Faiss MemInfo SHM matching faiss_gpu_pool_meminfo_*.
    # Layouts: 24 B legacy, 32 B (+MUB), 56 B full MemInfoBlock (MemoryPoolIPC.h).
    # Returns space-separated device IDs (sorted), or empty string if none found.
    local candidates=()
    for f in /dev/shm/faiss_gpu_pool_meminfo_*; do
        [ -f "$f" ] || continue
        local bname
        bname=$(basename "$f")
        local fsize
        fsize=$(stat -c%s "$f" 2>/dev/null || echo "0")
        { [ "$fsize" -eq 24 ] || [ "$fsize" -eq 32 ] || [ "$fsize" -eq 56 ]; } 2>/dev/null || continue
        # Extract device ID from suffix: faiss_gpu_pool_meminfo_0 -> 0
        local dev_id="${bname##faiss_gpu_pool_meminfo_}"
        [[ "$dev_id" =~ ^[0-9]+$ ]] || continue
        candidates+=("$dev_id")
    done
    if [ ${#candidates[@]} -eq 0 ]; then
        return 0
    fi
    printf '%s\n' "${candidates[@]}" | sort -n | tr '\n' ' ' | sed 's/ $//'
}

# ─── cmd: start ──────────────────────────────────────────────────────────────
cmd_start() {
    local memory_log="$MEMORY_LOG"
    local memory_log_interval="$MEMORY_LOG_INTERVAL"

    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)           SOCKET_PATH="$2"; shift 2 ;;
            --memory-log)       memory_log="true"; shift ;;
            --memory-log-interval) memory_log_interval="$2"; shift 2 ;;
            -h|--help)          usage; exit 0 ;;
            *)                  _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    _info "=== Starting InfUMA Daemon ==="
    _info "Socket: $SOCKET_PATH"

    # Stop existing daemon if running
    if infuma daemon status --socket "$SOCKET_PATH" >/dev/null 2>&1; then
        _warn "Daemon already running, stopping it first..."
        infuma daemon stop --socket "$SOCKET_PATH" 2>/dev/null || true
        sleep 1
    fi

    # Build daemon start command
    local daemon_cmd="infuma daemon start --socket \"$SOCKET_PATH\""
    if [ "$memory_log" = "true" ]; then
        daemon_cmd="$daemon_cmd --memory-log --memory-log-interval $memory_log_interval"
        _info "Memory logging enabled (interval: ${memory_log_interval}s)"
    fi

    # Start daemon in background
    eval "$daemon_cmd" &
    local daemon_pid=$!
    _info "Daemon PID: $daemon_pid"

    wait_for_daemon 15
}

# ─── register helpers ────────────────────────────────────────────────────────
_register_faiss() {
    local name="$1"
    local device_ids="$2"
    local priority="$3"
    local min_mem="$4"
    local max_mem="$5"

    # Convert comma-separated device IDs to space-separated for --device-ids
    local device_ids_spaced="${device_ids//,/ }"

    # Auto-detect Faiss MemInfo SHM device IDs
    local available_devs
    available_devs=$(detect_faiss_meminfo_shms)
    if [ -z "$available_devs" ]; then
        _error "No Faiss MemInfo SHM files found in /dev/shm/. Is the Faiss server running with gpu_pool_size_bytes > 0?"
        return 1
    fi

    # Check if all requested device IDs have SHM; if not, fall back to detected devices
    local all_found=true
    for dev_id in $device_ids_spaced; do
        if ! echo " $available_devs " | grep -q " $dev_id "; then
            all_found=false
            break
        fi
    done
    if [ "$all_found" = false ]; then
        _warn "Requested devices ($device_ids_spaced) not all present in SHM. Auto-detected devices: $available_devs"
        device_ids_spaced="$available_devs"
    fi

    _info "=== Registering Faiss Component ==="
    _info "Name: $name | Devices: $device_ids_spaced | Priority: $priority"
    _info "Memory: $min_mem - $max_mem"

    infuma component register "$name" \
        --type faiss \
        --priority "$priority" \
        --min-mem "$min_mem" \
        --max-mem "$max_mem" \
        $(_device_ids_flags "$device_ids_spaced") \
        --socket "$SOCKET_PATH"

    _info "Component '$name' registered"
}

_register_kvcached() {
    local name="$1"
    local backend="$2"
    local tp_size="$3"
    local ipc_name="$4"
    local device_ids="$5"
    local priority="$6"
    local min_mem="$7"
    local max_mem="$8"

    # Validate backend
    if [ -z "$backend" ]; then
        _error "Backend is required for kvcached (use --backend sglang|vllm)"
        return 1
    fi
    case "$backend" in
        sglang|SGLang) backend="SGLang" ;;
        vllm|vLLM)     backend="vLLM" ;;
        *) _error "Invalid backend: $backend (must be sglang|vllm)"; return 1 ;;
    esac

    # Auto-detect IPC name if not given
    if [ -z "$ipc_name" ]; then
        _info "Auto-detecting kvcached IPC segments..."
        ipc_name=$(select_kvcached_ipc_name) || {
            _error "No kvcached IPC segments found. Is the LLM engine running?"
            return 1
        }
    fi

    # Handle multi-segment case (from "select all")
    local registered=0
    while IFS= read -r seg_name; do
        [ -z "$seg_name" ] && continue
        # Use IPC name as component name suffix for uniqueness
        local seg_display_name="${name}-${seg_name}"
        _info "=== Registering KVCached Component ==="
        _info "Name: $seg_display_name"
        _info "IPC: $seg_name | Backend: $backend | TP: $tp_size"
        _info "Memory: $min_mem - $max_mem | Priority: $priority"

        # Convert comma-separated device IDs to space-separated
        local device_ids_spaced="${device_ids//,/ }"

        infuma component register "$seg_display_name" \
            --type kvcached \
            --backend "$backend" \
            --tp-size "$tp_size" \
            --ipc-name "$seg_name" \
            $(_device_ids_flags "$device_ids_spaced") \
            --priority "$priority" \
            --min-mem "$min_mem" \
            --max-mem "$max_mem" \
            --socket "$SOCKET_PATH"

        _info "Component '$seg_display_name' registered"
        registered=$((registered + 1))
    done <<< "$ipc_name"

    if [ "$registered" -eq 0 ]; then
        _warn "No kvcached components were registered"
    fi
}

# ─── cmd: register ───────────────────────────────────────────────────────────
cmd_register() {
    local comp_type="faiss"
    local name=""
    local device_ids=""
    local priority=""
    local min_mem=""
    local max_mem=""
    local backend=""
    local tp_size="$KVCACHED_TP_SIZE"
    local ipc_name=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)       SOCKET_PATH="$2"; shift 2 ;;
            --type)         comp_type="$2"; shift 2 ;;
            --name)         name="$2"; shift 2 ;;
            --device-ids)   device_ids="$2"; shift 2 ;;
            --priority)     priority="$2"; shift 2 ;;
            --min-mem)      min_mem="$2"; shift 2 ;;
            --max-mem)      max_mem="$2"; shift 2 ;;
            --backend)      backend="$2"; shift 2 ;;
            --tp-size)      tp_size="$2"; shift 2 ;;
            --ipc-name)     ipc_name="$2"; shift 2 ;;
            -h|--help)      usage; exit 0 ;;
            *)              _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    # Validate component type
    case "$comp_type" in
        faiss|kvcached) ;;
        *) _error "Invalid component type: $comp_type (must be faiss|kvcached)"; exit 1 ;;
    esac

    # Apply defaults based on component type
    if [ "$comp_type" = "faiss" ]; then
        : "${name:=$FAISS_NAME}"
        : "${device_ids:=$FAISS_DEVICE_IDS}"
        : "${priority:=$FAISS_PRIORITY}"
        : "${min_mem:=$FAISS_MIN_MEM}"
        : "${max_mem:=$FAISS_MAX_MEM}"
        _register_faiss "$name" "$device_ids" "$priority" "$min_mem" "$max_mem"
    else
        : "${name:=$KVCACHED_NAME}"
        : "${device_ids:=$KVCACHED_DEVICE_IDS}"
        : "${priority:=$KVCACHED_PRIORITY}"
        : "${min_mem:=$KVCACHED_MIN_MEM}"
        : "${max_mem:=$KVCACHED_MAX_MEM}"
        : "${backend:=$KVCACHED_BACKEND}"
        : "${ipc_name:=$KVCACHED_IPC_NAME}"
        _register_kvcached "$name" "$backend" "$tp_size" "$ipc_name" \
            "$device_ids" "$priority" "$min_mem" "$max_mem"
    fi

    # Show registered components
    echo ""
    infuma component list --socket "$SOCKET_PATH"
}

# ─── cmd: strategy ───────────────────────────────────────────────────────────
cmd_strategy() {
    local strategy="$STRATEGY"
    local dry_run=""
    local execute=""
    local budget_comp=""
    local budget_size=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)       SOCKET_PATH="$2"; shift 2 ;;
            --strategy)     strategy="$2"; shift 2 ;;
            --dry-run)      dry_run="--dry-run"; shift ;;
            --execute)      execute="--execute"; shift ;;
            --budget)       budget_comp="$2"; budget_size="$3"; shift 3 ;;
            -h|--help)      usage; exit 0 ;;
            *)              _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    # Validate strategy name
    case "$strategy" in
        cooperative|priority|proportional) ;;
        *) _error "Invalid strategy: $strategy (must be cooperative|priority|proportional)"; exit 1 ;;
    esac

    # Direct budget set for a single component
    if [ -n "$budget_comp" ] && [ -n "$budget_size" ]; then
        _info "=== Setting Memory Budget ==="
        _info "Component: $budget_comp | Budget: $budget_size"
        infuma memory set-budget "$budget_comp" "$budget_size" --socket "$SOCKET_PATH"
        return
    fi

    # Strategy-based rebalance
    _info "=== Rebalancing Memory ==="
    _info "Strategy: $strategy"
    if [ -n "$dry_run" ] && [ -z "$execute" ]; then
        _info "Mode: dry-run (preview only)"
    fi

    infuma memory rebalance \
        --strategy "$strategy" \
        $dry_run $execute \
        --socket "$SOCKET_PATH"
}

# ─── cmd: status ─────────────────────────────────────────────────────────────
cmd_status() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)       SOCKET_PATH="$2"; shift 2 ;;
            -h|--help)      usage; exit 0 ;;
            *)              _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    echo "=== InfUMA Status ==="
    echo ""

    # Daemon status
    _info "--- Daemon ---"
    infuma daemon status --socket "$SOCKET_PATH" 2>/dev/null || {
        _warn "Daemon is not running"
        return 1
    }

    # Component list
    echo ""
    _info "--- Components ---"
    infuma component list --socket "$SOCKET_PATH" 2>/dev/null || _warn "No components"

    # Memory stats
    echo ""
    _info "--- Memory ---"
    infuma memory stats --socket "$SOCKET_PATH" 2>/dev/null || _warn "No memory stats"

    # Memory summary (if monitoring enabled)
    echo ""
    _info "--- Capacity Summary ---"
    infuma memory summary --socket "$SOCKET_PATH" 2>/dev/null || true

    # Faiss GPU pools
    echo ""
    _info "--- Faiss GPU Pools ---"
    infuma faiss pool-list 2>/dev/null || _warn "No Faiss pools detected"

    # KVCached segments
    echo ""
    _info "--- KVCached Segments ---"
    if ls /dev/shm/kvcached_* >/dev/null 2>&1; then
        kvctl list 2>/dev/null || _warn "kvctl not available (install kvcached package)"
    else
        _warn "No kvcached segments detected in /dev/shm/"
    fi
}

# ─── cmd: stop ───────────────────────────────────────────────────────────────
cmd_stop() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)       SOCKET_PATH="$2"; shift 2 ;;
            -h|--help)      usage; exit 0 ;;
            *)              _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    _info "Stopping InfUMA daemon..."
    infuma daemon stop --socket "$SOCKET_PATH" 2>/dev/null || _warn "Daemon was not running"
    _info "Done"
}

# ─── cmd: quickstart ─────────────────────────────────────────────────────────
cmd_quickstart() {
    local name="$FAISS_NAME"
    local device_ids="$FAISS_DEVICE_IDS"
    local priority="$FAISS_PRIORITY"
    local min_mem="$FAISS_MIN_MEM"
    local max_mem="$FAISS_MAX_MEM"
    local memory_log="$MEMORY_LOG"
    local memory_log_interval="$MEMORY_LOG_INTERVAL"

    # KVCached options
    local kv_name="$KVCACHED_NAME"
    local kv_backend="$KVCACHED_BACKEND"
    local kv_tp_size="$KVCACHED_TP_SIZE"
    local kv_ipc_name="$KVCACHED_IPC_NAME"
    local kv_device_ids="$KVCACHED_DEVICE_IDS"
    local kv_priority="$KVCACHED_PRIORITY"
    local kv_min_mem="$KVCACHED_MIN_MEM"
    local kv_max_mem="$KVCACHED_MAX_MEM"
    local skip_kvcached=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --socket)               SOCKET_PATH="$2"; shift 2 ;;
            --name)                 name="$2"; shift 2 ;;
            --device-ids)           device_ids="$2"; shift 2 ;;
            --priority)             priority="$2"; shift 2 ;;
            --min-mem)              min_mem="$2"; shift 2 ;;
            --max-mem)              max_mem="$2"; shift 2 ;;
            --memory-log)           memory_log="true"; shift ;;
            --memory-log-interval)  memory_log_interval="$2"; shift 2 ;;
            --kv-name)              kv_name="$2"; shift 2 ;;
            --kv-backend)           kv_backend="$2"; shift 2 ;;
            --kv-tp-size)           kv_tp_size="$2"; shift 2 ;;
            --kv-ipc-name)          kv_ipc_name="$2"; shift 2 ;;
            --kv-device-ids)        kv_device_ids="$2"; shift 2 ;;
            --kv-priority)          kv_priority="$2"; shift 2 ;;
            --kv-min-mem)           kv_min_mem="$2"; shift 2 ;;
            --kv-max-mem)           kv_max_mem="$2"; shift 2 ;;
            --no-kvcached)          skip_kvcached="true"; shift ;;
            -h|--help)              usage; exit 0 ;;
            *)                      _error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    echo "=========================================="
    echo "  InfUMA Quickstart"
    echo "=========================================="
    echo ""
    _info "Socket:   $SOCKET_PATH"
    _info "Faiss:    $name (devices: $device_ids, priority: $priority)"
    _info "Memory:   $min_mem - $max_mem"
    if [ -z "$skip_kvcached" ]; then
        _info "KVCached: $kv_name (backend: $kv_backend, priority: $kv_priority)"
    else
        _info "KVCached: skipped (--no-kvcached)"
    fi
    echo ""

    # Step 1: Start daemon
    _info "[1/3] Starting daemon..."
    local start_args=(--socket "$SOCKET_PATH")
    if [ "$memory_log" = "true" ]; then
        start_args+=(--memory-log --memory-log-interval "$memory_log_interval")
    fi
    cmd_start "${start_args[@]}"
    echo ""

    # Step 2: Register Faiss component
    _info "[2/3] Registering Faiss component..."
    if ! _register_faiss "$name" "$device_ids" "$priority" "$min_mem" "$max_mem"; then
        _warn "Faiss registration skipped (Faiss server not running or SHM not found)"
    fi
    echo ""

    # Step 3: Register KVCached component (always attempted unless --no-kvcached)
    if [ -z "$skip_kvcached" ]; then
        _info "[3/3] Registering KVCached component..."
        if ! _register_kvcached "$kv_name" "$kv_backend" "$kv_tp_size" "$kv_ipc_name" \
                "$kv_device_ids" "$kv_priority" "$kv_min_mem" "$kv_max_mem"; then
            _warn "KVCached registration skipped (no segments found or engine not running)"
        fi
    else
        _info "[3/3] KVCached registration skipped (--no-kvcached)"
    fi
    echo ""

    echo "=========================================="
    echo "  Quickstart Complete"
    echo "=========================================="
    echo ""
    echo "Useful commands:"
    echo "  infuma component list --socket $SOCKET_PATH"
    echo "  infuma component status $name --socket $SOCKET_PATH"
    echo "  infuma memory stats --socket $SOCKET_PATH"
    echo "  infuma memory set-budget $name 8GB --socket $SOCKET_PATH"
    echo "  infuma memory summary --socket $SOCKET_PATH"
    echo "  infuma scaling log --socket $SOCKET_PATH"
    echo "  infuma faiss pool-list"
    echo "  infuma daemon stop --socket $SOCKET_PATH"
}

# ─── Main dispatch ───────────────────────────────────────────────────────────
if [ $# -lt 1 ]; then
    usage
    exit 1
fi

command="$1"
shift

case "$command" in
    start)              cmd_start "$@" ;;
    register)           cmd_register "$@" ;;
    strategy)           cmd_strategy "$@" ;;
    status)             cmd_status "$@" ;;
    stop)               cmd_stop "$@" ;;
    quickstart)         cmd_quickstart "$@" ;;
    -h|--help)          usage; exit 0 ;;
    *)                  _error "Unknown command: $command"; echo ""; usage; exit 1 ;;
esac
