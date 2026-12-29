#!/bin/bash
# 0-launch_faiss.sh — Launch Faiss Engine Server on port 8031
#
# Starts the FastAPI-based Faiss search server with GPU IVF support,
# async batching, eviction policies, and InfUMA ServingInfo integration.
#
# Usage:
#   bash 0-launch_faiss.sh --config <config.json>
#   bash 0-launch_faiss.sh --index-path <path> --corpus-path <path> [options]
#
# Environment variables:
#   FAISS_SERVER_HOST       Bind host           (default: 0.0.0.0)
#   FAISS_SERVER_PORT       Bind port           (default: 8011)
#   FAISS_INDEX_PATH        Path to .faiss index file
#   FAISS_CORPUS_PATH       Path to corpus dataset
#   FAISS_MODEL_PATH        Path to retrieval model
#   FAISS_GPU_DEVICES       Comma-separated GPU IDs (default: 0)
#   FAISS_GPU_POOL_SIZE     GPU pool size, e.g. 40GB (default: auto)
#   FAISS_GPU_SHARD_TYPE    GPU shard type: 0-6 (default: 5)
#   FAISS_GPU_COMMON_IVF    Use common IVF quantizer: true|false (default: true)
#   FAISS_NPROBE            IVF nprobe          (default: 16)
#   FAISS_TOPK              Default top-k       (default: 10)
#   FAISS_EVICTION_POLICY   Eviction policy: lru|lfu|fifo|none (default: lru)
#   FAISS_NO_COPY_EVICT     Enable no-copy eviction: true|false (default: true)
#   FAISS_MISS_POLICY       GPU miss policy: error|auto_fetch|cpu_offload (default: auto_fetch)
#   FAISS_PLACEMENT         IVF init strategy: none|random|largest|frequency (default: none)
#   FAISS_ASYNC_ENABLED     Enable async batching (default: true)
#   FAISS_SCHEDULER_TYPE    Scheduler: fifo|round_robin|priority (default: fifo)
#   FAISS_MAX_BATCH_SIZE    Async max batch size (default: 32)
#   FAISS_LOG_LEVEL         Server log level    (default: info)
#   FAISS_LOG_DIR           Log directory       (default: ./logs)

set -euo pipefail

# ─── Defaults ────────────────────────────────────────────────────────────────
HOST="${FAISS_SERVER_HOST:-0.0.0.0}"
PORT="${FAISS_SERVER_PORT:-8011}"
# TODO: Change these default paths to match your environment, or set the
#       corresponding FAISS_* environment variables before launching.
INDEX_PATH="${FAISS_INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"   # TODO: your .faiss index path
CORPUS_PATH="${FAISS_CORPUS_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"  # TODO: your corpus path
MODEL_PATH="${FAISS_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"   # TODO: your model path
GPU_DEVICES="${FAISS_GPU_DEVICES:-0,1}"
GPU_POOL_SIZE="${FAISS_GPU_POOL_SIZE:-auto}"
GPU_SHARD_TYPE="${FAISS_GPU_SHARD_TYPE:-5}"
GPU_COMMON_IVF="${FAISS_GPU_COMMON_IVF:-true}"
NPROBE="${FAISS_NPROBE:-512}"
TOPK="${FAISS_TOPK:-10}"
EVICTION_POLICY="${FAISS_EVICTION_POLICY:-lru}"
NO_COPY_EVICT="${FAISS_NO_COPY_EVICT:-true}"
MISS_POLICY="${FAISS_MISS_POLICY:-cpu_offload}"
PLACEMENT="${FAISS_PLACEMENT:-largest}"
ASYNC_ENABLED="${FAISS_ASYNC_ENABLED:-true}"
SCHEDULER_TYPE="${FAISS_SCHEDULER_TYPE:-fifo}"
MAX_BATCH_SIZE="${FAISS_MAX_BATCH_SIZE:-4}"
LOG_LEVEL="${FAISS_LOG_LEVEL:-debug}"
LOG_DIR="${FAISS_LOG_DIR:-./logs}"
CONFIG_FILE=""

# Embedder placement
EMBEDDING_DEVICE="${FAISS_EMBEDDING_DEVICE:-}"        # empty=auto
EMBEDDING_TP_SIZE="${FAISS_EMBEDDING_TP_SIZE:-2}"
EMBEDDING_DEVICES="${FAISS_EMBEDDING_DEVICES:-}"       # empty=auto

# GPU config
GPU_ENABLED="true"
GPU_SHARD="true"

# ─── Logging helpers ─────────────────────────────────────────────────────────
_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

# ─── Usage ───────────────────────────────────────────────────────────────────
usage() {
    cat <<'EOF'
Faiss Engine Server Launcher

Usage:
  0-launch_faiss.sh [options]

Required (unless --config is provided):
  --index-path PATH       Path to Faiss index file (.faiss)
  --corpus-path PATH      Path to corpus dataset
  --model-path PATH       Path to retrieval encoder model

Server options:
  --host HOST             Bind host (default: 0.0.0.0)
  --port PORT             Bind port (default: 8011)
  --log-level LEVEL       Log level: debug|info|warning|error (default: debug)
  --log-dir DIR           Log directory (default: ./logs)
  --config PATH           Load from JSON/YAML config file (overrides other args)

GPU options:
  --gpu-devices IDS       Comma-separated GPU device IDs (default: 0)
  --gpu-pool-size SIZE    GPU memory pool reservation, e.g. 40GB (default: auto)
  --gpu-shard-type TYPE   GPU shard type 0-6 (default: 5)
  --gpu-common-ivf        Use common IVF quantizer across GPUs (default)
  --no-gpu-common-ivf     Disable common IVF quantizer
  --no-gpu-shard          Disable GPU sharding (replicate index on each GPU)
  --no-gpu                Disable GPU, run CPU-only

Index options:
  --nprobe N              IVF nprobe (default: 16)
  --topk N                Default top-k results (default: 10)

Eviction & memory options:
  --eviction-policy P     lru|lfu|fifo|none (default: lru)
  --miss-policy P         error|auto_fetch|cpu_offload (default: auto_fetch)
  --placement P           none|random|largest|frequency (default: none)

Async options:
  --async                 Enable async batching (default)
  --no-async              Disable async batching
  --scheduler TYPE        fifo|round_robin|priority (default: fifo)
  --max-batch-size N      Max batch size (default: 32)

Embedder options:
  --embedding-device DEV  Embedder GPU device ID (default: auto)
  --embedding-tp-size N   Embedder model parallelism size (default: 1)
  --embedding-devices IDS Comma-separated device IDs for TP (default: auto)

  -h, --help              Show this help
EOF
}

# ─── Parse size string to bytes ──────────────────────────────────────────────
parse_size_bytes() {
    local size_str="$1"
    local size_upper
    size_upper=$(echo "$size_str" | tr '[:lower:]' '[:upper:]')
    case "$size_upper" in
        AUTO) echo "-1" ;;
        *TB) echo $(( ${size_upper%TB} * 1024 * 1024 * 1024 * 1024 )) ;;
        *T)  echo $(( ${size_upper%T}  * 1024 * 1024 * 1024 * 1024 )) ;;
        *GB) echo $(( ${size_upper%GB} * 1024 * 1024 * 1024 )) ;;
        *G)  echo $(( ${size_upper%G}  * 1024 * 1024 * 1024 )) ;;
        *MB) echo $(( ${size_upper%MB} * 1024 * 1024 )) ;;
        *M)  echo $(( ${size_upper%M}  * 1024 * 1024 )) ;;
        *KB) echo $(( ${size_upper%KB} * 1024 )) ;;
        *K)  echo $(( ${size_upper%K}  * 1024 )) ;;
        *)   echo "$size_str" ;;
    esac
}

# ─── Parse arguments ─────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --host)             HOST="$2"; shift 2 ;;
        --port)             PORT="$2"; shift 2 ;;
        --index-path)       INDEX_PATH="$2"; shift 2 ;;
        --corpus-path)      CORPUS_PATH="$2"; shift 2 ;;
        --model-path)       MODEL_PATH="$2"; shift 2 ;;
        --gpu-devices)      GPU_DEVICES="$2"; shift 2 ;;
        --gpu-pool-size)    GPU_POOL_SIZE="$2"; shift 2 ;;
        --gpu-shard-type)   GPU_SHARD_TYPE="$2"; shift 2 ;;
        --gpu-common-ivf)   GPU_COMMON_IVF="true"; shift ;;
        --no-gpu-common-ivf) GPU_COMMON_IVF="false"; shift ;;
        --no-gpu-shard)     GPU_SHARD="false"; shift ;;
        --no-gpu)           GPU_ENABLED="false"; shift ;;
        --nprobe)           NPROBE="$2"; shift 2 ;;
        --topk)             TOPK="$2"; shift 2 ;;
        --eviction-policy)  EVICTION_POLICY="$2"; shift 2 ;;
        --miss-policy)      MISS_POLICY="$2"; shift 2 ;;
        --placement)        PLACEMENT="$2"; shift 2 ;;
        --async)            ASYNC_ENABLED="true"; shift ;;
        --no-async)         ASYNC_ENABLED="false"; shift ;;
        --scheduler)        SCHEDULER_TYPE="$2"; shift 2 ;;
        --max-batch-size)   MAX_BATCH_SIZE="$2"; shift 2 ;;
        --embedding-device) EMBEDDING_DEVICE="$2"; shift 2 ;;
        --embedding-tp-size) EMBEDDING_TP_SIZE="$2"; shift 2 ;;
        --embedding-devices) EMBEDDING_DEVICES="$2"; shift 2 ;;
        --log-level)        LOG_LEVEL="$2"; shift 2 ;;
        --log-dir)          LOG_DIR="$2"; shift 2 ;;
        --config)           CONFIG_FILE="$2"; shift 2 ;;
        -h|--help)          usage; exit 0 ;;
        *)                  _error "Unknown option: $1"; usage; exit 1 ;;
    esac
done

# ─── Config file mode ────────────────────────────────────────────────────────
if [ -n "$CONFIG_FILE" ]; then
    if [ ! -f "$CONFIG_FILE" ]; then
        _error "Config file not found: $CONFIG_FILE"
        exit 1
    fi
    _info "=== Faiss Engine Server ==="
    _info "Config: $CONFIG_FILE"
    _info "Port:   $PORT"
    echo ""

    exec python -m faiss.server.main \
        --config "$CONFIG_FILE" \
        --host "$HOST" \
        --port "$PORT" \
        --log-level "$LOG_LEVEL"
fi

# ─── Validate required args ──────────────────────────────────────────────────
if [ -z "$INDEX_PATH" ]; then
    _error "Missing required: --index-path (or set FAISS_INDEX_PATH)"
    exit 1
fi
if [ -z "$CORPUS_PATH" ]; then
    _error "Missing required: --corpus-path (or set FAISS_CORPUS_PATH)"
    exit 1
fi
if [ -z "$MODEL_PATH" ]; then
    _error "Missing required: --model-path (or set FAISS_MODEL_PATH)"
    exit 1
fi

if [ ! -f "$INDEX_PATH" ]; then
    _error "Index file not found: $INDEX_PATH"
    exit 1
fi
if [ ! -e "$CORPUS_PATH" ]; then
    _error "Corpus path not found: $CORPUS_PATH"
    exit 1
fi

# ─── Parse GPU device list ───────────────────────────────────────────────────
IFS=',' read -ra GPU_DEVICE_ARRAY <<< "$GPU_DEVICES"
GPU_NGPU="${#GPU_DEVICE_ARRAY[@]}"

# Parse pool size to bytes
POOL_SIZE_BYTES=$(parse_size_bytes "$GPU_POOL_SIZE")

# ─── Generate config JSON ────────────────────────────────────────────────────
# Build the GPU devices array for JSON
GPU_DEVICES_JSON="["
for i in "${!GPU_DEVICE_ARRAY[@]}"; do
    [ "$i" -gt 0 ] && GPU_DEVICES_JSON+=","
    GPU_DEVICES_JSON+="${GPU_DEVICE_ARRAY[$i]}"
done
GPU_DEVICES_JSON+="]"

# Build Embedder device config for JSON
if [ -n "$EMBEDDING_DEVICE" ]; then
    EMBEDDING_DEVICE_JSON="$EMBEDDING_DEVICE"
else
    EMBEDDING_DEVICE_JSON="null"
fi

if [ -n "$EMBEDDING_DEVICES" ]; then
    IFS=',' read -ra EMB_DEV_ARRAY <<< "$EMBEDDING_DEVICES"
    EMBEDDING_DEVICES_JSON="["
    for i in "${!EMB_DEV_ARRAY[@]}"; do
        [ "$i" -gt 0 ] && EMBEDDING_DEVICES_JSON+=","
        EMBEDDING_DEVICES_JSON+="${EMB_DEV_ARRAY[$i]}"
    done
    EMBEDDING_DEVICES_JSON+="]"
else
    EMBEDDING_DEVICES_JSON="null"
fi

TMPCONFIG=$(mktemp /tmp/faiss_server_config_XXXXXX.json)
trap 'rm -f "$TMPCONFIG"' EXIT

cat > "$TMPCONFIG" <<ENDJSON
{
  "host": "${HOST}",
  "port": ${PORT},
  "workers": 1,
  "log_level": "${LOG_LEVEL}",
  "log_dir": "${LOG_DIR}",
  "log_format": "json",
  "enable_request_logging": true,
  "engine_config": {
    "index_type": "IVFFlat",
    "index_path": "${INDEX_PATH}",
    "corpus_path": "${CORPUS_PATH}",
    "retrieval_method": "e5",
    "retrieval_model_path": "${MODEL_PATH}",
    "retrieval_topk": ${TOPK},
    "retrieval_batch_size": ${MAX_BATCH_SIZE},
    "retrieval_query_max_length": 512,
    "retrieval_use_fp16": false,
    "retrieval_pooling_method": "mean",
    "return_embedding": false,
    "larger_topk": 30,
    "use_sentence_transformer": true,

    "gpu_enabled": ${GPU_ENABLED},
    "gpu_ngpu": ${GPU_NGPU},
    "gpu_devices": ${GPU_DEVICES_JSON},
    "gpu_shard": ${GPU_SHARD},
    "gpu_shard_type": ${GPU_SHARD_TYPE},
    "gpu_common_ivf_quantizer": ${GPU_COMMON_IVF},
    "gpu_pool_size_bytes": ${POOL_SIZE_BYTES},
    "gpu_use_cuvs": false,

    "nprobe": ${NPROBE},
    "eviction_policy": "${EVICTION_POLICY}",
    "eviction_max_attempts": 64,
    "gpu_miss_policy": "${MISS_POLICY}",
    "gpu_ivf_placement_strategy": "${PLACEMENT}",
    "gpu_no_copy_evict": ${NO_COPY_EVICT},

    "async_enabled": ${ASYNC_ENABLED},
    "async_scheduler_type": "${SCHEDULER_TYPE}",
    "async_max_batch_size": ${MAX_BATCH_SIZE},
    "async_max_wait_ms": 1,
    "async_step_interval_ms": 0,
    "async_queue_size": 1024,
    "async_idle_sleep_s": 0.005,

    "cluster_policy_type": "backend_lfu",
    "cluster_stats_refresh_interval_ms": 100,

    "embedding_tp_size": ${EMBEDDING_TP_SIZE},
    "embedding_device": ${EMBEDDING_DEVICE_JSON},
    "embedding_devices": ${EMBEDDING_DEVICES_JSON}
  }
}
ENDJSON

# ─── Print launch info ───────────────────────────────────────────────────────
echo "=========================================="
echo "  Faiss Engine Server"
echo "=========================================="
echo ""
_info "Host:        ${HOST}:${PORT}"
_info "Index:       ${INDEX_PATH}"
_info "Corpus:      ${CORPUS_PATH}"
_info "Model:       ${MODEL_PATH}"
echo ""
_info "GPU:         ${GPU_ENABLED} (devices: ${GPU_DEVICES}, ngpu: ${GPU_NGPU}, shard: ${GPU_SHARD}, shard_type: ${GPU_SHARD_TYPE}, common_ivf: ${GPU_COMMON_IVF})"
if [ "$POOL_SIZE_BYTES" -gt 0 ] 2>/dev/null; then
    _info "Pool size:   ${GPU_POOL_SIZE} (${POOL_SIZE_BYTES} bytes)"
fi
_info "nprobe:      ${NPROBE}"
_info "Eviction:    ${EVICTION_POLICY}"
_info "Miss policy: ${MISS_POLICY}"
_info "Placement:   ${PLACEMENT}"
echo ""
_info "Async:       ${ASYNC_ENABLED} (scheduler: ${SCHEDULER_TYPE}, batch: ${MAX_BATCH_SIZE})"
_info "Embedder:    device=${EMBEDDING_DEVICE:-auto}, tp_size=${EMBEDDING_TP_SIZE}, devices=${EMBEDDING_DEVICES:-auto}"
_info "Log level:   ${LOG_LEVEL}"
_info "Log dir:     ${LOG_DIR}"
echo ""

# Ensure log directory exists
mkdir -p "$LOG_DIR"

# ─── Print endpoints ─────────────────────────────────────────────────────────
echo "API Endpoints:"
echo "  Health:          http://${HOST}:${PORT}/api/v1/health"
echo "  Search:          http://${HOST}:${PORT}/api/v1/search"
echo "  Batch Search:    http://${HOST}:${PORT}/api/v1/batch_search"
echo "  Stats:           http://${HOST}:${PORT}/api/v1/stats"
echo "  Evicted Lists:   http://${HOST}:${PORT}/api/v1/admin/evicted_lists"
echo "  Cluster Stats:   http://${HOST}:${PORT}/api/v1/admin/cluster_stats"
echo ""

# ─── SHM info for InfUMA integration ─────────────────────────────────────────
_info "InfUMA SHM paths (created after startup):"
for dev_id in "${GPU_DEVICE_ARRAY[@]}"; do
    echo "  MemInfo:     /dev/shm/faiss_gpu_pool_meminfo_${dev_id}"
    echo "  ServingInfo: /dev/shm/faiss_serving_info_${dev_id}"
done
if [ "$GPU_NGPU" -gt 1 ]; then
    _info "InfUMA IPC mode: Composite (SHM + Socket) — multi-GPU requires socket for cross-GPU rebalance"
else
    _info "InfUMA IPC mode: SHM only — single-GPU, budget control via MemInfo SHM"
fi
echo ""
echo "=========================================="
echo ""

# ─── Launch ──────────────────────────────────────────────────────────────────
exec python -m faiss.server.main \
    --config "$TMPCONFIG" \
    --host "$HOST" \
    --port "$PORT" \
    --log-level "$LOG_LEVEL"
