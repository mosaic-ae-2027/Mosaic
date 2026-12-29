#!/bin/bash
# launch_faiss.sh — Launch the Faiss Engine Server.
#
# Defaults track the Mosaic sweet-spot config:
#   STRATEGY=ours, PLACEMENT=profile_bfd, SCHEDULER=fifo, MAX_BATCH_SIZE=8,
#   NPROBE=512, EVICTION=lfu, MISS=cpu_offload, session-aware cluster policy on,
#   and CPU-offload fast-path enabled (disabled automatically for heterag/literag).
#
# Usage:
#   bash launch_faiss.sh [--config <file>] [--strategy ours|heterag|literag|naive] [...]
#
# Run with -h to see CLI flags. Every flag also supports a matching FAISS_* env var.

set -euo pipefail

# ─── HF cache exports (inherited by the python child) ────────────────────────
export HF_HOME="${HF_HOME:-/opt/mosaic-ae/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/opt/mosaic-ae/cache/huggingface/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/opt/mosaic-ae/cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/opt/mosaic-ae/cache/huggingface/transformers}"

# ─── PYTHONPATH / LD_LIBRARY_PATH for the in-tree faiss build ────────────────
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
PYTHON_BIN="${PYTHON:-python}"
# shellcheck source=faiss_runtime_env.sh
source "${SCRIPT_DIR}/faiss_runtime_env.sh"
faiss_configure_runtime "$REPO_ROOT" "$PYTHON_BIN"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# ─── Defaults (every var has a FAISS_* env override) ─────────────────────────
# Server
HOST="${FAISS_SERVER_HOST:-0.0.0.0}"
PORT="${FAISS_SERVER_PORT:-8011}"
LOG_LEVEL="${FAISS_LOG_LEVEL:-debug}"
LOG_DIR="${FAISS_LOG_DIR:-./logs}"
CONFIG_FILE=""

# Data paths
INDEX_PATH="${FAISS_INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
CORPUS_PATH="${FAISS_CORPUS_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
MODEL_PATH="${FAISS_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"

# GPU
GPU_ENABLED="${FAISS_GPU_ENABLED:-true}"
GPU_DEVICES="${FAISS_GPU_DEVICES:-0,1}"
GPU_POOL_SIZE="${FAISS_GPU_POOL_SIZE:-10GB}"
GPU_TEMP_MEMORY="${FAISS_GPU_TEMP_MEMORY:-1GB}"
GPU_SHARD="true"
GPU_SHARD_TYPE="${FAISS_GPU_SHARD_TYPE:-5}"
GPU_COMMON_IVF="${FAISS_GPU_COMMON_IVF:-true}"
# 0 = C++ default 64 MiB; auto-set to pool size in heterag/literag (single-chunk).
GPU_POOL_CHUNK_SIZE_BYTES="${FAISS_GPU_POOL_CHUNK_SIZE_BYTES:-0}"

# Retrieval
NPROBE="${FAISS_NPROBE:-512}"
TOPK="${FAISS_TOPK:-10}"

# Eviction / miss / placement
EVICTION_POLICY="${FAISS_EVICTION_POLICY:-lfu}"
NO_COPY_EVICT="${FAISS_NO_COPY_EVICT:-true}"
MISS_POLICY="${FAISS_MISS_POLICY:-cpu_offload}"
PLACEMENT_EXPLICIT=0
[ -n "${FAISS_PLACEMENT:-}" ] && PLACEMENT_EXPLICIT=1
PLACEMENT="${FAISS_PLACEMENT:-profile_bfd}"
PLACEMENT_PARAMS_JSON="${FAISS_PLACEMENT_PARAMS:-{}}"

# Async / scheduler / strategy
ASYNC_ENABLED="${FAISS_ASYNC_ENABLED:-true}"
SCHEDULER_TYPE="${FAISS_SCHEDULER_TYPE:-fifo}"
MAX_BATCH_SIZE="${FAISS_MAX_BATCH_SIZE:-8}"
STRATEGY="${FAISS_STRATEGY:-ours}"

# Stable-swap onload switch (`auto` -> true for `ours`, false for baselines)
STABLE_SWAP_ENABLED="${FAISS_STABLE_SWAP_ENABLED:-auto}"

# Trace & observability
TRACE_ENABLED="${FAISS_TRACE_ENABLED:-true}"
TRACE_OUTPUT_DIR="${FAISS_TRACE_OUTPUT_DIR:-./traces/faiss}"
TRACE_BASENAME="${FAISS_TRACE_BASENAME:-}"
OBS_ENABLED="${FAISS_OBS_ENABLED:-true}"
OBS_OUTPUT_DIR="${FAISS_OBS_OUTPUT_DIR:-./logs/faiss/observability}"
OBS_BASENAME="${FAISS_OBS_BASENAME:-faiss_obs}"

# Embedder placement
EMBEDDING_TP_SIZE="${FAISS_EMBEDDING_TP_SIZE:-2}"
EMBEDDING_DEVICES="${FAISS_EMBEDDING_DEVICES:-${GPU_DEVICES}}"
EMBEDDING_USE_CPU="${FAISS_EMBEDDING_USE_CPU:-false}"
RETRIEVAL_USE_FP16="${FAISS_RETRIEVAL_USE_FP16:-true}"
USE_SENTENCE_TRANSFORMER="${FAISS_USE_SENTENCE_TRANSFORMER:-true}"

# CPU-offload & profiling (fine-grained knobs inherit FaissEnginConfig defaults)
OMP_THREADS_PER_SHARD="${FAISS_OMP_THREADS_PER_SHARD:-}"
SHARD_THREADED="${FAISS_SHARD_THREADED:-true}"
FASTPATH_ENABLED="${FAISS_FASTPATH_ENABLED:-true}"
USE_RWLOCK="${FAISS_USE_RWLOCK:-false}"
CPU_OFFLOAD_PROFILE_LOG="${FAISS_CPU_OFFLOAD_PROFILE_LOG:-}"
SCALE_PROFILE_LOG="${FAISS_SCALE_PROFILE_LOG:-}"
SCALE_PROFILE_ENABLED="$([ -n "$SCALE_PROFILE_LOG" ] && echo true || echo false)"

# Session-aware residency policy (ours default)
ACTIVATION_DECAY_INTERVAL="${FAISS_ACTIVATION_DECAY_INTERVAL:-64}"
CLUSTER_POLICY_TYPE="${FAISS_CLUSTER_POLICY_TYPE:-session_aware_unified_score}"
ENABLE_CROSS_SESSION_HOT="${FAISS_ENABLE_CROSS_SESSION_HOT:-true}"
ENABLE_SESSION_CLUSTERING="${FAISS_ENABLE_SESSION_CLUSTERING:-true}"

# ─── Helpers ─────────────────────────────────────────────────────────────────
_info()  { echo -e "\033[32m[INFO]\033[0m  $*" >&2; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*" >&2; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

_to_json_bool() {
    case "$(echo "${1:-}" | tr '[:upper:]' '[:lower:]')" in
        1|true|yes|on) echo "true" ;;
        *)             echo "false" ;;
    esac
}

_to_json_str_or_null() { [ -n "${1:-}" ] && printf '"%s"' "$1" || echo "null"; }
_to_json_int_or_null() { [ -n "${1:-}" ] && printf '%s' "$1" || echo "null"; }

parse_size_bytes() {
    local s="$1"; local u; u=$(echo "$s" | tr '[:lower:]' '[:upper:]')
    case "$u" in
        AUTO) echo "-1" ;;
        *TB)  echo $(( ${u%TB} * 1024 * 1024 * 1024 * 1024 )) ;;
        *T)   echo $(( ${u%T}  * 1024 * 1024 * 1024 * 1024 )) ;;
        *GB)  echo $(( ${u%GB} * 1024 * 1024 * 1024 )) ;;
        *G)   echo $(( ${u%G}  * 1024 * 1024 * 1024 )) ;;
        *MB)  echo $(( ${u%MB} * 1024 * 1024 )) ;;
        *M)   echo $(( ${u%M}  * 1024 * 1024 )) ;;
        *KB)  echo $(( ${u%KB} * 1024 )) ;;
        *K)   echo $(( ${u%K}  * 1024 )) ;;
        *)    echo "$s" ;;
    esac
}

usage() {
    cat <<'EOF'
Faiss Engine Server launcher.

Usage:
  launch_faiss.sh [options]

Options:
  --config PATH           Load JSON config (overrides all other options)
  --index-path PATH       Faiss index file (.index)
  --corpus-path PATH      Corpus JSONL file
  --model-path PATH       Retrieval encoder model path
  --host HOST / --port N  Bind address (default: 0.0.0.0:8011)
  --log-level / --log-dir Server logging options
  --gpu / --no-gpu        Enable or disable GPU index execution
  --gpu-devices IDS       Comma-separated physical GPU IDs (default: 0,1)
  --gpu-pool-size SIZE    GPU pool budget, e.g. 10GB; AUTO = unbounded
  --gpu-temp-memory SIZE  GPU scratch memory, e.g. 1GB; AUTO = 5%-proportional
  --gpu-shard-type N      Faiss GPU shard type (default: 5)
  --gpu-common-ivf / --no-gpu-common-ivf / --no-gpu-shard
  --nprobe N / --topk N   IVF search parameters (default: 512 / 10)
  --eviction-policy MODE  lru|lfu|fifo|none
  --miss-policy MODE      error|auto_fetch|cpu_offload
  --placement MODE        none|random|largest|frequency|profile_bfd
  --strategy MODE         ours|heterag|literag|naive
  --scheduler MODE        fifo|round_robin|priority
  --max-batch-size N      Max async retrieval batch size (default: 8)
  --async / --no-async    Enable or disable async batching
  --embedding-tp-size N / --embedding-devices IDS / --embedding-cpu
  --fp16 / --no-fp16      Toggle FP16 query encoding
  -h, --help              Show this help
EOF
}

# ─── Parse CLI args ──────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --host)              HOST="$2"; shift 2 ;;
        --port)              PORT="$2"; shift 2 ;;
        --index-path)        INDEX_PATH="$2"; shift 2 ;;
        --corpus-path)       CORPUS_PATH="$2"; shift 2 ;;
        --model-path)        MODEL_PATH="$2"; shift 2 ;;
        --gpu-devices)       GPU_DEVICES="$2"; shift 2 ;;
        --gpu-pool-size)     GPU_POOL_SIZE="$2"; shift 2 ;;
        --gpu-temp-memory)   GPU_TEMP_MEMORY="$2"; shift 2 ;;
        --gpu-shard-type)    GPU_SHARD_TYPE="$2"; shift 2 ;;
        --gpu-common-ivf)    GPU_COMMON_IVF="true"; shift ;;
        --no-gpu-common-ivf) GPU_COMMON_IVF="false"; shift ;;
        --no-gpu-shard)      GPU_SHARD="false"; shift ;;
        --gpu)               GPU_ENABLED="true"; shift ;;
        --no-gpu)            GPU_ENABLED="false"; shift ;;
        --nprobe)            NPROBE="$2"; shift 2 ;;
        --topk)              TOPK="$2"; shift 2 ;;
        --eviction-policy)   EVICTION_POLICY="$2"; shift 2 ;;
        --miss-policy)       MISS_POLICY="$2"; shift 2 ;;
        --placement)         PLACEMENT="$2"; PLACEMENT_EXPLICIT=1; shift 2 ;;
        --async)             ASYNC_ENABLED="true"; shift ;;
        --no-async)          ASYNC_ENABLED="false"; shift ;;
        --scheduler)         SCHEDULER_TYPE="$2"; shift 2 ;;
        --max-batch-size)    MAX_BATCH_SIZE="$2"; shift 2 ;;
        --strategy)          STRATEGY="$2"; shift 2 ;;
        --embedding-tp-size) EMBEDDING_TP_SIZE="$2"; shift 2 ;;
        --embedding-devices) EMBEDDING_DEVICES="$2"; shift 2 ;;
        --embedding-cpu)     EMBEDDING_USE_CPU="true"; shift ;;
        --no-fp16)           RETRIEVAL_USE_FP16="false"; shift ;;
        --fp16)              RETRIEVAL_USE_FP16="true"; shift ;;
        --log-level)         LOG_LEVEL="$2"; shift 2 ;;
        --log-dir)           LOG_DIR="$2"; shift 2 ;;
        --config)            CONFIG_FILE="$2"; shift 2 ;;
        -h|--help)           usage; exit 0 ;;
        *) _error "Unknown option: $1"; usage; exit 1 ;;
    esac
done

EMBEDDING_USE_CPU=$(_to_json_bool "$EMBEDDING_USE_CPU")
RETRIEVAL_USE_FP16=$(_to_json_bool "$RETRIEVAL_USE_FP16")
if [ "$EMBEDDING_USE_CPU" = "true" ]; then
    _info "Embedding CPU mode: tp_size=1, embedding_devices cleared"
    EMBEDDING_DEVICES=""
    EMBEDDING_TP_SIZE=1
fi

# ─── Embedder offload / serving-split resolution ─────────────────────────────
_EO_OFFLOAD="false"; case "${FAISS_EMBEDDER_OFFLOAD:-}" in 1|true|yes|on) _EO_OFFLOAD="true";; esac
_EO_REMOTE="false";  [ "${FAISS_EMBEDDER_MODE:-inproc}" = "remote" ] && _EO_REMOTE="true"
if [ "$_EO_OFFLOAD" = "true" ] && [ "$_EO_REMOTE" = "true" ]; then
    _error "FAISS_EMBEDDER_OFFLOAD and FAISS_EMBEDDER_MODE=remote are mutually exclusive"; exit 1
fi
if [ "$_EO_OFFLOAD" = "true" ]; then
    [ "$GPU_ENABLED" = "true" ] || { _error "FAISS_EMBEDDER_OFFLOAD requires GPU (gpu_enabled=true)"; exit 1; }
    [ "$EMBEDDING_USE_CPU" != "true" ] || { _error "FAISS_EMBEDDER_OFFLOAD conflicts with --embedding-cpu"; exit 1; }
    USE_SENTENCE_TRANSFORMER="false"
    EMBEDDING_TP_SIZE=1
    EMBEDDING_DEVICES="${EMBEDDING_DEVICES%%,*}"
    _info "Embedder offload ON -> HF Encoder single-GPU (ST=false, tp=1, dev=${EMBEDDING_DEVICES})"
elif [ "$_EO_REMOTE" = "true" ]; then
    USE_SENTENCE_TRANSFORMER="false"
    EMBEDDING_TP_SIZE=1
    EMBEDDING_DEVICES="${GPU_DEVICES%%,*}"
    _info "Embedder REMOTE mode -> faiss will use the UDS client (no local model load)"
fi

# ─── --config short-circuit ──────────────────────────────────────────────────
if [ -n "$CONFIG_FILE" ]; then
    [ -f "$CONFIG_FILE" ] || { _error "Config file not found: $CONFIG_FILE"; exit 1; }
    _info "=== Faiss Engine Server ==="
    _info "Config: $CONFIG_FILE"
    _info "Port:   $PORT"
    exec "$PYTHON_BIN" -m faiss.server.main --config "$CONFIG_FILE" \
        --host "$HOST" --port "$PORT" --log-level "$LOG_LEVEL"
fi

# ─── Validate required paths ─────────────────────────────────────────────────
for v in INDEX_PATH CORPUS_PATH MODEL_PATH; do
    [ -n "${!v}" ] || { _error "Missing required: --${v,,} (or FAISS_${v})"; exit 1; }
done
[ -f "$INDEX_PATH" ]  || { _error "Index file not found: $INDEX_PATH";  exit 1; }
[ -e "$CORPUS_PATH" ] || { _error "Corpus path not found: $CORPUS_PATH"; exit 1; }

# ─── GPU device remap (physical -> logical 0..N-1 under CUDA_VISIBLE_DEVICES) ─
IFS=',' read -ra GPU_DEVICE_ARRAY_PHYSICAL <<< "$GPU_DEVICES"
GPU_NGPU="${#GPU_DEVICE_ARRAY_PHYSICAL[@]}"
if [ "$GPU_ENABLED" = "true" ] && [ "$GPU_NGPU" -gt 0 ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
    GPU_DEVICE_ARRAY=()
    for ((i = 0; i < GPU_NGPU; i++)); do GPU_DEVICE_ARRAY+=("$i"); done
    GPU_DEVICES=$(IFS=,; echo "${GPU_DEVICE_ARRAY[*]}")
    _info "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (physical) -> logical IDs: ${GPU_DEVICES}"
else
    GPU_DEVICE_ARRAY=("${GPU_DEVICE_ARRAY_PHYSICAL[@]}")
fi

POOL_SIZE_BYTES=$(parse_size_bytes "$GPU_POOL_SIZE")
TEMP_MEM_BYTES=$([ "$GPU_TEMP_MEMORY" = "AUTO" ] && echo "-1" || parse_size_bytes "$GPU_TEMP_MEMORY")

if [ "$GPU_ENABLED" = "false" ]; then
    [ -n "$MISS_POLICY" ]                                && _warn "GPU disabled: ignoring --miss-policy='$MISS_POLICY'"
    [ -n "$EVICTION_POLICY" ] && [ "$EVICTION_POLICY" != "none" ] && _warn "GPU disabled: ignoring --eviction-policy='$EVICTION_POLICY'"
    [ -n "$PLACEMENT" ]       && [ "$PLACEMENT"       != "none" ] && _warn "GPU disabled: ignoring --placement='$PLACEMENT'"
    MISS_POLICY=""; EVICTION_POLICY="none"; PLACEMENT="none"
fi

# ─── Strategy resolution ─────────────────────────────────────────────────────
STRATEGY=$(echo "$STRATEGY" | tr '[:upper:]' '[:lower:]')
case "$STRATEGY" in
    naive)
        SCHEDULING_STRATEGY_JSON='"naive"'
        HETERAG_ENABLED_JSON="false"; VECTORLITERAG_ENABLED_JSON="false"; OURS_IPC_ENABLED_JSON="false"
        OURS_NPROBE_MINIBATCH=0
        ;;
    heterag|literag)
        if [ "$STRATEGY" = "heterag" ]; then
            SCHEDULING_STRATEGY_JSON='"heterag"'
            HETERAG_ENABLED_JSON="true"; VECTORLITERAG_ENABLED_JSON="false"; OURS_IPC_ENABLED_JSON="false"
            HETERAG_NPROBE_MINIBATCH="${HETERAG_NPROBE_MINIBATCH:-$((NPROBE / 4))}"
        else
            SCHEDULING_STRATEGY_JSON='"literag"'
            HETERAG_ENABLED_JSON="false"; VECTORLITERAG_ENABLED_JSON="true"; OURS_IPC_ENABLED_JSON="false"
            VECTORLITERAG_NPROBE_MINIBATCH="${VECTORLITERAG_NPROBE_MINIBATCH:-$((NPROBE / 4))}"
        fi
        # Clean-baseline overrides (disable Mosaic session-aware & C++ fast-path)
        SCHEDULER_TYPE="fifo"
        ACTIVATION_DECAY_INTERVAL="0"
        CLUSTER_POLICY_TYPE="none"
        ENABLE_CROSS_SESSION_HOT="false"; ENABLE_SESSION_CLUSTERING="false"
        SHARD_THREADED="false"; FASTPATH_ENABLED="false"; USE_RWLOCK="false"
        if [ "$PLACEMENT_EXPLICIT" -eq 0 ]; then
            PLACEMENT="random"; PLACEMENT_PARAMS_JSON='{"seed": 42}'
        fi
        if [ "$POOL_SIZE_BYTES" -gt 0 ] 2>/dev/null; then
            GPU_POOL_CHUNK_SIZE_BYTES="$POOL_SIZE_BYTES"
        else
            _warn "${STRATEGY}: GPU_POOL_SIZE=auto; single-chunk mode requires explicit FAISS_GPU_POOL_SIZE. Falling back to 64 MiB chunks."
        fi
        ;;
    ours)
        SCHEDULING_STRATEGY_JSON='"ours"'
        HETERAG_ENABLED_JSON="false"; VECTORLITERAG_ENABLED_JSON="false"; OURS_IPC_ENABLED_JSON="true"
        OURS_NPROBE_MINIBATCH="${OURS_NPROBE_MINIBATCH:-$((NPROBE / 4))}"
        ;;
    *)
        _error "Unknown strategy: $STRATEGY (expected: naive|heterag|literag|ours)"
        exit 1
        ;;
esac

if [ "$STABLE_SWAP_ENABLED" = "auto" ]; then
    if [ "$STRATEGY" = "ours" ]; then
        STABLE_SWAP_ENABLED="true"
    else
        STABLE_SWAP_ENABLED="false"
    fi
fi

if [ "$PLACEMENT" = "profile_bfd" ] && { [ "$PLACEMENT_PARAMS_JSON" = "{}" ] || [ "$PLACEMENT_PARAMS_JSON" = "{\\}" ]; }; then
    PLACEMENT_PARAMS_JSON='{"profile_required": true, "candidate_pool_size": 0}'
fi

# ─── JSON normalization ──────────────────────────────────────────────────────
GPU_DEVICES_JSON="[$(IFS=,; echo "${GPU_DEVICE_ARRAY[*]}")]"
EMBEDDING_USE_CPU_JSON=$(_to_json_bool "$EMBEDDING_USE_CPU")
RETRIEVAL_USE_FP16_JSON=$(_to_json_bool "$RETRIEVAL_USE_FP16")
USE_SENTENCE_TRANSFORMER_JSON=$(_to_json_bool "$USE_SENTENCE_TRANSFORMER")
SHARD_THREADED_JSON=$(_to_json_bool "$SHARD_THREADED")
FASTPATH_ENABLED_JSON=$(_to_json_bool "$FASTPATH_ENABLED")
USE_RWLOCK_JSON=$(_to_json_bool "$USE_RWLOCK")
SCALE_PROFILE_ENABLED_JSON=$(_to_json_bool "$SCALE_PROFILE_ENABLED")
STABLE_SWAP_ENABLED_JSON=$(_to_json_bool "$STABLE_SWAP_ENABLED")
ENABLE_CROSS_SESSION_HOT_JSON=$(_to_json_bool "$ENABLE_CROSS_SESSION_HOT")
ENABLE_SESSION_CLUSTERING_JSON=$(_to_json_bool "$ENABLE_SESSION_CLUSTERING")

OMP_THREADS_PER_SHARD_JSON=$(_to_json_int_or_null "$OMP_THREADS_PER_SHARD")
CPU_OFFLOAD_PROFILE_LOG_JSON=$(_to_json_str_or_null "$CPU_OFFLOAD_PROFILE_LOG")
SCALE_PROFILE_LOG_JSON=$(_to_json_str_or_null "$SCALE_PROFILE_LOG")

# Embedder physical -> logical remap
if [ -n "$EMBEDDING_DEVICES" ]; then
    IFS=',' read -ra _emb <<< "$EMBEDDING_DEVICES"
    _ids=()
    for phys in "${_emb[@]}"; do
        _logical=""
        for j in "${!GPU_DEVICE_ARRAY_PHYSICAL[@]}"; do
            [ "${GPU_DEVICE_ARRAY_PHYSICAL[$j]}" = "$phys" ] && { _logical="$j"; break; }
        done
        [ -n "$_logical" ] || { _error "EMBEDDING_DEVICES=${EMBEDDING_DEVICES} contains GPU ${phys} not in FAISS_GPU_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"; exit 1; }
        _ids+=("$_logical")
    done
    EMBEDDING_DEVICES_JSON="[$(IFS=,; echo "${_ids[*]}")]"
    EMB_LOGICAL0="${_ids[0]:-0}"
else
    EMBEDDING_DEVICES_JSON="null"
    EMB_LOGICAL0=0
fi

# ─── Render JSON config ──────────────────────────────────────────────────────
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
    "retrieval_use_fp16": ${RETRIEVAL_USE_FP16_JSON},
    "retrieval_pooling_method": "mean",
    "return_embedding": false,
    "larger_topk": 30,
    "use_sentence_transformer": ${USE_SENTENCE_TRANSFORMER_JSON},

    "gpu_enabled": ${GPU_ENABLED},
    "gpu_ngpu": ${GPU_NGPU},
    "gpu_devices": ${GPU_DEVICES_JSON},
    "gpu_shard": ${GPU_SHARD},
    "gpu_shard_type": ${GPU_SHARD_TYPE},
    "gpu_common_ivf_quantizer": ${GPU_COMMON_IVF},
    "gpu_pool_size_bytes": ${POOL_SIZE_BYTES},
    "gpu_temp_memory_bytes": ${TEMP_MEM_BYTES},
    "gpu_pool_chunk_size_bytes": ${GPU_POOL_CHUNK_SIZE_BYTES},
    "gpu_use_cuvs": false,

    "nprobe": ${NPROBE},
    "eviction_policy": "${EVICTION_POLICY}",
    "eviction_max_attempts": 64,
    "gpu_miss_policy": "${MISS_POLICY}",
    "gpu_ivf_placement_strategy": "${PLACEMENT}",
    "gpu_ivf_placement_params": ${PLACEMENT_PARAMS_JSON},
    "gpu_no_copy_evict": ${NO_COPY_EVICT},

    "async_enabled": ${ASYNC_ENABLED},
    "async_scheduler_type": "${SCHEDULER_TYPE}",
    "async_scheduler_params": {},
    "async_max_batch_size": ${MAX_BATCH_SIZE},
    "async_max_wait_ms": 10,
    "async_step_interval_ms": 5,
    "async_queue_size": 1024,
    "async_idle_sleep_s": 0.005,

    "cluster_policy_type": "${CLUSTER_POLICY_TYPE}",
    "cluster_stats_refresh_interval_ms": 100,
    "activation_decay_interval": ${ACTIVATION_DECAY_INTERVAL},

    "enable_cross_session_hot": ${ENABLE_CROSS_SESSION_HOT_JSON},
    "global_popularity_params": {
      "decay": 0.95,
      "refresh_interval": 50,
      "hot_percentile": 0.95,
      "prune_below": 0.1
    },
    "enable_session_clustering": ${ENABLE_SESSION_CLUSTERING_JSON},
    "session_clustering_params": {
      "k": 8,
      "min_jaccard_new_cluster": 0.10,
      "centroid_max_size": 1024,
      "group_top_k": 64
    },
    "unified_score_params": {
      "alpha_lfu": 0.6,
      "beta_protect": 0.2,
      "gamma_hint": 0.2
    },

    "embedding_use_cpu": ${EMBEDDING_USE_CPU_JSON},
    "embedding_tp_size": ${EMBEDDING_TP_SIZE},
    "embedding_devices": ${EMBEDDING_DEVICES_JSON},

    "scheduling_strategy": ${SCHEDULING_STRATEGY_JSON},
    "heterag_enabled": ${HETERAG_ENABLED_JSON},
    "heterag_nprobe_minibatch": ${HETERAG_NPROBE_MINIBATCH:-0},
    "heterag_reorder_enabled": true,
    "heterag_cpu_gpu_split_enabled": true,
    "heterag_spec_total_size": ${HETERAG_SPEC_TOTAL_SIZE:-0},
    "vectorliterag_enabled": ${VECTORLITERAG_ENABLED_JSON},
    "vectorliterag_nprobe_minibatch": ${VECTORLITERAG_NPROBE_MINIBATCH:-0},
    "ours_ipc_enabled": ${OURS_IPC_ENABLED_JSON},
    "ours_nprobe_minibatch": ${OURS_NPROBE_MINIBATCH:-0},
    "ours_reorder_enabled": true,
    "ours_history_max_entries": 2048,
    "ours_residency_tracking_enabled": true,

    "async_trace_enabled": ${TRACE_ENABLED},
    "async_trace_output_dir": "${TRACE_OUTPUT_DIR}",
    "async_trace_basename": "${TRACE_BASENAME}",
    "stable_swap_enabled": ${STABLE_SWAP_ENABLED_JSON},

    "observability_enabled": ${OBS_ENABLED},
    "observability_output_dir": "${OBS_OUTPUT_DIR}",
    "observability_interval_s": 5.0,
    "observability_basename": "${OBS_BASENAME}",
    "observability_idle_pause_s": 5.0,

    "cpu_offload_omp_threads_per_shard": ${OMP_THREADS_PER_SHARD_JSON},
    "cpu_offload_shard_threaded": ${SHARD_THREADED_JSON},
    "cpu_offload_fastpath_enabled": ${FASTPATH_ENABLED_JSON},
    "use_rwlock": ${USE_RWLOCK_JSON},
    "cpu_offload_profile_log_path": ${CPU_OFFLOAD_PROFILE_LOG_JSON},
    "scale_profile_enabled": ${SCALE_PROFILE_ENABLED_JSON},
    "scale_profile_log_path": ${SCALE_PROFILE_LOG_JSON}
  }
}
ENDJSON

# ─── Banner ──────────────────────────────────────────────────────────────────
echo "=========================================="
_info "=== Faiss Engine Server ==="
_info "Bind:        http://${HOST}:${PORT}"
_info "Index:       ${INDEX_PATH}"
_info "Corpus:      ${CORPUS_PATH}"
_info "Model:       ${MODEL_PATH}"
_info "GPU:         ${GPU_ENABLED} (physical=${CUDA_VISIBLE_DEVICES:-none}, logical=${GPU_DEVICES}, ngpu=${GPU_NGPU}, shard=${GPU_SHARD}/type${GPU_SHARD_TYPE}, common_ivf=${GPU_COMMON_IVF})"
_info "Pool:        size=${GPU_POOL_SIZE} (${POOL_SIZE_BYTES}B), temp=${GPU_TEMP_MEMORY} (${TEMP_MEM_BYTES}B), chunk=${GPU_POOL_CHUNK_SIZE_BYTES}B"
_info "Retrieval:   nprobe=${NPROBE}, topk=${TOPK}, eviction=${EVICTION_POLICY}, miss=${MISS_POLICY}, placement=${PLACEMENT}"
_info "Strategy:    ${STRATEGY} (heterag=${HETERAG_ENABLED_JSON}, literag=${VECTORLITERAG_ENABLED_JSON}, ours=${OURS_IPC_ENABLED_JSON}, stable_swap=${STABLE_SWAP_ENABLED_JSON})"
_info "Async:       on=${ASYNC_ENABLED} scheduler=${SCHEDULER_TYPE} batch=${MAX_BATCH_SIZE}"
_info "CO-HighRPS:  omp=${OMP_THREADS_PER_SHARD:-auto} shard_threaded=${SHARD_THREADED_JSON} fastpath=${FASTPATH_ENABLED_JSON} rwlock=${USE_RWLOCK_JSON}"
_info "SessAware:   activation_decay=${ACTIVATION_DECAY_INTERVAL} cluster_policy=${CLUSTER_POLICY_TYPE} cross_hot=${ENABLE_CROSS_SESSION_HOT_JSON} cluster=${ENABLE_SESSION_CLUSTERING_JSON}"
_info "Embedder:    cpu=${EMBEDDING_USE_CPU} tp=${EMBEDDING_TP_SIZE} devices=${EMBEDDING_DEVICES:-auto} fp16=${RETRIEVAL_USE_FP16}"
_info "Log:         level=${LOG_LEVEL} dir=${LOG_DIR}"
echo ""

mkdir -p "$LOG_DIR"
[ "$OBS_ENABLED" = "true" ] && mkdir -p "$OBS_OUTPUT_DIR"

_info "InfUMA SHM paths (created after startup):"
for dev_id in "${GPU_DEVICE_ARRAY[@]}"; do
    echo "  MemInfo:     /dev/shm/faiss_gpu_pool_meminfo_${dev_id}"
    echo "  ServingInfo: /dev/shm/faiss_serving_info_${dev_id}"
done
echo "=========================================="

# ─── Arm the embedder offload / remote-client patch in THIS faiss process ─────
if [ "$_EO_OFFLOAD" = "true" ]; then
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/scripts/embedder_offload_env.sh"
    embedder_offload_enable "${REPO_ROOT}"
    export EMBEDDER_OFFLOAD_SHM="${EMBEDDER_OFFLOAD_SHM:-1}"
    export EMBEDDER_OFFLOAD_SHM_DEVICE="${EMBEDDER_OFFLOAD_SHM_DEVICE:-${EMB_LOGICAL0:-0}}"
    _info "embedder_offload armed: SHM=${EMBEDDER_OFFLOAD_SHM} dev=${EMBEDDER_OFFLOAD_SHM_DEVICE} active=${EMBEDDER_OFFLOAD_ACTIVE:-0}"
elif [ "$_EO_REMOTE" = "true" ]; then
    _eo_site="${REPO_ROOT}/scripts/embedder_offload_sitecustomize"
    case ":${PYTHONPATH:-}:" in *":${_eo_site}:"*) ;; *) export PYTHONPATH="${_eo_site}${PYTHONPATH:+:${PYTHONPATH}}";; esac
    case ":${PYTHONPATH:-}:" in *":${REPO_ROOT}:"*) ;; *) export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}";; esac
    _info "embedder remote-client armed: url=${FAISS_EMBEDDER_URL:-<unset>}"
fi

exec "$PYTHON_BIN" -m faiss.server.main \
    --config "$TMPCONFIG" \
    --host "$HOST" \
    --port "$PORT" \
    --log-level "$LOG_LEVEL"
