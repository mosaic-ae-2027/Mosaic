#!/usr/bin/env bash
# Search-R1 baseline: fresh SGLang, ThunderAgent+SGLang, vLLM, or Continuum,
# plus fully GPU-resident embedder/IVF for each RPS point. No KVCached, AMS,
# GMM, or CMM control path is enabled in any arm.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Llama-3.3-70B-Instruct}"
EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
INDEX_PATH="${INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
LLM_PORT="${LLM_PORT:-18000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
THUNDERAGENT_PORT="${THUNDERAGENT_PORT:-18301}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
# SGLang applies this fraction to the memory free when it starts.  Retrieval
# starts first and already owns the full IVF/embedder residency, so 0.90 leaves
# 10% of that remaining envelope as headroom and yields about 14--15 GiB KV.
SGL_MEM_FRACTION_STATIC="${SGL_MEM_FRACTION_STATIC:-0.90}"
SGLANG_PYTHON="${SGLANG_PYTHON:-/usr/bin/python3.12}"
FAISS_PYTHON="${FAISS_PYTHON:-/usr/bin/python3}"
THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-/usr/bin/python3}"
VLLM_PYTHON="${VLLM_PYTHON:-/usr/bin/python3}"
CONTINUUM_PYTHON="${CONTINUUM_PYTHON:-${REPO_DIR}/../vllm-continuum/.venv-continuum/bin/python}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.66}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
CONTINUUM_GUIDED_BACKEND="${CONTINUUM_GUIDED_BACKEND:-guidance}"

NUM_REQUESTS="${NUM_REQUESTS:-500}"
CONCURRENCY="${CONCURRENCY:-500}"
RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY:-16}"
RPS_CASES="${RPS_CASES:-3 4}"
BASELINE_MODE="${BASELINE_MODE:-thunderagent}"
NPROBE="${NPROBE:-512}"
FAISS_MAX_BATCH_SIZE="${FAISS_MAX_BATCH_SIZE:-16}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-1200}"
TELEMETRY_INTERVAL_SECONDS="${TELEMETRY_INTERVAL_SECONDS:-2}"
REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN:-poisson}"

case "${BASELINE_MODE}" in
  thunderagent|direct|vllm|continuum) ;;
  *) echo "BASELINE_MODE must be thunderagent, direct, vllm, or continuum: ${BASELINE_MODE}" >&2; exit 2 ;;
esac
SWEEP_ID="${SWEEP_ID:-search-r1-llama70b-naive-${BASELINE_MODE}-fullgpu-$(date -u +%Y%m%d-%H%M%S)-$$}"
SWEEP_DIR="${SWEEP_DIR:-${REPO_DIR}/results/retrieval_baselines/${SWEEP_ID}}"
mkdir -p "${SWEEP_DIR}"

declare -a OWNED_PIDS=()
declare -a OWNED_PGIDS=()

record_process() {
  local pid="$1" pgid
  pgid="$(ps -o pgid= -p "${pid}" | tr -d ' ')"
  OWNED_PIDS+=("${pid}")
  OWNED_PGIDS+=("${pgid}")
}

stop_services() {
  local i pgid pid
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" ]] || continue
    kill -TERM -- "-${pgid}" 2>/dev/null || true
  done
  for _ in $(seq 1 100); do
    local alive=0
    for pid in "${OWNED_PIDS[@]}"; do
      kill -0 "${pid}" 2>/dev/null && alive=1
    done
    ((alive == 0)) && break
    sleep 0.1
  done
  for ((i=${#OWNED_PGIDS[@]}-1; i>=0; i--)); do
    pgid="${OWNED_PGIDS[i]}"
    [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" ]] || continue
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  done
  wait "${OWNED_PIDS[@]}" 2>/dev/null || true
  OWNED_PIDS=()
  OWNED_PGIDS=()
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  stop_services
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

health_ready() {
  curl --noproxy '*' --fail --silent --max-time 2 "$1" >/dev/null 2>&1
}

wait_http() {
  local pid="$1" url="$2" label="$3" elapsed=0
  while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
    kill -0 "${pid}" 2>/dev/null || {
      echo "${label} exited during startup" >&2
      return 1
    }
    health_ready "${url}" && return 0
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "timed out waiting for ${label}: ${url}" >&2
  return 1
}

require_free_port() {
  local port="$1"
  if health_ready "http://127.0.0.1:${port}/health" ||
     "${FAISS_PYTHON}" - "${port}" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket(); s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    raise SystemExit(1)
raise SystemExit(0)
PY
  then
    echo "port ${port} is already in use" >&2
    return 1
  fi
}

start_retrieval() {
  local case_dir="$1"
  local embedder_devices="cuda:0,cuda:1,cuda:2,cuda:3"
  env \
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    PYTHON="${FAISS_PYTHON}" \
    EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
    EMBEDDER_DEVICE=cuda:0 \
    EMBEDDER_DEVICES="${embedder_devices}" \
    EMBEDDER_USE_FP16=1 \
    EMBEDDER_OFFLOAD=0 EMBEDDER_OFFLOAD_SHM=0 \
    AMS_WEIGHT_TRACKING_ENABLE=0 \
    FAISS_MODEL_PATH="${EMBEDDER_MODEL_PATH}" \
    FAISS_GPU_DEVICES="${GPU_IDS}" \
    FAISS_STABLE_SWAP_ENABLED=false \
    FAISS_ENABLE_CROSS_SESSION_HOT=false \
    FAISS_ENABLE_SESSION_CLUSTERING=false \
    FAISS_TRACE_OUTPUT_DIR="${case_dir}/faiss-trace" \
    FAISS_OBS_OUTPUT_DIR="${case_dir}/faiss-observability" \
    setsid bash "${SCRIPT_DIR}/launch_faiss_embedder_split.sh" \
      --gpu --strategy naive --scheduler fifo \
      --port "${RETRIEVAL_PORT}" --gpu-devices "${GPU_IDS}" \
      --gpu-pool-size 21GB --gpu-temp-memory 512MB \
      --index-path "${INDEX_PATH}" --corpus-path "${CORPUS_PATH}" \
      --model-path "${EMBEDDER_MODEL_PATH}" \
      --nprobe "${NPROBE}" --topk 5 \
      --max-batch-size "${FAISS_MAX_BATCH_SIZE}" \
      --placement largest --miss-policy cpu_offload --eviction-policy none \
      >"${case_dir}/retrieval.server.log" 2>&1 &
  RETRIEVAL_PID=$!
  record_process "${RETRIEVAL_PID}"
  wait_http "${RETRIEVAL_PID}" \
    "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" retrieval
}

assert_full_gpu_residency() {
  local output="$1"
  curl --noproxy '*' --fail --silent --max-time 30 \
    "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/admin/snapshot?include_cluster_stats=false&include_chunk_free=true&include_adapter_stats=false" \
    >"${output}"
  "${FAISS_PYTHON}" - "${output}" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
if state.get("engine_class") == "_UnavailableEngine":
    raise SystemExit("Faiss engine initialization failed")
evicted = state.get("evicted_lists") or {}
shards = state.get("shard_load") or {}
off_gpu = {str(k): len(v or []) for k, v in evicted.items()}
if len(off_gpu) != 4 or any(off_gpu.values()):
    raise SystemExit(f"IVF is not fully GPU resident: off_gpu_lists={off_gpu}")
print(json.dumps({"shard_load": shards, "off_gpu_lists": off_gpu}, sort_keys=True))
PY
}

start_sglang() {
  local case_dir="$1"
  env -u ENABLE_KVCACHED -u KVCACHED_AUTOPATCH \
    -u KVCACHED_PATCH_FEATURES -u KVCACHED_PATCH_FEATURES_EXTRA \
    -u SGLANG_SESSION_ENABLE \
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    setsid "${SGLANG_PYTHON}" -m sglang.launch_server \
      --model "${MODEL_PATH}" --trust-remote-code \
      --host 127.0.0.1 --port "${LLM_PORT}" --tp "${TP_SIZE}" \
      --mem-fraction-static "${SGL_MEM_FRACTION_STATIC}" \
      --context-length "${CONTEXT_LENGTH}" \
      --enable-cache-report --enable-metrics --skip-server-warmup \
      >"${case_dir}/sglang.server.log" 2>&1 &
  SGLANG_PID=$!
  record_process "${SGLANG_PID}"
  # /health can transiently return 200 before the TP scheduler publishes its
  # model/capacity state.  ThunderAgent reads capacity only while bootstrapping,
  # so first wait for the model endpoint, then trigger SGLang's scheduler health
  # probe, and finally gate on the same capacity endpoint ThunderAgent consumes.
  wait_http "${SGLANG_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" sglang-models
  wait_http "${SGLANG_PID}" "http://127.0.0.1:${LLM_PORT}/health" sglang-scheduler
  wait_http "${SGLANG_PID}" "http://127.0.0.1:${LLM_PORT}/get_server_info" sglang-capacity
}

start_vllm() {
  local case_dir="$1"
  local eager_args=()
  [[ "${VLLM_ENFORCE_EAGER}" == "1" ]] && eager_args=(--enforce-eager)
  env \
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
    VLLM_SERVER_DEV_MODE=1 PYTHONNOUSERSITE=1 \
    setsid "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" --served-model-name "${MODEL_PATH}" \
      --host 127.0.0.1 --port "${LLM_PORT}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
      --max-model-len "${CONTEXT_LENGTH}" \
      --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}" \
      --enable-prefix-caching --enable-prompt-tokens-details \
      --structured-outputs-config '{"backend":"xgrammar"}' \
      --attention-backend FLASHINFER \
      --disable-hybrid-kv-cache-manager \
      "${eager_args[@]}" \
      >"${case_dir}/vllm.server.log" 2>&1 &
  VLLM_PID=$!
  record_process "${VLLM_PID}"
  wait_http "${VLLM_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" vllm
}

start_continuum() {
  local case_dir="$1"
  local eager_args=()
  [[ "${VLLM_ENFORCE_EAGER}" == "1" ]] && eager_args=(--enforce-eager)
  env \
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
    VLLM_SERVER_DEV_MODE=1 VLLM_ATTENTION_BACKEND=FLASHINFER \
    PYTHONNOUSERSITE=1 \
    setsid "${CONTINUUM_PYTHON}" -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" --served-model-name "${MODEL_PATH}" \
      --host 127.0.0.1 --port "${LLM_PORT}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --scheduling-policy continuum \
      --guided-decoding-backend "${CONTINUUM_GUIDED_BACKEND}" \
      --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
      --max-model-len "${CONTEXT_LENGTH}" \
      --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}" \
      --enable-prefix-caching --enable-prompt-tokens-details \
      --disable-hybrid-kv-cache-manager \
      "${eager_args[@]}" \
      >"${case_dir}/continuum.server.log" 2>&1 &
  CONTINUUM_PID=$!
  record_process "${CONTINUUM_PID}"
  wait_http "${CONTINUUM_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" continuum
}

start_llm() {
  local case_dir="$1"
  case "${BASELINE_MODE}" in
    direct|thunderagent) start_sglang "${case_dir}" ;;
    vllm) start_vllm "${case_dir}" ;;
    continuum) start_continuum "${case_dir}" ;;
  esac
}

start_thunderagent() {
  local case_dir="$1"
  env \
    PATH="$(dirname "${THUNDERAGENT_PYTHON}"):/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    LLM_ENGINE=sglang LLM_PORT="${LLM_PORT}" \
    THUNDERAGENT_PORT="${THUNDERAGENT_PORT}" \
    THUNDERAGENT_HOST=127.0.0.1 THUNDERAGENT_ROUTER=tr \
    THUNDERAGENT_METRICS=1 \
    no_proxy="${no_proxy}" NO_PROXY="${NO_PROXY}" \
    THUNDERAGENT_PROFILE_DIR="${case_dir}/thunderagent-profile" \
    setsid bash "${SCRIPT_DIR}/start_thunderagent.sh" \
      >"${case_dir}/thunderagent.log" 2>&1 &
  THUNDERAGENT_PID=$!
  record_process "${THUNDERAGENT_PID}"
  wait_http "${THUNDERAGENT_PID}" \
    "http://127.0.0.1:${THUNDERAGENT_PORT}/health" thunderagent
}

start_telemetry() {
  local case_dir="$1"
  ((TELEMETRY_INTERVAL_SECONDS > 0)) || return 0
  setsid nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits --loop="${TELEMETRY_INTERVAL_SECONDS}" \
    >"${case_dir}/gpu-telemetry.csv" 2>"${case_dir}/gpu-telemetry.log" &
  TELEMETRY_PID=$!
  record_process "${TELEMETRY_PID}"
}

run_replay() {
  local rps="$1" case_dir="$2"
  local llm_proxy=none thunderagent_base_url="" llm_engine="${BASELINE_MODE}"
  local sglang_session_enable=0
  case "${BASELINE_MODE}" in
    direct)
      llm_engine=sglang
      sglang_session_enable=1
      ;;
    thunderagent)
      llm_engine=sglang
      llm_proxy=thunderagent
      thunderagent_base_url="http://127.0.0.1:${THUNDERAGENT_PORT}"
      ;;
  esac
  (
    cd "${REPO_DIR}/agent_playground/Search-R1/scripts/inference_test"
    env \
      PYTHON="${FAISS_PYTHON}" \
      MODEL="${MODEL_PATH}" REPLAY_MODEL="${MODEL_PATH}" \
      REPLAY_RECORDS="${SEARCH_R1_RECORDS}" \
      REPLAY_NO_THINKING=0 REPLAY_STOP_ON_MISMATCH=0 \
      REPLAY_CONSTRAINT=ebnf \
      REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN}" \
      REPLAY_PROGRAM_SIGNAL_ENABLE=1 \
      LLM_ENGINE="${llm_engine}" REPLAY_LLM_ENGINE="${llm_engine}" \
      LLM_PROXY="${llm_proxy}" \
      LLM_PORT="${LLM_PORT}" REPLAY_LLM_PORT="${LLM_PORT}" \
      THUNDERAGENT_PORT="${THUNDERAGENT_PORT}" \
      THUNDERAGENT_BASE_URL="${thunderagent_base_url}" \
      RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      RETRIEVAL_SERVER_URL="http://127.0.0.1:${RETRIEVAL_PORT}" \
      SGLANG_SESSION_ENABLE="${sglang_session_enable}" \
      RPS="${rps}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY}" \
      NUM_REQUESTS="${NUM_REQUESTS}" OUTPUT_DIR="${case_dir}/workload" \
      FLUSH_CACHE_BEFORE_RUN=0 \
      bash ./run_test.sh
  ) >"${case_dir}/workload.log" 2>&1
}

validate_summary() {
  local summary="$1" expected_rps="$2"
  local expected_engine="${BASELINE_MODE}"
  [[ "${BASELINE_MODE}" == "direct" || "${BASELINE_MODE}" == "thunderagent" ]] \
    && expected_engine=sglang
  "${FAISS_PYTHON}" - "${summary}" "${NUM_REQUESTS}" "${expected_rps}" \
    "${expected_engine}" "${RETRIEVAL_CONCURRENCY}" "${REPLAY_ARRIVAL_PATTERN}" <<'PY'
import json, math, sys
from pathlib import Path
path = Path(sys.argv[1])
expected = int(sys.argv[2])
expected_rps = float(sys.argv[3])
expected_engine = sys.argv[4]
expected_retrieval_concurrency = int(sys.argv[5])
requested_pattern = sys.argv[6]
if not path.is_file():
    raise SystemExit(f"missing workload summary: {path}")
value = json.loads(path.read_text())
if int(value.get("count", -1)) != expected or int(value.get("success", -1)) != expected:
    raise SystemExit(f"incomplete workload: {value.get('success')}/{value.get('count')}")
config = value.get("config") or {}
if not math.isclose(float(config.get("rps", float("nan"))), expected_rps):
    raise SystemExit(f"unexpected rps: {config.get('rps')}")
if config.get("llm_engine") != expected_engine:
    raise SystemExit(f"unexpected llm engine: {config.get('llm_engine')}")
if int(config.get("retrieval_concurrency", -1)) != expected_retrieval_concurrency:
    raise SystemExit(f"unexpected retrieval concurrency: {config.get('retrieval_concurrency')}")
if bool(config.get("no_thinking", True)):
    raise SystemExit("recorded thinking was disabled")
expected_pattern = "burst" if expected_rps < 0 else requested_pattern
if config.get("arrival_pattern") != expected_pattern:
    raise SystemExit(
        f"unexpected arrival pattern: {config.get('arrival_pattern')} != {expected_pattern}"
    )
PY
}

write_comparison() {
  "${FAISS_PYTHON}" - "${SWEEP_DIR}" \
    "${REPO_DIR}/results/retrieval_ours/search-r1-llama70b-rc16-full500-rps-inf-1-2-3-4-20260826-v1" \
    "${BASELINE_MODE}" ${RPS_CASES} <<'PY'
import csv, json, statistics, sys
from pathlib import Path

baseline, ours = map(Path, sys.argv[1:3])
mode = sys.argv[3]
rps_cases = sys.argv[4:]
baseline_name = {
    "direct": "naive SGLang",
    "thunderagent": "naive+ThunderAgent",
    "vllm": "vLLM",
    "continuum": "Continuum",
}[mode]
rows = []
for rps in rps_cases:
    for method, root in ((baseline_name, baseline), ("Ours-Full", ours)):
        p = root / f"rps-{rps}" / "workload" / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        latency = s.get("latency_ms") or {}
        usage = s.get("llm_usage") or {}
        row = {
            "rps": rps, "method": method,
            "success": s.get("success"), "count": s.get("count"),
            "elapsed_seconds": s.get("elapsed_s"),
            "throughput_rps": s.get("throughput_rps"),
            "avg_latency_ms": latency.get("avg"),
            "p90_latency_ms": latency.get("p90"),
            "p99_latency_ms": latency.get("p99"),
            "cache_hit_rate": usage.get("global_prefix_cache_hit_rate"),
        }
        telem = root / f"rps-{rps}" / "gpu-telemetry.csv"
        vals = []
        if telem.exists():
            for line in telem.read_text().splitlines():
                fields = [x.strip() for x in line.split(",")]
                if len(fields) >= 3:
                    try: vals.append(float(fields[2]))
                    except ValueError: pass
        row["gpu_util_mean"] = statistics.fmean(vals) if vals else None
        rows.append(row)

fields = ["rps", "method", "success", "count", "elapsed_seconds",
          "throughput_rps", "avg_latency_ms", "p90_latency_ms",
          "p99_latency_ms", "cache_hit_rate", "gpu_util_mean"]
with (baseline / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
(baseline / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
PY
}

for required in "${MODEL_PATH}" "${EMBEDDER_MODEL_PATH}" "${INDEX_PATH}" \
  "${CORPUS_PATH}" "${SEARCH_R1_RECORDS}"; do
  [[ -e "${required}" ]] || { echo "required path not found: ${required}" >&2; exit 2; }
done
[[ -x "${FAISS_PYTHON}" ]] || {
  echo "Faiss Python interpreter is not executable: ${FAISS_PYTHON}" >&2; exit 2;
}
case "${BASELINE_MODE}" in
  direct|thunderagent)
    [[ -x "${SGLANG_PYTHON}" ]] || {
      echo "SGLang Python interpreter is not executable: ${SGLANG_PYTHON}" >&2; exit 2;
    }
    "${SGLANG_PYTHON}" -c 'import sglang' >/dev/null
    ;;
  vllm)
    [[ -x "${VLLM_PYTHON}" ]] || {
      echo "vLLM Python interpreter is not executable: ${VLLM_PYTHON}" >&2; exit 2;
    }
    "${VLLM_PYTHON}" -c 'import vllm, vllm_grammar_stop_patch' >/dev/null
    ;;
  continuum)
    [[ -x "${CONTINUUM_PYTHON}" ]] || {
      echo "Continuum Python interpreter is not executable: ${CONTINUUM_PYTHON}" >&2; exit 2;
    }
    "${CONTINUUM_PYTHON}" -c \
      'import vllm, vllm_grammar_stop_patch; from vllm import SamplingParams' >/dev/null
    ;;
esac
if [[ "${BASELINE_MODE}" == "thunderagent" ]]; then
  [[ -x "${THUNDERAGENT_PYTHON}" ]] || {
    echo "ThunderAgent Python interpreter is not executable" >&2; exit 2;
  }
  "${THUNDERAGENT_PYTHON}" -c 'import ThunderAgent' >/dev/null
fi

cat >"${SWEEP_DIR}/sweep.config" <<EOF
model=${MODEL_PATH}
gpu_ids=${GPU_IDS}
tp_size=${TP_SIZE}
baseline_mode=${BASELINE_MODE}
kvcached=false
ams_gmm_cmm=false
faiss_strategy=naive
faiss_gpu_pool=21GB-full-index
faiss_miss_policy=cpu_offload-unused-when-fully-resident
embedder_devices=cuda:0,cuda:1,cuda:2,cuda:3
embedder_offload=false
sglang_mem_fraction_static=${SGL_MEM_FRACTION_STATIC}
vllm_python=${VLLM_PYTHON}
continuum_python=${CONTINUUM_PYTHON}
vllm_gpu_memory_utilization=${VLLM_GPU_MEMORY_UTILIZATION}
vllm_max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}
vllm_enforce_eager=${VLLM_ENFORCE_EAGER}
continuum_guided_backend=${CONTINUUM_GUIDED_BACKEND}
records=${SEARCH_R1_RECORDS}
num_requests=${NUM_REQUESTS}
concurrency=${CONCURRENCY}
retrieval_concurrency=${RETRIEVAL_CONCURRENCY}
rps_cases=${RPS_CASES}
replay_no_thinking=false
replay_arrival_pattern=${REPLAY_ARRIVAL_PATTERN}
nprobe=${NPROBE}
EOF

for rps in ${RPS_CASES}; do
  case_dir="${SWEEP_DIR}/rps-${rps}"
  mkdir -p "${case_dir}"
  echo "[baseline] starting fresh RPS=${rps}: ${case_dir}"
  require_free_port "${LLM_PORT}"
  require_free_port "${RETRIEVAL_PORT}"
  if [[ "${BASELINE_MODE}" == "thunderagent" ]]; then
    require_free_port "${THUNDERAGENT_PORT}"
  fi
  start_retrieval "${case_dir}"
  assert_full_gpu_residency "${case_dir}/retrieval-residency-before.json" \
    | tee "${case_dir}/retrieval-residency-check.txt"
  start_llm "${case_dir}"
  if [[ "${BASELINE_MODE}" == "thunderagent" ]]; then
    start_thunderagent "${case_dir}"
  fi
  nvidia-smi --query-gpu=index,memory.used,memory.total \
    --format=csv,noheader,nounits >"${case_dir}/gpu-memory-before.csv"
  start_telemetry "${case_dir}"
  run_replay "${rps}" "${case_dir}"
  assert_full_gpu_residency "${case_dir}/retrieval-residency-after.json" \
    | tee "${case_dir}/retrieval-residency-after-check.txt"
  validate_summary "${case_dir}/workload/summary.json" "${rps}"
  stop_services
  echo "[baseline] completed RPS=${rps}"
done

write_comparison | tee "${SWEEP_DIR}/comparison.stdout.json"
echo "[baseline] completed sweep: ${SWEEP_DIR}"
