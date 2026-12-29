#!/usr/bin/env bash
# Pure baseline: SGL via start_sglang_server_naive.sh (NO kvcached, NO ours
# patches), Faiss still fully CPU. Same RPS sweep as the CPU-Faiss ablation
# so we get an apples-to-apples comparison between:
#   1. ours_v18      = GPU Faiss + GMM + ours SGL + kvcached
#   2. ours+cpu_faiss = CPU Faiss + ours SGL + kvcached  (this is the "what
#      breaks if we lose GPU Faiss" point)
#   3. baseline       = CPU Faiss + plain SGLang (this script: "what breaks
#      if we lose BOTH GPU Faiss and the ours SGL stack")
#
# Differences vs run_ablation_cpu_faiss_sweep.sh:
#   - Uses start_sglang_server_naive.sh — plain `sglang.launch_server`, no
#     kvcached.autopatch import, no schedule-policy session, no KVCACHED_*
#     env vars.
#   - No InfUMA daemon, no KV budget shaping — SGLang owns the whole GPU
#     KV pool on its own (default mem_fraction_static).
#   - Output dir lives under inference_test/baseline/.

set -euo pipefail

export NO_COLOR=1
export TERM=dumb

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INFERENCE_ROOT="${PROJECT_ROOT}/agent_playground/Search-R1/scripts/inference_test"
VENV_ROOT="${VENV_ROOT:-${PROJECT_ROOT}}"
if [[ ! -x "${VENV_ROOT}/.venv/bin/python" ]]; then
  _candidate="$(cd "${SCRIPT_DIR}/../../../.." 2>/dev/null && pwd)"
  if [[ -n "${_candidate}" && -x "${_candidate}/.venv/bin/python" ]]; then
    VENV_ROOT="${_candidate}"
  fi
fi
VENV_PY="${VENV_PY:-${VENV_ROOT}/.venv/bin/python}"
VENV_BIN="${VENV_BIN:-${VENV_ROOT}/.venv/bin}"
SHARED_INFERENCE_ROOT="${SHARED_INFERENCE_ROOT:-${VENV_ROOT}/agent_playground/Search-R1/scripts/inference_test}"
RESULT_GROUP_BASE_DIR="${RESULT_GROUP_BASE_DIR:-${SHARED_INFERENCE_ROOT}/baseline}"

SGLANG_PYTHON="${SGLANG_PYTHON:-/usr/bin/python3}"
HOST_DRIVER_LIB_DIR="${HOST_DRIVER_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"
export LD_LIBRARY_PATH="${HOST_DRIVER_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

RUN_NAME="${RUN_NAME:-baseline-cpu-faiss-$(date +%Y%m%d-%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/log/${RUN_NAME}}"
RESULT_GROUP_DIR="${RESULT_GROUP_DIR:-${RESULT_GROUP_BASE_DIR}/${RUN_NAME}}"
SERVER_LOG_DIR="${RUN_ROOT}/server_logs"
TRACE_ROOT="${RUN_ROOT}/traces"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-/opt/mosaic-ae/Qwen3-4B/}"
MODEL_BASENAME="$(basename "${MODEL}" | tr '/' '_')"
SGLANG_PORT="${SGLANG_PORT:-30000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-8011}"
TP_SIZE="${TP_SIZE:-1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
USE_HICACHE="${USE_HICACHE:-1}"
HICACHE_SIZE="${HICACHE_SIZE:-80}"
CONCURRENCY="${CONCURRENCY:-256}"
REPLAY_RECORDS="${REPLAY_RECORDS:-${VENV_ROOT}/data/search-r1/records-1.jsonl}"
NUM_REQUESTS="${NUM_REQUESTS:-0}"
REPLAY_NO_THINKING="${REPLAY_NO_THINKING:-1}"
REPLAY_CONSTRAINT="${REPLAY_CONSTRAINT:-ebnf}"

# Match the CPU-Faiss ablation RPS list.
RPS_LIST="${RPS_LIST:--1 0.5 0.75 1 1.25 1.5 2 3 4}"

START_SERVICES="${START_SERVICES:-1}"
STOP_SERVICES_ON_EXIT="${STOP_SERVICES_ON_EXIT:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
PER_POINT_ISOLATION="${PER_POINT_ISOLATION:-1}"

FAISS_NPROBE="${FAISS_NPROBE:-512}"
FAISS_MAX_BATCH_SIZE="${FAISS_MAX_BATCH_SIZE:-8}"
FAISS_OMP_THREADS_PER_SHARD="${FAISS_OMP_THREADS_PER_SHARD:-}"

# Cap SGLang's GPU footprint (model weights + KV pool) to ~20 GB to align
# with the ours_v18 stack's effective virtual envelope while leaving enough
# activation headroom for concurrency=256 + 131k context. On a 24 GB 4090,
# mem-fraction-static=0.85 gives weights 7.56 GB + KV ~12.5 GB ≈ 20.4 GB.
# (0.92 = ~22 GB pre-allocated but only 0.8 GB free → OOM at first prefill.)
SGL_MEM_FRACTION_STATIC="${SGL_MEM_FRACTION_STATIC:-0.85}"

mkdir -p "${SERVER_LOG_DIR}" "${TRACE_ROOT}" "${RESULT_GROUP_DIR}"

log() { printf '[%s] %s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" "$*"; }
fail() { log "ERROR: $*"; exit 1; }

rps_dir_tag() {
  local rps="$1"
  if [[ "${rps}" == "-1" || "${rps}" == "inf" ]]; then
    printf 'rps-1'
  else
    printf 'rps%s' "${rps}"
  fi
}

declare -A REP_COUNT
rep_key_for_rps() {
  local rps="$1"
  if [[ "${rps}" == "-1" || "${rps}" == "inf" ]]; then
    printf 'rps_inf'
  else
    printf 'rps_%s' "$(echo "${rps}" | sed 's/\./p/g')"
  fi
}
point_tag_format() {
  local key="$1"
  local n="$2"
  printf '%s_rep%d' "${key}" "${n}"
}

port_is_open() {
  "${VENV_PY}" - "$1" <<'PY_PORT'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(); s.settimeout(1.0)
try:
    s.connect(("127.0.0.1", port))
except OSError:
    raise SystemExit(1)
else:
    raise SystemExit(0)
finally:
    s.close()
PY_PORT
}

require_port_closed() {
  local port="$1"
  if port_is_open "${port}"; then
    fail "port ${port} is already open; refusing to reuse an existing service"
  fi
}

wait_port_closed() {
  local port="$1" name="$2" timeout_s="${3:-60}"
  "${VENV_PY}" - "$port" "$name" "$timeout_s" <<'PY_WAIT_CLOSED'
import socket, sys, time
port, name, timeout_s = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
deadline = time.time() + timeout_s
while time.time() < deadline:
    s = socket.socket(); s.settimeout(1.0)
    try:
        s.connect(("127.0.0.1", port))
    except OSError:
        raise SystemExit(0)
    finally:
        s.close()
    time.sleep(1)
raise SystemExit(f"timed out waiting for {name} port {port} to close")
PY_WAIT_CLOSED
}

wait_url() {
  local url="$1" name="$2" timeout_s="${3:-600}" pid="${4:-}"
  "${VENV_PY}" - "$url" "$name" "$timeout_s" "$pid" <<'PY_WAIT'
import os, sys, time, urllib.request
url, name, timeout_s, pid_s = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
pid = int(pid_s) if pid_s else None
deadline = time.time() + timeout_s
last = None
while time.time() < deadline:
    if pid is not None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise SystemExit(f"{name} process {pid} exited while waiting for {url}; last readiness error: {last}")
        except PermissionError:
            pass
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            if 200 <= resp.status < 500:
                print(f"{name} ready: {url}")
                raise SystemExit(0)
    except Exception as exc:
        last = exc
    time.sleep(2)
raise SystemExit(f"timed out waiting for {name} at {url}: {last}")
PY_WAIT
}

write_experiment_config() {
  {
    echo "RUN_NAME=${RUN_NAME}"
    echo "RUN_ROOT=${RUN_ROOT}"
    echo "RESULT_GROUP_BASE_DIR=${RESULT_GROUP_BASE_DIR}"
    echo "RESULT_GROUP_DIR=${RESULT_GROUP_DIR}"
    echo "PER_POINT_ISOLATION=${PER_POINT_ISOLATION}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "MODEL=${MODEL}"
    echo "SGLANG_PYTHON=${SGLANG_PYTHON}"
    echo "HOST_DRIVER_LIB_DIR=${HOST_DRIVER_LIB_DIR}"
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
    echo "SGLANG_PORT=${SGLANG_PORT}"
    echo "RETRIEVAL_PORT=${RETRIEVAL_PORT}"
    echo "REPLAY_RECORDS=${REPLAY_RECORDS}"
    echo "NUM_REQUESTS=${NUM_REQUESTS}"
    echo "CONCURRENCY=${CONCURRENCY}"
    echo "RPS_LIST=${RPS_LIST}"
    echo "FAISS_DEVICE=cpu"
    echo "FAISS_EMBEDDING_USE_CPU=true"
    echo "FAISS_RETRIEVAL_USE_FP16=false"
    echo "FAISS_NPROBE=${FAISS_NPROBE}"
    echo "FAISS_MAX_BATCH_SIZE=${FAISS_MAX_BATCH_SIZE}"
    echo "SGL_PROFILE=naive (start_sglang_server_naive.sh; no kvcached patches)"
    echo "USE_HICACHE=${USE_HICACHE}"
    echo "HICACHE_SIZE=${HICACHE_SIZE}"
    echo "CONTEXT_LENGTH=${CONTEXT_LENGTH}"
    echo "SGL_MEM_FRACTION_STATIC=${SGL_MEM_FRACTION_STATIC}"
    echo "BASELINE=plain_sglang_no_kvcached_no_infuma_cpu_faiss"
    echo "INDEPENDENCE=per-RPS fresh Faiss + fresh SGLang"
  } > "${RUN_ROOT}/experiment_config.env"
}

FAISS_PID=""
SGLANG_PID=""
FAISS_PGID=""
SGLANG_PGID=""
stop_point_services() {
  local tag="${1:-cleanup}"
  set +e
  if [[ -n "${SGLANG_PGID}" ]]; then kill -- -"${SGLANG_PGID}" 2>/dev/null || true
  elif [[ -n "${SGLANG_PID}" ]]; then kill "${SGLANG_PID}" 2>/dev/null || true; fi
  if [[ -n "${FAISS_PGID}" ]]; then kill -- -"${FAISS_PGID}" 2>/dev/null || true
  elif [[ -n "${FAISS_PID}" ]]; then kill "${FAISS_PID}" 2>/dev/null || true; fi
  sleep 2
  if [[ -n "${SGLANG_PGID}" ]]; then kill -9 -- -"${SGLANG_PGID}" 2>/dev/null || true
  elif [[ -n "${SGLANG_PID}" ]]; then kill -9 "${SGLANG_PID}" 2>/dev/null || true; fi
  if [[ -n "${FAISS_PGID}" ]]; then kill -9 -- -"${FAISS_PGID}" 2>/dev/null || true
  elif [[ -n "${FAISS_PID}" ]]; then kill -9 "${FAISS_PID}" 2>/dev/null || true; fi
  if [[ -n "${SGLANG_PID}" ]]; then wait "${SGLANG_PID}" 2>/dev/null || true; fi
  if [[ -n "${FAISS_PID}" ]]; then wait "${FAISS_PID}" 2>/dev/null || true; fi
  SGLANG_PID=""; FAISS_PID=""; SGLANG_PGID=""; FAISS_PGID=""
  wait_port_closed "${SGLANG_PORT}" "sglang" 60 || true
  wait_port_closed "${RETRIEVAL_PORT}" "faiss" 60 || true
  set -e
}

cleanup() {
  local status=$?
  set +e
  if [[ "${STOP_SERVICES_ON_EXIT}" == "1" ]]; then
    stop_point_services "cleanup" || true
  fi
  exit ${status}
}
trap cleanup EXIT INT TERM

capture_pgid() {
  local pid="$1"
  [[ -z "${pid}" ]] && return 0
  ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' '
}

start_faiss_cpu() {
  local tag="${1:-global}"
  local faiss_log_dir="${SERVER_LOG_DIR}/${tag}/faiss"
  local faiss_trace_dir="${TRACE_ROOT}/faiss/${tag}"
  local faiss_obs_dir="${TRACE_ROOT}/faiss_observability/${tag}"
  log "starting isolated CPU-only Faiss for ${tag} on port ${RETRIEVAL_PORT} with .venv"
  mkdir -p "${faiss_log_dir}" "${faiss_trace_dir}" "${faiss_obs_dir}"
  (
    export CUDA_VISIBLE_DEVICES=""
    export PYTHON="${VENV_PY}"
    export PATH="${VENV_BIN}:${PATH}"
    export FAISS_SERVER_PORT="${RETRIEVAL_PORT}"
    export FAISS_GPU_ENABLED=false
    export FAISS_EMBEDDING_USE_CPU=true
    export FAISS_RETRIEVAL_USE_FP16=false
    export FAISS_NPROBE
    export FAISS_MAX_BATCH_SIZE
    export FAISS_OMP_THREADS_PER_SHARD
    export FAISS_LOG_DIR="${faiss_log_dir}"
    export FAISS_TRACE_OUTPUT_DIR="${faiss_trace_dir}"
    export FAISS_OBS_OUTPUT_DIR="${faiss_obs_dir}"
    export FAISS_PLACEMENT=none
    export FAISS_MISS_POLICY=""
    export FAISS_EVICTION_POLICY=none
    # Same paths as the CPU-Faiss ablation — worktree launch_faiss.sh
    # default points at /opt/mosaic-ae/data/Agent_index which doesn't exist.
    export FAISS_INDEX_PATH="${FAISS_INDEX_PATH:-/opt/mosaic-ae/Agent_index/wiki-25-corpus/e5_IVF4096,Flat.index}"
    export FAISS_CORPUS_PATH="${FAISS_CORPUS_PATH:-/opt/mosaic-ae/Agent_index/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
    export FAISS_MODEL_PATH="${FAISS_MODEL_PATH:-/opt/mosaic-ae/multilingual-e5-large-instruct}"
    exec setsid bash "${SCRIPT_DIR}/launch_faiss.sh" \
      --no-gpu \
      --strategy naive \
      --embedding-cpu \
      --no-fp16 \
      --port "${RETRIEVAL_PORT}" \
      --nprobe "${FAISS_NPROBE}" \
      --max-batch-size "${FAISS_MAX_BATCH_SIZE}"
  ) > "${SERVER_LOG_DIR}/faiss_server_${tag}.log" 2>&1 &
  FAISS_PID=$!
  FAISS_PGID="$(capture_pgid "${FAISS_PID}")"
  wait_url "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" "faiss" 1800 "${FAISS_PID}"
}

# Plain SGLang via `sglang.launch_server` — NO kvcached, NO autopatch, NO
# session schedule. Mirrors start_sglang_server_naive.sh but pinned to our
# model + port + tp + hicache settings.
start_sglang_naive() {
  local tag="${1:-global}"
  log "starting naive SGLang for ${tag} on port ${SGLANG_PORT} with ${SGLANG_PYTHON}"
  (
    export CUDA_VISIBLE_DEVICES
    export PYTHON="${SGLANG_PYTHON}"
    export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
    # Explicitly DO NOT enable kvcached.
    unset ENABLE_KVCACHED || true
    unset KVCACHED_AUTOPATCH || true
    unset KVCACHED_PATCH_FEATURES || true
    unset SGLANG_SESSION_ENABLE || true

    local hicache_args=()
    if [[ "${USE_HICACHE}" == "1" ]]; then
      hicache_args=(--enable-hierarchical-cache --hicache-size "${HICACHE_SIZE}")
    fi

    exec setsid "${SGLANG_PYTHON}" -m sglang.launch_server \
      --model "${MODEL}" \
      --trust-remote-code \
      --port "${SGLANG_PORT}" \
      --tp "${TP_SIZE}" \
      --enable-cache-report \
      --context-length "${CONTEXT_LENGTH}" \
      --mem-fraction-static "${SGL_MEM_FRACTION_STATIC}" \
      "${hicache_args[@]}"
  ) > "${SERVER_LOG_DIR}/sglang_server_${tag}.log" 2>&1 &
  SGLANG_PID=$!
  SGLANG_PGID="$(capture_pgid "${SGLANG_PID}")"
  wait_url "http://127.0.0.1:${SGLANG_PORT}/v1/models" "sglang" 900 "${SGLANG_PID}"
  prewarm_sglang
}

# Plain SGLang's /flush_cache returns 400 when the prefix-cache trie is in
# its initial state (it complains "Cache not flushed because there are
# pending requests" even with #queue-req=0). Sending one tiny chat request
# seeds the trie so the subsequent flush succeeds. This is needed because
# run_test.sh always passes --flush-cache-url for sglang-engine replays.
prewarm_sglang() {
  log "prewarming SGLang prefix cache (one tiny chat request)"
  "${VENV_PY}" - "http://127.0.0.1:${SGLANG_PORT}/v1/chat/completions" "${MODEL}" 30 \
    > "${SERVER_LOG_DIR}/prewarm_${1:-global}.log" 2>&1 <<'PY_PREWARM' || true
import json, sys, urllib.request
url, model, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "ping"}],
    "max_tokens": 1,
    "temperature": 0.0,
}).encode()
req = urllib.request.Request(url, data=body, method="POST",
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=timeout) as resp:
    print("prewarm status:", resp.status, resp.read(200).decode("utf-8", errors="replace"))
PY_PREWARM
}

start_point_services() {
  local tag="$1"
  if [[ "${START_SERVICES}" != "1" ]]; then
    return 0
  fi
  require_port_closed "${SGLANG_PORT}"
  require_port_closed "${RETRIEVAL_PORT}"
  FAISS_PID=""; SGLANG_PID=""; FAISS_PGID=""; SGLANG_PGID=""
  start_faiss_cpu "${tag}"
  start_sglang_naive "${tag}"
}

run_replay_point() {
  local rps="$1"
  local tag="$2"
  local dir_tag
  dir_tag="$(rps_dir_tag "${rps}")"
  local output_dir="${RESULT_GROUP_DIR}/results_sglang_${MODEL_BASENAME}_${dir_tag}_${tag}"

  log "running Search-R1 replay for ${tag} (rps=${rps}); output=${output_dir}_no_thinking"
  (
    cd "${SHARED_INFERENCE_ROOT}"
    export PATH="${VENV_BIN}:${PATH}"
    export LLM_ENGINE=sglang
    export REPLAY_LLM_ENGINE=sglang
    export LLM_PORT="${SGLANG_PORT}"
    export REPLAY_LLM_PORT="${SGLANG_PORT}"
    export SGL_BASE_URL="http://127.0.0.1:${SGLANG_PORT}"
    export MODEL="${MODEL}"
    export REPLAY_MODEL="${MODEL}"
    export RETRIEVAL_PORT="${RETRIEVAL_PORT}"
    export RETRIEVAL_SERVER_URL="http://127.0.0.1:${RETRIEVAL_PORT}"
    export RPS="${rps}"
    export CONCURRENCY="${CONCURRENCY}"
    export NUM_REQUESTS="${NUM_REQUESTS}"
    export REPLAY_RECORDS="${REPLAY_RECORDS}"
    export REPLAY_NO_THINKING="${REPLAY_NO_THINKING}"
    export REPLAY_CONSTRAINT="${REPLAY_CONSTRAINT}"
    export OUTPUT_DIR="${output_dir}"
    # Explicitly disable kvcached session pre-amble (run_test.sh forces it on
    # for sglang engines by default).
    export SGLANG_SESSION_ENABLE=0
    exec bash ./run_test.sh
  ) > "${RUN_ROOT}/server_logs/replay_${tag}.log" 2>&1
}

summary_path_for_point() {
  local rps="$1" tag="$2"
  local dir_tag
  dir_tag="$(rps_dir_tag "${rps}")"
  printf '%s/results_sglang_%s_%s_%s_no_thinking/summary.json' \
    "${RESULT_GROUP_DIR}" "${MODEL_BASENAME}" "${dir_tag}" "${tag}"
}

append_point_result() {
  local rps="$1" tag="$2"
  local summary_path
  summary_path="$(summary_path_for_point "${rps}" "${tag}")"
  "${VENV_PY}" - "${RUN_ROOT}" "${rps}" "${tag}" "${summary_path}" <<'PY_RESULT'
import json, sys
from pathlib import Path
run_root = Path(sys.argv[1])
rps = sys.argv[2]; tag = sys.argv[3]; summary = Path(sys.argv[4])
row = {"target_rps": rps, "tag": tag, "summary_json": str(summary)}
if summary.exists():
    data = json.loads(summary.read_text())
    row.update({
        "success": data.get("success"),
        "count": data.get("count"),
        "throughput_rps": data.get("throughput_rps"),
        "avg_latency_ms": (data.get("latency_ms") or {}).get("avg"),
        "p90_latency_ms": (data.get("latency_ms") or {}).get("p90"),
        "p99_latency_ms": (data.get("latency_ms") or {}).get("p99"),
        "cache_hit_rate": (data.get("llm_usage") or {}).get("global_prefix_cache_hit_rate"),
    })
out = run_root / "sweep_results.jsonl"
with out.open("a") as f:
    f.write(json.dumps(row, ensure_ascii=True) + "\n")
print(json.dumps(row, ensure_ascii=True))
PY_RESULT
}

aggregate_results() {
  "${VENV_PY}" - "${RUN_ROOT}" <<'PY_AGG'
import csv, json, sys
from pathlib import Path
run_root = Path(sys.argv[1])
rows = []
path = run_root / "sweep_results.jsonl"
if path.exists():
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
def sort_key(row):
    r = row.get("target_rps"); t = row.get("tag") or ""
    if r in ("-1", "inf"): rk = (1, 999.0)
    else:
        try: rk = (0, float(r))
        except Exception: rk = (0, 0.0)
    return (*rk, t)
rows.sort(key=sort_key)
fields = ["target_rps", "tag", "count", "success", "throughput_rps",
          "avg_latency_ms", "p90_latency_ms", "p99_latency_ms", "cache_hit_rate",
          "summary_json"]
with (run_root / "sweep_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for row in rows: w.writerow({k: row.get(k) for k in fields})
md = ["# Baseline (plain SGLang, CPU Faiss)", "",
      "SGL launched via plain `sglang.launch_server` (no kvcached, no autopatch, no session schedule).",
      "Faiss: --no-gpu --strategy naive --embedding-cpu --no-fp16 (FP32 encoder + CPU IVF).",
      "", "| RPS | tag | count | succ | thr | avg ms | p90 ms | p99 ms | hit |",
      "|---:|:---|---:|---:|---:|---:|---:|---:|---:|"]
for row in rows:
    def fmt(v, nd=3):
        if v is None: return ""
        try: return f"{float(v):.{nd}f}"
        except Exception: return str(v)
    md.append(f"| {row.get('target_rps')} | {row.get('tag','')} | {row.get('count','')} | {row.get('success','')} | {fmt(row.get('throughput_rps'), 4)} | {fmt(row.get('avg_latency_ms'))} | {fmt(row.get('p90_latency_ms'))} | {fmt(row.get('p99_latency_ms'))} | {fmt(row.get('cache_hit_rate'), 4)} |")
(run_root / "sweep_summary.md").write_text("\n".join(md) + "\n")
print(f"wrote {run_root / 'sweep_summary.csv'}")
print(f"wrote {run_root / 'sweep_summary.md'}")
PY_AGG
}

main() {
  write_experiment_config
  log "run root: ${RUN_ROOT}"
  log "result group: ${RESULT_GROUP_DIR}"
  log "rps list: ${RPS_LIST}"
  log "Faiss device=cpu, embedder=cpu/FP32; SGL=naive (no kvcached)"

  if [[ ! -x "${VENV_PY}" ]]; then fail "missing .venv python: ${VENV_PY}"; fi
  if [[ ! -f "${REPLAY_RECORDS}" ]]; then fail "missing replay records: ${REPLAY_RECORDS}"; fi
  if [[ "${START_SERVICES}" != "1" ]]; then fail "START_SERVICES=0 is incompatible with PER_POINT_ISOLATION=1"; fi
  if [[ "${PER_POINT_ISOLATION}" != "1" ]]; then fail "PER_POINT_ISOLATION must stay enabled"; fi

  : > "${RUN_ROOT}/sweep_results.jsonl"
  if [[ -n "${REP_COUNT_INIT:-}" ]]; then
    local pair k v
    IFS=',' read -ra _rci <<< "${REP_COUNT_INIT}"
    for pair in "${_rci[@]}"; do
      k="${pair%%=*}"; v="${pair##*=}"; REP_COUNT[$k]=$v
    done
  fi
  local rps tag point_status rep_key rep_n
  for rps in ${RPS_LIST}; do
    if [[ "${rps}" == "inf" ]]; then rps="-1"; fi
    rep_key="$(rep_key_for_rps "${rps}")"
    rep_n=${REP_COUNT[$rep_key]:-0}
    rep_n=$((rep_n + 1))
    REP_COUNT[$rep_key]=$rep_n
    tag="$(point_tag_format "${rep_key}" "${rep_n}")"
    point_status=0
    log "=== point ${tag}: fresh CPU Faiss + fresh naive SGLang ==="
    if ! start_point_services "${tag}"; then
      point_status=1
    elif run_replay_point "${rps}" "${tag}"; then
      append_point_result "${rps}" "${tag}" | tee "${RUN_ROOT}/result_${tag}.json"
    else
      point_status=1
    fi
    stop_point_services "${tag}"
    aggregate_results
    if [[ "${point_status}" != "0" ]]; then
      log "point ${tag} failed"
      if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then exit 1; fi
    fi
  done
  log "sweep complete: ${RUN_ROOT}"
}

main "$@"
