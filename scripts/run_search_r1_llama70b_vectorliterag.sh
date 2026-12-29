#!/usr/bin/env bash
# Matched VectorLiteRAG Search-R1 run: canonical constrained replay + Llama-70B
# TP4, with only the retrieval implementation changed to VectorLiteRAG-AE.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

VECTORLITERAG_REPO="${VECTORLITERAG_REPO:-${REPO_DIR}/../VectorLiteRAG-AE}"
VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON:-${VECTORLITERAG_REPO}/.venv/bin/python}"
VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY:-${REPO_DIR}/faiss/build/faiss/python}"
VECTORLITERAG_PART_DIR="${VECTORLITERAG_PART_DIR:?set VECTORLITERAG_PART_DIR to a completed partition directory}"

MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Llama-3.3-70B-Instruct}"
EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
INDEX_PATH="${INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
LLM_PORT="${LLM_PORT:-18000}"
RETRIEVAL_PORT="${RETRIEVAL_PORT:-18033}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
VLLM_PYTHON="${VLLM_PYTHON:-/usr/bin/python3}"
FAISS_PYTHON="${FAISS_PYTHON:-/usr/bin/python3}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.66}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"

NUM_REQUESTS="${NUM_REQUESTS:-500}"
CONCURRENCY="${CONCURRENCY:-500}"
RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY:-16}"
RPS="${RPS:-0.5}"
REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN:-poisson}"
NPROBE="${NPROBE:-512}"
TOPK="${TOPK:-3}"
SEARCH_SLO_MS="${SEARCH_SLO_MS:-400}"
DISPATCHER_MAX_BATCH="${DISPATCHER_MAX_BATCH:-16}"
DISPATCHER_WINDOW_MS="${DISPATCHER_WINDOW_MS:-5}"
VECTORLITERAG_ENABLE_SWAP="${VECTORLITERAG_ENABLE_SWAP:-0}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-1800}"
TELEMETRY_INTERVAL_SECONDS="${TELEMETRY_INTERVAL_SECONDS:-2}"

RUN_ID="${RUN_ID:-search-r1-llama70b-vectorliterag-rps${RPS//./p}-$(date -u +%Y%m%d-%H%M%S)}"
RUN_DIR="${RUN_DIR:-${REPO_DIR}/results/retrieval_baselines/${RUN_ID}}"
mkdir -p "${RUN_DIR}"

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
  for _ in $(seq 1 200); do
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
  "${FAISS_PYTHON}" - "${port}" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket(); s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    raise SystemExit(0)
raise SystemExit(1)
PY
}

start_retrieval() {
  local swap_args=()
  [[ "${VECTORLITERAG_ENABLE_SWAP}" == "1" ]] && swap_args=(--enable-swap)
  env \
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}${PYTHONPATH:+:${PYTHONPATH}}" \
    setsid "${VECTORLITERAG_PYTHON}" "${SCRIPT_DIR}/vectorliterag_search_server.py" \
      --vectorliterag-repo "${VECTORLITERAG_REPO}" \
      --index "${INDEX_PATH}" --part-dir "${VECTORLITERAG_PART_DIR}" \
      --e5 "${EMBEDDER_MODEL_PATH}" --host 127.0.0.1 --port "${RETRIEVAL_PORT}" \
      --ngpu "${TP_SIZE}" --nprobe "${NPROBE}" --topk "${TOPK}" \
      --search-slo-ms "${SEARCH_SLO_MS}" \
      --dispatcher-max-batch "${DISPATCHER_MAX_BATCH}" \
      --dispatcher-window-ms "${DISPATCHER_WINDOW_MS}" \
      "${swap_args[@]}" \
      >"${RUN_DIR}/retrieval.server.log" 2>&1 &
  RETRIEVAL_PID=$!
  record_process "${RETRIEVAL_PID}"
  wait_http "${RETRIEVAL_PID}" \
    "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/ready" vectorliterag-retrieval
}

start_vllm() {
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
      --attention-backend FLASHINFER --disable-hybrid-kv-cache-manager \
      "${eager_args[@]}" \
      >"${RUN_DIR}/vllm.server.log" 2>&1 &
  VLLM_PID=$!
  record_process "${VLLM_PID}"
  wait_http "${VLLM_PID}" "http://127.0.0.1:${LLM_PORT}/v1/models" vllm
}

start_telemetry() {
  ((TELEMETRY_INTERVAL_SECONDS > 0)) || return 0
  setsid nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits --loop="${TELEMETRY_INTERVAL_SECONDS}" \
    >"${RUN_DIR}/gpu-telemetry.csv" 2>"${RUN_DIR}/gpu-telemetry.log" &
  TELEMETRY_PID=$!
  record_process "${TELEMETRY_PID}"
}

run_replay() {
  (
    cd "${REPO_DIR}/agent_playground/Search-R1/scripts/inference_test"
    env \
      PYTHON="${FAISS_PYTHON}" \
      MODEL="${MODEL_PATH}" REPLAY_MODEL="${MODEL_PATH}" \
      REPLAY_RECORDS="${SEARCH_R1_RECORDS}" \
      REPLAY_NO_THINKING=0 REPLAY_STOP_ON_MISMATCH=0 \
      REPLAY_CONSTRAINT=ebnf REPLAY_ARRIVAL_PATTERN="${REPLAY_ARRIVAL_PATTERN}" \
      REPLAY_PROGRAM_SIGNAL_ENABLE=1 \
      LLM_ENGINE=vllm REPLAY_LLM_ENGINE=vllm LLM_PROXY=none \
      LLM_PORT="${LLM_PORT}" REPLAY_LLM_PORT="${LLM_PORT}" \
      RETRIEVAL_PORT="${RETRIEVAL_PORT}" \
      RETRIEVAL_SERVER_URL="http://127.0.0.1:${RETRIEVAL_PORT}" \
      SGLANG_SESSION_ENABLE=0 RPS="${RPS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY}" \
      NUM_REQUESTS="${NUM_REQUESTS}" OUTPUT_DIR="${RUN_DIR}/workload" \
      FLUSH_CACHE_BEFORE_RUN=0 \
      bash ./run_test.sh
  ) >"${RUN_DIR}/workload.log" 2>&1
}

validate() {
  curl --noproxy '*' --fail --silent --max-time 30 \
    "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/stats" \
    >"${RUN_DIR}/retrieval-stats-after.json"
  "${FAISS_PYTHON}" - "${RUN_DIR}" "${NUM_REQUESTS}" "${RPS}" \
    "${RETRIEVAL_CONCURRENCY}" "${REPLAY_ARRIVAL_PATTERN}" \
    "${VECTORLITERAG_PART_DIR}" <<'PY'
import json, math, sys
from pathlib import Path

run = Path(sys.argv[1])
expected = int(sys.argv[2])
rps = float(sys.argv[3])
retrieval_concurrency = int(sys.argv[4])
arrival_pattern = sys.argv[5]
part_dir = Path(sys.argv[6])
summary = json.loads((run / "workload" / "summary.json").read_text())
assert int(summary.get("count", -1)) == expected, summary.get("count")
assert int(summary.get("success", -1)) == expected, summary.get("success")
cfg = summary.get("config") or {}
assert math.isclose(float(cfg.get("rps")), rps)
assert cfg.get("arrival_pattern") == ("burst" if rps < 0 else arrival_pattern)
assert cfg.get("llm_engine") == "vllm"
assert int(cfg.get("retrieval_concurrency", -1)) == retrieval_concurrency
assert cfg.get("no_thinking") is False
stats = json.loads((run / "retrieval-stats-after.json").read_text())
assert stats.get("ready") is True
assert int(stats.get("errors", -1)) == 0, stats
assert int(stats.get("queries", 0)) > 0, stats
part = json.loads((part_dir / "partition_meta.json").read_text())
assert part.get("task") == "sr1"
assert int(stats.get("gpu_hot_clusters")) == int(part.get("n_hot"))
result = {
    "method": "VectorLiteRAG",
    "summary": summary,
    "retrieval_stats": stats,
    "partition_meta": part,
}
(run / "validated.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({
    "count": summary["count"], "success": summary["success"],
    "accuracy": summary.get("accuracy"),
    "throughput_rps": summary.get("throughput_rps"),
    "latency_ms": summary.get("latency_ms"),
    "retrieval_stats": stats,
}, indent=2))
PY
  if grep -n -i -E 'out of memory|OutOfMemory|EngineDeadError|CUDA error|Traceback' \
      "${RUN_DIR}/retrieval.server.log" "${RUN_DIR}/vllm.server.log" \
      "${RUN_DIR}/workload.log" >"${RUN_DIR}/error-scan.txt"; then
    echo "fatal-pattern scan found matches; inspect ${RUN_DIR}/error-scan.txt" >&2
    return 1
  fi
}

for required in "${VECTORLITERAG_REPO}/vliterag/vlite_engine.py" \
  "${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_FAISS_PY}" \
  "${VECTORLITERAG_PART_DIR}/partition_meta.json" \
  "${MODEL_PATH}" "${EMBEDDER_MODEL_PATH}" "${INDEX_PATH}" "${SEARCH_R1_RECORDS}" \
  "${VLLM_PYTHON}" "${FAISS_PYTHON}"; do
  [[ -e "${required}" ]] || { echo "required path not found: ${required}" >&2; exit 2; }
done
"${VLLM_PYTHON}" -c 'import vllm, vllm_grammar_stop_patch' >/dev/null
env PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}" \
  "${VECTORLITERAG_PYTHON}" -c 'import faiss; from vliterag.vlite_engine import VLiteEngine; assert faiss.get_num_gpus() >= 4' >/dev/null

require_free_port "${LLM_PORT}"
require_free_port "${RETRIEVAL_PORT}"

"${FAISS_PYTHON}" - "${RUN_DIR}" "${VECTORLITERAG_REPO}" \
  "${VECTORLITERAG_PART_DIR}" "${MODEL_PATH}" "${EMBEDDER_MODEL_PATH}" \
  "${INDEX_PATH}" "${SEARCH_R1_RECORDS}" "${GPU_IDS}" "${TP_SIZE}" \
  "${RPS}" "${NUM_REQUESTS}" "${CONCURRENCY}" "${RETRIEVAL_CONCURRENCY}" \
  "${NPROBE}" "${TOPK}" "${SEARCH_SLO_MS}" "${DISPATCHER_MAX_BATCH}" \
  "${DISPATCHER_WINDOW_MS}" "${VLLM_GPU_MEMORY_UTILIZATION}" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
run = Path(sys.argv[1]); vector_repo = Path(sys.argv[2]); part = Path(sys.argv[3])
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()
manifest = {
    "method": "VectorLiteRAG",
    "workload": "search-r1",
    "comparison_contract": "matched canonical constrained replay",
    "vectorliterag_repo": str(vector_repo),
    "vectorliterag_commit": subprocess.check_output(["git", "-C", str(vector_repo), "rev-parse", "HEAD"], text=True).strip(),
    "vectorliterag_worktree_dirty": bool(subprocess.check_output(["git", "-C", str(vector_repo), "status", "--porcelain"], text=True).strip()),
    "partition_dir": str(part), "partition_meta": json.loads((part / "partition_meta.json").read_text()),
    "model": sys.argv[4], "embedder": sys.argv[5], "index": sys.argv[6],
    "trace": sys.argv[7], "trace_sha256": sha(sys.argv[7]),
    "gpu_ids": sys.argv[8], "tp_size": int(sys.argv[9]), "rps": float(sys.argv[10]),
    "arrival_pattern": "poisson", "num_requests": int(sys.argv[11]),
    "concurrency": int(sys.argv[12]), "retrieval_concurrency": int(sys.argv[13]),
    "nprobe": int(sys.argv[14]), "topk": int(sys.argv[15]),
    "search_slo_ms": float(sys.argv[16]), "dispatcher_max_batch": int(sys.argv[17]),
    "dispatcher_window_ms": float(sys.argv[18]),
    "vllm_gpu_memory_utilization": float(sys.argv[19]),
    "recorded_thinking": True, "recorded_information": True,
    "online_swap": False,
}
(run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY

start_retrieval
curl --noproxy '*' --fail --silent --max-time 30 \
  "http://127.0.0.1:${RETRIEVAL_PORT}/api/v1/stats" \
  >"${RUN_DIR}/retrieval-stats-before.json"
start_vllm
nvidia-smi --query-gpu=index,memory.used,memory.total \
  --format=csv,noheader,nounits >"${RUN_DIR}/gpu-memory-before.csv"
start_telemetry
run_replay
validate | tee "${RUN_DIR}/validation.stdout.json"

stop_services
echo "VectorLiteRAG Search-R1 completed: ${RUN_DIR}"
