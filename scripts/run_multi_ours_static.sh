#!/usr/bin/env bash
# Matched static-partition arm for the multi-LLM replay.
#
# The two KVCached/SGLang engines must already be running from
# start_multi_sglang_server_ours.sh.  This script verifies the same admission
# receipt, starts telemetry, and runs the 100-worker replay without a semantic
# sidecar or GMM controller. It intentionally keeps the admission vector
# unchanged for the entire workload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The independent sweep freezes this script inside each case directory.
# Preserve the source repository root explicitly for that immutable copy.
REPO_DIR="${OURS_REPO_DIR_OVERRIDE:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${PYTHON:-/usr/bin/python3.12}"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}/kvcached:${REPO_DIR}:${REPO_DIR}/agent_playground/opencode-agent-team/src${PYTHONPATH:+:${PYTHONPATH}}"

RUN_ID="${RUN_ID:-static-multi-$(date -u +%Y%m%d-%H%M%S)-$$}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${REPO_DIR}/results/ours_runtime/${RUN_ID}}"
# Keep workload summaries with the other OpenCode runs; runtime telemetry and
# admission evidence stay under RUNTIME_ROOT.  An explicit override remains
# available for archival workflows.
WORKLOAD_OUTPUT_ROOT="${WORKLOAD_OUTPUT_ROOT:-${REPO_DIR}/agent_playground/opencode-agent-team/runs}"
WORKLOAD_NAME_PREFIX="${WORKLOAD_NAME_PREFIX:-static-full}"
WORKLOAD_TASK_RPS="${WORKLOAD_TASK_RPS-}"
if [[ "${WORKLOAD_TASK_RPS}" =~ [[:space:]] ]]; then
  echo "[static] accepts one RPS value only; use the independent sweep wrapper for multiple values" >&2
  exit 2
fi
METRICS_INTERVAL_S="${METRICS_INTERVAL_S:-0}"
METRICS_TIMEOUT_S="${METRICS_TIMEOUT_S:-0.5}"
PARENT_MODEL="${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
CHILD_MODEL="${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
if [[ -z "${ENGINE_CONFIG:-}" ]]; then
  _parent_model_tag="$(basename "${PARENT_MODEL}" | tr '[:upper:]' '[:lower:]')"
  _child_model_tag="$(basename "${CHILD_MODEL}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${_parent_model_tag}" == "qwen3-14b" && "${_child_model_tag}" == "qwen3-4b" ]]; then
    ENGINE_CONFIG="${REPO_DIR}/agent_playground/opencode-agent-team/configs/prestarted-qwen-14b-4b.json"
  elif [[ "${_parent_model_tag}" == "qwen3-8b" && "${_child_model_tag}" == "qwen3-4b" ]]; then
    ENGINE_CONFIG="${REPO_DIR}/agent_playground/opencode-agent-team/configs/prestarted-qwen-8b-4b-ame.json"
  elif [[ "${_parent_model_tag}" == "qwen3-4b" && "${_child_model_tag}" == "qwen3-1.7b" ]]; then
    ENGINE_CONFIG="${REPO_DIR}/agent_playground/opencode-agent-team/configs/prestarted-qwen-4b-1.7b.json"
  else
    echo "Set ENGINE_CONFIG for this model pair: ${PARENT_MODEL} + ${CHILD_MODEL}" >&2
    exit 2
  fi
fi
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER:-${REPO_DIR}/orchestration/initialize_pool.py}"
model_tag() {
  basename "$1" | tr '[:upper:]' '[:lower:]' | sed 's/\./p/g; s/[^a-z0-9-]/-/g; s/--*/-/g'
}
PARENT_MODEL_TAG="$(model_tag "${PARENT_MODEL}")"
CHILD_MODEL_TAG="$(model_tag "${CHILD_MODEL}")"
PARENT_PORT="${PARENT_PORT:-8000}"
CHILD_PORT="${CHILD_PORT:-8001}"
PARENT_IPC="${AME_PARENT_IPC:-${PARENT_IPC:-ours_opencode_parent_${PARENT_MODEL_TAG//-/_}_${PARENT_PORT}}}"
CHILD_IPC="${AME_CHILD_IPC:-${CHILD_IPC:-ours_opencode_child_${CHILD_MODEL_TAG//-/_}_${CHILD_PORT}}}"
PARENT_ID="${AME_PARENT_COMPONENT_ID:-${PARENT_COMPONENT_ID:-opencode-parent-${PARENT_MODEL_TAG}}}"
CHILD_ID="${AME_CHILD_COMPONENT_ID:-${CHILD_COMPONENT_ID:-opencode-child-${CHILD_MODEL_TAG}}}"
ADMISSION_REPORT="${AME_ADMISSION_REPORT:-}"
POOL_JOURNAL="${POOL_JOURNAL:-}"

CPU_AFFINITY="${CPU_AFFINITY:-auto}"
CPU_COUNT="$(${PYTHON} -c 'import os; print(len(os.sched_getaffinity(0)))' 2>/dev/null || echo 0)"
if [[ "${CPU_AFFINITY}" == "auto" ]]; then
  if command -v taskset >/dev/null 2>&1 && ((CPU_COUNT >= 24)); then
    CPU_AFFINITY=1
  else
    CPU_AFFINITY=0
  fi
fi

cpu_slice() {
  "${PYTHON}" - "$1" "$2" <<'PY'
import os, sys
cpus = sorted(os.sched_getaffinity(0))[int(sys.argv[1]):int(sys.argv[2])]
if not cpus:
    raise SystemExit("empty CPU-affinity slice")
ranges = []
start = previous = cpus[0]
for cpu in cpus[1:]:
    if cpu == previous + 1:
        previous = cpu
        continue
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    start = previous = cpu
ranges.append(str(start) if start == previous else f"{start}-{previous}")
print(",".join(ranges))
PY
}

CONTROL_CPUSET="${CONTROL_CPUSET:-}"
WORKLOAD_CPUSET="${WORKLOAD_CPUSET:-}"
if [[ "${CPU_AFFINITY}" == "1" ]]; then
  CONTROL_CPUSET="${CONTROL_CPUSET:-$(cpu_slice 16 20)}"
  WORKLOAD_CPUSET="${WORKLOAD_CPUSET:-$(cpu_slice 20 "${CPU_COUNT}")}"
  taskset -c "${CONTROL_CPUSET}" true
  taskset -c "${WORKLOAD_CPUSET}" true
fi

if [[ -z "${ADMISSION_REPORT}" ]]; then
  echo "AME_ADMISSION_REPORT must point to the fresh static-arm admission receipt" >&2
  exit 2
fi
ADMISSION_REPORT="$(realpath "${ADMISSION_REPORT}")"
if [[ ! -f "${ADMISSION_REPORT}" ]]; then
  echo "Admission report does not exist: ${ADMISSION_REPORT}" >&2
  exit 2
fi
if [[ -z "${POOL_JOURNAL}" ]]; then
  POOL_JOURNAL="$(${PYTHON} - "${ADMISSION_REPORT}" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["pool_journal_path"])
PY
  )"
fi
POOL_JOURNAL="$(realpath "${POOL_JOURNAL}")"

mkdir -p "${RUNTIME_ROOT}"
TELEMETRY_OUTPUT="${RUNTIME_ROOT}/multi-engine-telemetry.jsonl"
SERVER_LOG_ROOT="$(dirname "${POOL_JOURNAL}")"
WORKLOAD_RESULT="${RUNTIME_ROOT}/workload-result.json"
WORKLOAD_PGID=""
TELEMETRY_PID=""
WORKLOAD_PID=""

cleanup() {
  if [[ -n "${WORKLOAD_PGID}" ]]; then
    kill -- "-${WORKLOAD_PGID}" 2>/dev/null || true
  fi
  if [[ -n "${TELEMETRY_PID}" ]]; then
    kill "${TELEMETRY_PID}" 2>/dev/null || true
    wait "${TELEMETRY_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Fail closed if the receipt no longer describes the live model-pair pool.
"${PYTHON}" "${AME_POOL_INITIALIZER}" \
  --verify-report "${ADMISSION_REPORT}"

TELEMETRY_PREFIX=()
WORKLOAD_PREFIX=()
if [[ "${CPU_AFFINITY}" == "1" ]]; then
  TELEMETRY_PREFIX=(taskset -c "${CONTROL_CPUSET}" nice -n 15)
  WORKLOAD_PREFIX=(taskset -c "${WORKLOAD_CPUSET}" nice -n 10)
fi

"${TELEMETRY_PREFIX[@]}" "${PYTHON}" \
  "${REPO_DIR}/orchestration/telemetry.py" \
  --output "${TELEMETRY_OUTPUT}" --pool-journal "${POOL_JOURNAL}" \
  --parent-ipc "${PARENT_IPC}" --child-ipc "${CHILD_IPC}" \
  --parent-port "${PARENT_PORT}" --child-port "${CHILD_PORT}" \
  --parent-log "${SERVER_LOG_ROOT}/${PARENT_ID}.server.log" \
  --child-log "${SERVER_LOG_ROOT}/${CHILD_ID}.server.log" \
  --interval-s 1 --metrics-interval-s "${METRICS_INTERVAL_S}" \
  --metrics-timeout-s "${METRICS_TIMEOUT_S}" \
  >"${RUNTIME_ROOT}/telemetry.log" 2>&1 &
TELEMETRY_PID="$!"

echo "[static] run=${RUN_ID} admission=${ADMISSION_REPORT}"
echo "[static] pool=${POOL_JOURNAL} metrics=${METRICS_INTERVAL_S}s CPU=${CPU_AFFINITY} control=${CONTROL_CPUSET:-all} workload=${WORKLOAD_CPUSET:-all}"

WORKLOAD_LAUNCHER_SNAPSHOT_ROOT="${RUNTIME_ROOT}/workload-launcher-snapshot"
WORKLOAD_MULTI_LAUNCHER_SOURCE="${WORKLOAD_MULTI_LAUNCHER_SOURCE:-${REPO_DIR}/agent_playground/opencode-agent-team/scripts/run_multiple_ours_test.sh}"
WORKLOAD_SWE_LAUNCHER_SOURCE="${WORKLOAD_SWE_LAUNCHER_SOURCE:-${REPO_DIR}/agent_playground/opencode-agent-team/scripts/run_swebench_lite.sh}"
mkdir -p "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
install -m 0444 \
  "${WORKLOAD_MULTI_LAUNCHER_SOURCE}" \
  "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh"
install -m 0444 \
  "${WORKLOAD_SWE_LAUNCHER_SOURCE}" \
  "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh"
bash -n "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh"
bash -n "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh"
(
  cd "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
  sha256sum run_multiple_ours_test.snapshot.sh run_swebench_lite.snapshot.sh >SHA256SUMS
)
echo "[static] frozen workload launchers=${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
cat "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/SHA256SUMS"

set +e
if [[ -n "${WORKLOAD_TASK_RPS}" ]]; then
  WORKLOAD_RUN_UNLIMITED=0
  WORKLOAD_TASK_RPS_LIST="${WORKLOAD_TASK_RPS}"
else
  WORKLOAD_RUN_UNLIMITED=1
  WORKLOAD_TASK_RPS_LIST=""
fi
AME_ADMISSION_REPORT="${ADMISSION_REPORT}" \
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER}" ENGINE_CONFIG="${ENGINE_CONFIG}" \
OPENCODE_RUNTIME_DIR="${RUNTIME_ROOT}" \
OPENCODE_PROJECT_DIR_OVERRIDE="${REPO_DIR}/agent_playground/opencode-agent-team" \
OPENCODE_SCENE_DIR_OVERRIDE="${REPO_DIR}/agent_playground/opencode-agent-team" \
OPENCODE_SWEBENCH_LAUNCHER="${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh" \
OPENCODE_INNER_CPUSET="${WORKLOAD_CPUSET}" \
MODE="${WORKLOAD_MODE:-replay}" RUN_UNLIMITED="${WORKLOAD_RUN_UNLIMITED}" TASK_RPS_LIST="${WORKLOAD_TASK_RPS_LIST}" \
WORKERS="${WORKERS:-100}" \
OUTPUT_ROOT="${WORKLOAD_OUTPUT_ROOT}" \
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${WORKLOAD_NAME_PREFIX}-${PARENT_MODEL_TAG}-${CHILD_MODEL_TAG}}" \
  "${WORKLOAD_PREFIX[@]}" setsid \
  bash "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh" &
WORKLOAD_PID="$!"
WORKLOAD_PGID="$(ps -o pgid= -p "${WORKLOAD_PID}" | tr -d ' ')"
WORKLOAD_STATUS=0
wait "${WORKLOAD_PID}" || WORKLOAD_STATUS=$?
set -e

"${PYTHON}" - "${WORKLOAD_RESULT}" "${WORKLOAD_STATUS}" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(
    json.dumps({"valid": int(sys.argv[2]) == 0, "workload_exit_code": int(sys.argv[2])}) + "\n",
    encoding="utf-8",
)
PY
echo "[static] telemetry=${TELEMETRY_OUTPUT} workload_result=${WORKLOAD_RESULT}"
exit "${WORKLOAD_STATUS}"
