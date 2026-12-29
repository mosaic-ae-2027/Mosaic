#!/usr/bin/env bash
set -euo pipefail

# Multi-LLM replay runner for the current Ours path.
#
# The two servers are expected to be pre-started on one GPU with the local
# admission-safe launcher (scripts/start_multi_sglang_server_ours.sh).
# Set TASK_RPS_LIST to run a sequential finite-RPS sweep after the optional
# unlimited-RPS case.  Each case gets an independent output directory and
# container-run id.  The online GMM wrapper sets TASK_RPS_LIST="" explicitly:
# one controller/runtime must own exactly one workload case.

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${OPENCODE_PROJECT_DIR_OVERRIDE:-}" ]]; then
  project_dir="$(cd "${OPENCODE_PROJECT_DIR_OVERRIDE}" && pwd)"
else
  project_dir="$(cd "${script_dir}/.." && pwd)"
fi
SWE_BENCH_LAUNCHER="${OPENCODE_SWEBENCH_LAUNCHER:-${script_dir}/run_swebench_lite.sh}"
cd "${project_dir}"

MODE="${MODE:-replay}"
PARENT_MODEL="${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
CHILD_MODEL="${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
if [[ -z "${ENGINE_CONFIG:-}" ]]; then
  echo "ENGINE_CONFIG is required; the outer deployment launcher resolves it." >&2
  exit 2
fi
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER:-${project_dir}/../../orchestration/initialize_pool.py}"
REPLAY_TRACE="${REPLAY_TRACE:-${project_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727}"
WORKERS="${WORKERS:-100}"
WORKLOAD_LIMIT="${WORKLOAD_LIMIT:-}"
RUN_UNLIMITED="${RUN_UNLIMITED:-1}"
# Space-separated values, e.g. "0.006 0.01 0.016".  Keep empty by default so
# the historical single unlimited-RPS invocation remains unchanged.
TASK_RPS_LIST="${TASK_RPS_LIST-}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-ours-${MODE}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${project_dir}/runs}"
# Online launchers set this to their per-case runtime directory.  Persisting
# the association alongside summary.json lets plotting tools resolve telemetry
# from the workload directory alone after runs are collected under runs/.
OPENCODE_RUNTIME_DIR="${OPENCODE_RUNTIME_DIR:-}"
AME_ADMISSION_REPORT="${AME_ADMISSION_REPORT:-}"

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

if [[ -z "${AME_ADMISSION_REPORT}" ]]; then
  echo "AME_ADMISSION_REPORT is required; use the path printed by start_multi_sglang_server_ours.sh" >&2
  exit 2
fi

# Root admission is fail-closed.  The receipt proves that both component
# budgets reached strong terminals and that the active global journal
# conserves the shared byte pool before any workload process is created.
PYTHONPATH="${project_dir}/../../gmm:${project_dir}/../../kvcached:${project_dir}/../..${PYTHONPATH:+:${PYTHONPATH}}" \
/usr/bin/python3.12 "${AME_POOL_INITIALIZER}" \
  --verify-report "${AME_ADMISSION_REPORT}"

run_case() {
  local task_rps="$1"
  shift
  local rps_label="${task_rps:-inf}"
  local stamp
  stamp="$(date -u +%Y%m%d-%H%M%S)"
  mkdir -p "${OUTPUT_ROOT}"
  local output_dir="${OUTPUT_ROOT}/${OUTPUT_PREFIX}-rps-${rps_label}-${stamp}"
  local runtime_dir=""
  mkdir -p "${output_dir}"
  if [[ -n "${OPENCODE_RUNTIME_DIR}" ]]; then
    if ! runtime_dir="$(realpath "${OPENCODE_RUNTIME_DIR}")"; then
      echo "OPENCODE_RUNTIME_DIR does not exist: ${OPENCODE_RUNTIME_DIR}" >&2
      return 2
    fi
    printf '%s\n' "${runtime_dir}" >"${output_dir}/runtime-dir.txt"
  fi
  # Always suffix the logical case.  This prevents Docker labels from being
  # reused when a caller supplies a common OPENCODE_CONTAINER_RUN_ID for a
  # whole sweep, while preserving that value as the sweep's readable prefix.
  local container_run_id="${OPENCODE_CONTAINER_RUN_ID:-${OUTPUT_PREFIX}}-rps-${rps_label}-${stamp}"

  echo "[run] MODE=${MODE} WORKERS=${WORKERS} TASK_RPS=${rps_label} OUTPUT_DIR=${output_dir}"
  echo "[run] ENGINE_CONFIG=${ENGINE_CONFIG}"
  echo "[run] REPLAY_TRACE=${REPLAY_TRACE}"
  [[ -z "${runtime_dir}" ]] || echo "[run] RUNTIME_DIR=${runtime_dir}"
  echo "[run] OPENCODE_DOCKER_CPUSET=${OPENCODE_DOCKER_CPUSET:-all}"
  echo "[run] OPENCODE_INNER_CPUSET=${OPENCODE_INNER_CPUSET:-all}"

  local -a workload_args=("$@")
  if [[ -n "${WORKLOAD_LIMIT}" ]]; then
    if ! [[ "${WORKLOAD_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
      echo "WORKLOAD_LIMIT must be a positive integer when set" >&2
      return 2
    fi
  fi

  if ! MODE="${MODE}" \
    ENGINE_CONFIG="${ENGINE_CONFIG}" \
    REPLAY_TRACE="${REPLAY_TRACE}" \
    WORKERS="${WORKERS}" \
    TASK_RPS="${task_rps}" \
    OUTPUT_DIR="${output_dir}" \
    OPENCODE_CONTAINER_RUN_ID="${container_run_id}" \
    ENABLE_THUNDERAGENT=0 \
    bash "${SWE_BENCH_LAUNCHER}" "${workload_args[@]}"; then
    echo "[error] TASK_RPS=${rps_label} failed, continuing to next case" >&2
    return 1
  fi
}

overall_status=0
if is_enabled "${RUN_UNLIMITED}"; then
  if ! run_case "" "$@"; then
    overall_status=1
  fi
fi

if [[ -n "${TASK_RPS_LIST//[[:space:]]/}" ]]; then
  read -r -a task_rps_values <<< "${TASK_RPS_LIST}"
  for task_rps in "${task_rps_values[@]}"; do
    if [[ -z "${task_rps}" ]]; then
      continue
    fi
    if ! run_case "${task_rps}" "$@"; then
      overall_status=1
    fi
  done
fi

if ! is_enabled "${RUN_UNLIMITED}" && [[ -z "${TASK_RPS_LIST//[[:space:]]/}" ]]; then
  echo "Set RUN_UNLIMITED=1 and/or TASK_RPS_LIST='rps ...'" >&2
  exit 2
fi

exit "${overall_status}"
