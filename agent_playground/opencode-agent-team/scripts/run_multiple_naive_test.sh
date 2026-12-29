#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
cd "${project_dir}"

MODE="${MODE:-replay}"
ENGINE_CONFIG="${ENGINE_CONFIG:-${project_dir}/configs/prestarted-qwen-8b-4b.json}"
REPLAY_TRACE="${REPLAY_TRACE:-${project_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727}"
TASK_RPS_LIST="${TASK_RPS_LIST-0.012 0.016 0.02 0.008}"
RUN_UNLIMITED="${RUN_UNLIMITED:-0}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-naive-qwen-8b-4b-${MODE}}"

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

run_case() {
  local task_rps="$1"
  shift
  local rps_label="${task_rps:-inf}"
  local output_dir="${project_dir}/runs/${OUTPUT_PREFIX}-rps-${rps_label}-$(date -u +%Y%m%d-%H%M%S)"

  echo "[run] TASK_RPS=${rps_label} OUTPUT_DIR=${output_dir}"
  if ! MODE="${MODE}" \
    ENGINE_CONFIG="${ENGINE_CONFIG}" \
    REPLAY_TRACE="${REPLAY_TRACE}" \
    TASK_RPS="${task_rps}" \
    OUTPUT_DIR="${output_dir}" \
    bash "${script_dir}/run_swebench_lite.sh" "$@"; then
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

read -r -a task_rps_values <<< "${TASK_RPS_LIST}"
for task_rps in "${task_rps_values[@]}"; do
  if ! run_case "${task_rps}" "$@"; then
    overall_status=1
  fi
done

exit "${overall_status}"
