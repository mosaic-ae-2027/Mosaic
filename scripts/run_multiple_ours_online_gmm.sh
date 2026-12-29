#!/usr/bin/env bash
# Run an independent online-Ours experiment for every RPS point.
#
# This is the RECOMMENDED entry point for a paper sweep: for each RPS it
# starts a fresh pair of SGLang engines, initializes a fresh shared pool,
# starts a fresh online GMM/controller, runs the workload, and then tears the
# whole case down before moving to the next RPS.  It calls
# scripts/run_multi_ours_online_gmm.sh internally for each individual case.
# Do not use this script when engines are already running manually.
#
# Each case owns fresh SGLang processes, a fresh model-pair-derived pool and
# admission receipt, a fresh semantic journal, and a fresh online GMM
# controller. This is the strict sweep driver; it intentionally does not
# reuse engines between RPS points.
#
# EXPERIMENT_MODE selects any subset of NO_AMS, NO_GMM, and NO_CMM in that
# canonical order (for example NO_AMS_NO_GMM).  Existing single-ablation names
# remain unchanged. CUSTOM preserves the lower-level compatibility surface.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/usr/bin/python3.12}"

# Include the unlimited case by default, followed by a small representative
# finite-RPS set.  Override TASK_RPS_LIST for the desired sweep.
RUN_UNLIMITED="${RUN_UNLIMITED:-1}"
TIMEOUT_S="${TIMEOUT_S:-36000}"
TASK_RPS_LIST="${TASK_RPS_LIST-}"
WORKERS="${WORKERS:-100}"
WORKLOAD_LIMIT="${WORKLOAD_LIMIT:-}"
WORKLOAD_MODE="${WORKLOAD_MODE:-replay}"
GMM_ARM="${GMM_ARM:-OURS_FULL}"
CMM_POLICY="${CMM_POLICY:-FULL}"
AMS_ENABLE="${AMS_ENABLE:-1}"
GMM_ACTUATION="${GMM_ACTUATION:-1}"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-FULL}"
source "${SCRIPT_DIR}/ablation_mode.sh"
resolve_ablation_mode "${EXPERIMENT_MODE}"
if [[ "${EXPERIMENT_MODE}" != "CUSTOM" ]]; then
  AMS_ENABLE="${ABLATION_AMS_ENABLE}"
  GMM_ACTUATION="${ABLATION_GMM_ACTUATION}"
  [[ "${AMS_ENABLE}" == "1" ]] && GMM_ARM=OURS_FULL || GMM_ARM=OURS_OS
  if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
    CMM_POLICY=NATIVE
  elif [[ "${AMS_ENABLE}" == "1" ]]; then
    CMM_POLICY=FULL
  else
    CMM_POLICY=OS
  fi
fi
REPLAY_TRACE="${REPLAY_TRACE:-${REPO_DIR}/agent_playground/opencode-agent-team/runs/cloud-pro-flash-w8-instances100-v1162-20260727}"
PARENT_MODEL="${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
CHILD_MODEL="${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
PARENT_TP="${PARENT_TP:-1}"
CHILD_TP="${CHILD_TP:-1}"
source "${REPO_DIR}/scripts/ours_deployment.sh"
resolve_ours_deployment "${REPO_DIR}" "${PYTHON}" "${PARENT_MODEL}" "${CHILD_MODEL}"
PARENT_COMPONENT_ID="${PARENT_COMPONENT_ID:-${AME_PARENT_COMPONENT_ID:-}}"
CHILD_COMPONENT_ID="${CHILD_COMPONENT_ID:-${AME_CHILD_COMPONENT_ID:-}}"
PARENT_IPC="${PARENT_IPC:-${AME_PARENT_IPC:-}}"
CHILD_IPC="${CHILD_IPC:-${AME_CHILD_IPC:-}}"
if [[ -z "${ENGINE_CONFIG:-}" ]]; then
  ENGINE_CONFIG="${OURS_DEPLOYMENT_ENGINE_CONFIG}"
fi
if [[ -z "${ENGINE_CONFIG}" ]]; then
  echo "Set ENGINE_CONFIG for an unregistered model pair." >&2
  exit 2
fi
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER:-${REPO_DIR}/orchestration/initialize_pool.py}"
AME_CONTRACT_PATH="${AME_CONTRACT_PATH:-}"
MODEL_PAIR_CONTRACT_AUTO="${MODEL_PAIR_CONTRACT_AUTO:-0}"
GPU_ID="${GPU_ID:-0}"
PARENT_PORT="${PARENT_PORT:-8000}"
CHILD_PORT="${CHILD_PORT:-8001}"
OURS_PARENT_INITIAL_GIB="${OURS_PARENT_INITIAL_GIB-22.5}"
OURS_CHILD_INITIAL_GIB="${OURS_CHILD_INITIAL_GIB-22.5}"
if { [[ -n "${OURS_PARENT_INITIAL_GIB}" ]] && [[ -z "${OURS_CHILD_INITIAL_GIB}" ]]; } \
  || { [[ -z "${OURS_PARENT_INITIAL_GIB}" ]] && [[ -n "${OURS_CHILD_INITIAL_GIB}" ]]; }; then
  echo "Set OURS_PARENT_INITIAL_GIB and OURS_CHILD_INITIAL_GIB together." >&2
  exit 2
fi
if [[ -z "${OURS_POOL_GIB+x}" ]]; then
  if [[ -n "${OURS_PARENT_INITIAL_GIB}" ]]; then
    OURS_POOL_GIB=""
  else
    if [[ -z "${OURS_DEPLOYMENT_POOL_GIB}" ]]; then
      echo "Set OURS_POOL_GIB for an unregistered model pair." >&2
      exit 2
    fi
    OURS_POOL_GIB="${OURS_DEPLOYMENT_POOL_GIB}"
  fi
fi
echo "[sweep] PARENT_MODEL=${PARENT_MODEL} CHILD_MODEL=${CHILD_MODEL} POOL_GIB=${OURS_POOL_GIB:-auto} PARENT_INITIAL_GIB=${OURS_PARENT_INITIAL_GIB:-auto} CHILD_INITIAL_GIB=${OURS_CHILD_INITIAL_GIB:-auto}"
OURS_POOL_RESERVE_GIB="${OURS_POOL_RESERVE_GIB:-0}"
USE_HICACHE="${USE_HICACHE:-0}"
# Resolve the component-local policy once and pass its sealed configuration to
# every fresh engine pair. Full remains the default and keeps prior behavior.
source "${SCRIPT_DIR}/kvcached_cmm_policy_env.sh"
CPU_AFFINITY="${CPU_AFFINITY:-0}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-900}"
STARTUP_POLL_SECONDS="${STARTUP_POLL_SECONDS:-2}"
CASE_GAP_SECONDS="${CASE_GAP_SECONDS:-5}"
FAIL_FAST="${FAIL_FAST:-1}"
MODEL_PAIR_LABEL="$(basename "${PARENT_MODEL}")-$(basename "${CHILD_MODEL}")"
SWEEP_ID="${SWEEP_ID:-ours-improve-${MODEL_PAIR_LABEL,,}-$(date -u +%Y%m%d-%H%M)-$$}"
SWEEP_ROOT="${SWEEP_ROOT:-${REPO_DIR}/results/ours_runtime/${SWEEP_ID}}"
if [[ "${EXPERIMENT_MODE}" == "NO_GMM" ]]; then
  WORKLOAD_NAME_PREFIX="ours-no-gmm-p${OURS_PARENT_INITIAL_GIB}-c${OURS_CHILD_INITIAL_GIB}"
elif [[ "${EXPERIMENT_MODE}" == "NO_AMS" ]]; then
  WORKLOAD_NAME_PREFIX="ours-no-ams-p${OURS_PARENT_INITIAL_GIB}-c${OURS_CHILD_INITIAL_GIB}"
elif [[ "${EXPERIMENT_MODE}" == "NO_CMM" ]]; then
  WORKLOAD_NAME_PREFIX="ours-full-no-cmm-p${OURS_PARENT_INITIAL_GIB}-c${OURS_CHILD_INITIAL_GIB}"
elif [[ "${EXPERIMENT_MODE}" != "FULL" && "${EXPERIMENT_MODE}" != "CUSTOM" ]]; then
  WORKLOAD_NAME_PREFIX="ours-${EXPERIMENT_MODE,,}-p${OURS_PARENT_INITIAL_GIB}-c${OURS_CHILD_INITIAL_GIB}"
  WORKLOAD_NAME_PREFIX="${WORKLOAD_NAME_PREFIX//_/-}"
else
  WORKLOAD_NAME_PREFIX="ours-full-p${OURS_PARENT_INITIAL_GIB}-c${OURS_CHILD_INITIAL_GIB}"
fi

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

if ! is_enabled "${RUN_UNLIMITED}" && [[ -z "${TASK_RPS_LIST//[[:space:]]/}" ]]; then
  echo "Set RUN_UNLIMITED=1 and/or TASK_RPS_LIST='rps ...'" >&2
  exit 2
fi
if [[ -n "${WORKLOAD_LIMIT}" ]] && ! [[ "${WORKLOAD_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKLOAD_LIMIT must be a positive integer when set" >&2
  exit 2
fi
if [[ "${GMM_ARM}" != "STATIC" && "${GMM_ARM}" != "OURS_OS" && "${GMM_ARM}" != "OURS_FULL" ]]; then
  echo "GMM_ARM must be STATIC, OURS_OS, or OURS_FULL" >&2
  exit 2
fi

mkdir -p "${SWEEP_ROOT}"
# Per-case launchers change their working directory before starting the
# workload.  Freeze the artifact root now so admission receipts, pool
# journals, and frozen runners keep naming the same files across that
# boundary even when callers supplied a relative SWEEP_ROOT.
SWEEP_ROOT="$(cd "${SWEEP_ROOT}" && pwd)"
declare -a CASE_RPS=()
if is_enabled "${RUN_UNLIMITED}"; then
  CASE_RPS+=("")
fi
if [[ -n "${TASK_RPS_LIST//[[:space:]]/}" ]]; then
  read -r -a finite_rps_values <<< "${TASK_RPS_LIST}"
  for value in "${finite_rps_values[@]}"; do
    [[ -z "${value}" ]] && continue
    if [[ "${value}" == "inf" || "${value}" == "infinity" ]]; then
      echo "Use RUN_UNLIMITED=1 for the unlimited case; do not put '${value}' in TASK_RPS_LIST" >&2
      exit 2
    fi
    CASE_RPS+=("${value}")
  done
fi

echo "[sweep] cases: $(printf '%s ' "${CASE_RPS[@]:-}")"
echo "[sweep] each case gets fresh engines + pool + online controller"
echo "[sweep] per-case controller timeout: ${TIMEOUT_S}s"
echo "[sweep] mode=${EXPERIMENT_MODE} GMM_ARM=${GMM_ARM} GMM_ACTUATION=${GMM_ACTUATION} AMS=${AMS_ENABLE} CMM_POLICY=${CMM_POLICY} WORKERS=${WORKERS} WORKLOAD_LIMIT=${WORKLOAD_LIMIT:-all}"

SERVER_PID=""
SERVER_PGID=""
CURRENT_CASE_DIR=""
CURRENT_CASE_ID=""

stop_case_containers() {
  local case_id="${CURRENT_CASE_ID:-}"
  [[ -n "${case_id}" ]] || return 0
  command -v docker >/dev/null 2>&1 || return 0
  local -a ids=()
  # The inner online runner normally removes these containers.  Keep this
  # outer, exact-label cleanup as a fail-safe for forced termination before
  # the inner EXIT trap runs.  Never match names or touch another run.
  mapfile -t ids < <(
    docker ps -q --filter "label=opencode-sweep-id=${case_id}" 2>/dev/null \
      || true
  )
  if ((${#ids[@]})); then
    docker rm -f "${ids[@]}" >/dev/null 2>&1 || true
  fi
}

stop_server_group() {
  if [[ -n "${SERVER_PGID}" && "${SERVER_PGID}" =~ ^[0-9]+$ && "${SERVER_PGID}" != "0" && "${SERVER_PGID}" != "$$" ]]; then
    kill -TERM -- "-${SERVER_PGID}" 2>/dev/null || true
    # The inner online runner gives its workload process groups 10 s for
    # cooperative SIGINT and 3 s for TERM before exact-run KILL cleanup.
    # Keep the outer grace period longer than that nested protocol; the old
    # 10 s bound killed the inner cleanup halfway through and orphaned the
    # independently-sessioned opencode CLI.
    for _ in $(seq 1 200); do
      kill -0 -- "-${SERVER_PGID}" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL -- "-${SERVER_PGID}" 2>/dev/null || true
  elif [[ -n "${SERVER_PID}" && "${SERVER_PID}" =~ ^[0-9]+$ ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" && "${SERVER_PID}" =~ ^[0-9]+$ ]]; then
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
  SERVER_PGID=""
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  stop_case_containers
  stop_server_group
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

port_responding() {
  local port="$1"
  curl -fsS --max-time 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
    || curl -fsS --max-time 1 "http://127.0.0.1:${port}/get_model_info" >/dev/null 2>&1
}

wait_for_case_admission() {
  local pid="$1" report="$2" elapsed=0
  while (( elapsed < STARTUP_TIMEOUT_SECONDS )); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "[sweep] server launcher exited during startup; see ${CURRENT_CASE_DIR}/server-launcher.log" >&2
      return 1
    fi
    if [[ -s "${report}" ]] && port_responding "${PARENT_PORT}" && port_responding "${CHILD_PORT}"; then
      return 0
    fi
    sleep "${STARTUP_POLL_SECONDS}"
    elapsed=$((elapsed + STARTUP_POLL_SECONDS))
  done
  echo "[sweep] timed out waiting for fresh engines/admission report: ${CURRENT_CASE_DIR}" >&2
  return 1
}

write_case_manifest() {
  local path="$1" label="$2" run_id="$3" status="$4" report="$5"
  CASE_LABEL="${label}" CASE_RUN_ID="${run_id}" CASE_STATUS="${status}" \
  CASE_REPORT="${report}" CASE_DIR="${CURRENT_CASE_DIR}" CASE_ARM="${GMM_ARM}" \
  CASE_CMM_POLICY="${CMM_POLICY}" \
  CASE_EXPERIMENT_MODE="${EXPERIMENT_MODE}" CASE_AMS_ENABLE="${AMS_ENABLE}" \
  CASE_GMM_ACTUATION="${GMM_ACTUATION}" CASE_CMM_ENABLE="$([[ "${CMM_POLICY}" == "NATIVE" ]] && echo 0 || echo 1)" \
  "${PYTHON}" - "$path" <<'PY'
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
out.write_text(json.dumps({
    "rps": os.environ["CASE_LABEL"] or "inf",
    "arm": os.environ["CASE_ARM"],
    "cmm_policy": os.environ["CASE_CMM_POLICY"],
    "experiment_mode": os.environ["CASE_EXPERIMENT_MODE"],
    "ams_enabled": os.environ["CASE_AMS_ENABLE"] == "1",
    "gmm_actuation_enabled": os.environ["CASE_GMM_ACTUATION"] == "1",
    "cmm_enabled": os.environ["CASE_CMM_ENABLE"] == "1",
    "run_id": os.environ["CASE_RUN_ID"],
    "status": int(os.environ["CASE_STATUS"]),
    "admission_report": os.environ["CASE_REPORT"],
    "case_dir": os.environ["CASE_DIR"],
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

run_case() {
  local task_rps="$1"
  local label="${task_rps:-inf}"
  local stamp="$(date -u +%Y%m%d-%H%M%S)"
  local case_id="${SWEEP_ID}-rps-${label}"
  CURRENT_CASE_ID="${case_id}"
  CURRENT_CASE_DIR="${SWEEP_ROOT}/rps-${label}-${stamp}"
  local server_dir="${CURRENT_CASE_DIR}/server"
  local report="${server_dir}/admission.json"
  local pool_journal="${server_dir}/runtime-pool-journal.json"
  local server_log="${CURRENT_CASE_DIR}/server-launcher.log"
  local case_log="${CURRENT_CASE_DIR}/case-runner.log"
  local runner_source="${REPO_DIR}/scripts/run_multi_ours_online_gmm.sh"
  local runner_name="run_multi_ours_online_gmm.snapshot.sh"
  if [[ "${GMM_ARM}" == "STATIC" ]]; then
    runner_source="${REPO_DIR}/scripts/run_multi_ours_static.sh"
    runner_name="run_multi_ours_static.snapshot.sh"
  fi
  local case_runner="${CURRENT_CASE_DIR}/${runner_name}"
  local status=0
  local default_workload_name_prefix
  local workload_output_prefix
  case "${GMM_ARM}" in
    STATIC) default_workload_name_prefix="static-full" ;;
    OURS_OS) default_workload_name_prefix="ours-os" ;;
    OURS_FULL) default_workload_name_prefix="ours-full" ;;
  esac
  workload_output_prefix="${OUTPUT_PREFIX:-${WORKLOAD_NAME_PREFIX:-${default_workload_name_prefix}}-${MODEL_PAIR_LABEL,,}}"

  mkdir -p "${server_dir}"
  # Freeze the long-lived single-case wrapper before starting any component.
  # Bash does not promise that a script modified in place while it is blocked
  # in a multi-hour child process will resume from the intended source byte.
  # Keeping the exact runner also makes each case independently reproducible.
  cp -- "${runner_source}" "${case_runner}"
  chmod 0444 "${case_runner}"
  local case_runner_sha256
  case_runner_sha256="$(sha256sum "${case_runner}" | awk '{print $1}')"
  echo "[sweep] starting RPS=${label} case=${CURRENT_CASE_DIR}"
  echo "[sweep] frozen case runner=${case_runner} sha256=${case_runner_sha256}"

  # Refuse to attach to an unrelated manually-started server.  A fresh engine
  # pair is a correctness requirement for this sweep, not an optional hint.
  if port_responding "${PARENT_PORT}" || port_responding "${CHILD_PORT}"; then
    echo "[sweep] port ${PARENT_PORT} or ${CHILD_PORT} is already serving; stop existing engines before starting the sweep" >&2
    return 2
  fi

  env \
    GPU_ID="${GPU_ID}" \
    PARENT_PORT="${PARENT_PORT}" CHILD_PORT="${CHILD_PORT}" \
    PARENT_MODEL="${PARENT_MODEL}" CHILD_MODEL="${CHILD_MODEL}" \
    PARENT_TP="${PARENT_TP}" CHILD_TP="${CHILD_TP}" \
    PARENT_COMPONENT_ID="${PARENT_COMPONENT_ID}" CHILD_COMPONENT_ID="${CHILD_COMPONENT_ID}" \
    PARENT_IPC="${PARENT_IPC}" CHILD_IPC="${CHILD_IPC}" \
    AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER}" \
    OURS_POOL_GIB="${OURS_POOL_GIB}" \
    OURS_POOL_RESERVE_GIB="${OURS_POOL_RESERVE_GIB}" \
    OURS_PARENT_INITIAL_GIB="${OURS_PARENT_INITIAL_GIB}" \
    OURS_CHILD_INITIAL_GIB="${OURS_CHILD_INITIAL_GIB}" \
    OURS_RUNTIME_DIR="${server_dir}" \
    OURS_POOL_JOURNAL="${pool_journal}" \
    OURS_ADMISSION_REPORT="${report}" \
    USE_HICACHE="${USE_HICACHE}" \
    CMM_POLICY="${CMM_POLICY}" \
    SGLANG_SCHEDULE_POLICY="${SGLANG_SCHEDULE_POLICY}" \
    AME_SEMANTIC_RETENTION_ENABLE="${AME_SEMANTIC_RETENTION_ENABLE}" \
    CPU_AFFINITY="${CPU_AFFINITY}" \
    setsid bash "${REPO_DIR}/scripts/start_multi_sglang_server_ours.sh" \
    >"${server_log}" 2>&1 &
  SERVER_PID="$!"
  SERVER_PGID="$(ps -o pgid= -p "${SERVER_PID}" | tr -d ' ')"

  if ! wait_for_case_admission "${SERVER_PID}" "${report}"; then
    status=2
  else
    echo "[sweep] fresh engines admitted for RPS=${label}; starting arm=${GMM_ARM}"
    if [[ "${GMM_ARM}" == "STATIC" ]]; then
      if env \
        RUN_ID="${case_id}" \
        RUNTIME_ROOT="${CURRENT_CASE_DIR}/runtime" \
        AME_ADMISSION_REPORT="${report}" \
        POOL_JOURNAL="${pool_journal}" \
        WORKLOAD_TASK_RPS="${task_rps}" \
        WORKLOAD_MODE="${WORKLOAD_MODE}" \
        REPLAY_TRACE="${REPLAY_TRACE}" \
        WORKERS="${WORKERS}" \
        WORKLOAD_LIMIT="${WORKLOAD_LIMIT}" \
        OUTPUT_PREFIX="${workload_output_prefix}" \
        PARENT_PORT="${PARENT_PORT}" CHILD_PORT="${CHILD_PORT}" \
        PARENT_PORT="${PARENT_PORT}" CHILD_PORT="${CHILD_PORT}" \
      PARENT_MODEL="${PARENT_MODEL}" CHILD_MODEL="${CHILD_MODEL}" \
        PARENT_COMPONENT_ID="${PARENT_COMPONENT_ID}" CHILD_COMPONENT_ID="${CHILD_COMPONENT_ID}" \
        PARENT_IPC="${PARENT_IPC}" CHILD_IPC="${CHILD_IPC}" \
        ENGINE_CONFIG="${ENGINE_CONFIG}" \
        AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER}" \
        CPU_AFFINITY="${CPU_AFFINITY}" \
        OURS_REPO_DIR_OVERRIDE="${REPO_DIR}" \
        bash "${case_runner}" \
        >"${case_log}" 2>&1; then
        :
      else
        status=$?
        echo "[sweep] RPS=${label} static arm failed with status=${status}" >&2
      fi
    elif env \
      RUN_ID="${case_id}" \
      RUNTIME_ROOT="${CURRENT_CASE_DIR}/runtime" \
      AME_ADMISSION_REPORT="${report}" \
      POOL_JOURNAL="${pool_journal}" \
      TIMEOUT_S="${TIMEOUT_S}" \
      WORKLOAD_TASK_RPS="${task_rps}" \
      WORKLOAD_MODE="${WORKLOAD_MODE}" \
      REPLAY_TRACE="${REPLAY_TRACE}" \
      WORKERS="${WORKERS}" \
      WORKLOAD_LIMIT="${WORKLOAD_LIMIT}" \
      GMM_ARM="${GMM_ARM}" \
      CMM_POLICY="${CMM_POLICY}" \
      AMS_ENABLE="${AMS_ENABLE}" \
      GMM_ACTUATION="${GMM_ACTUATION}" \
      OUTPUT_PREFIX="${workload_output_prefix}" \
      PARENT_PORT="${PARENT_PORT}" CHILD_PORT="${CHILD_PORT}" \
      PARENT_MODEL="${PARENT_MODEL}" CHILD_MODEL="${CHILD_MODEL}" \
      PARENT_TP="${PARENT_TP}" CHILD_TP="${CHILD_TP}" \
      PARENT_COMPONENT_ID="${PARENT_COMPONENT_ID}" CHILD_COMPONENT_ID="${CHILD_COMPONENT_ID}" \
      PARENT_IPC="${PARENT_IPC}" CHILD_IPC="${CHILD_IPC}" \
      ENGINE_CONFIG="${ENGINE_CONFIG}" \
      AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER}" \
      AME_CONTRACT_PATH="${AME_CONTRACT_PATH}" \
      MODEL_PAIR_CONTRACT_AUTO="${MODEL_PAIR_CONTRACT_AUTO}" \
      OURS_REPO_DIR_OVERRIDE="${REPO_DIR}" \
      bash "${case_runner}" \
      >"${case_log}" 2>&1; then
      :
    else
      status=$?
      echo "[sweep] RPS=${label} online GMM failed with status=${status}" >&2
    fi
  fi

  write_case_manifest "${CURRENT_CASE_DIR}/case.json" "${task_rps}" "${case_id}" "${status}" "${report}"
  stop_case_containers
  stop_server_group
  CURRENT_CASE_ID=""
  CURRENT_CASE_DIR=""
  if (( status != 0 )); then
    if is_enabled "${FAIL_FAST}"; then
      return "${status}"
    fi
    return 1
  fi
  return 0
}

overall_status=0
for task_rps in "${CASE_RPS[@]}"; do
  if ! run_case "${task_rps}"; then
    overall_status=1
    is_enabled "${FAIL_FAST}" && break
  fi
  if [[ "${CASE_GAP_SECONDS}" != "0" ]]; then
    sleep "${CASE_GAP_SECONDS}"
  fi
done

echo "[sweep] finished; artifacts are under ${SWEEP_ROOT}"
exit "${overall_status}"
