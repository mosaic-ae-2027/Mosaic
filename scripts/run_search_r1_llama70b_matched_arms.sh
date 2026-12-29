#!/usr/bin/env bash
# Run fresh-engine Static/Ours-OS/w-o-LMM/Ours-Full matched cases.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE_SEED_DIR="${PROFILE_SEED_DIR:-}"
NAIVE_PROFILE_SEED_DIR="${NAIVE_PROFILE_SEED_DIR:-}"
AUTO_CALIBRATE_WEIGHT_PROFILES="${AUTO_CALIBRATE_WEIGHT_PROFILES:-true}"

MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Llama-3.3-70B-Instruct}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
# Same measured per-device envelope as the Ours-Full 500-task endpoint.  All
# matched arms receive this identical physical capacity.
POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES:-39728447488}"
INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES:-9596567552}"
INDEX_START_POOL="${INDEX_START_POOL:-9596567552}"
EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES:-1120543744}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"
CONTROL_INTERVAL_SECONDS="${CONTROL_INTERVAL_SECONDS:-6}"
SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"
NUM_REQUESTS="${NUM_REQUESTS:-500}"
CONCURRENCY="${CONCURRENCY:-500}"
RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY:-16}"
ARM_CASES="${ARM_CASES:-static ours_os ours_full}"
# Unlimited arrival is the fast method-development point.  Set
# RPS_CASES='-1 2' for the final throughput-plus-latency pair.
RPS_CASES="${RPS_CASES:--1}"
EXPERIMENT_ID="${EXPERIMENT_ID:-search-r1-llama70b-matched-$(date -u +%Y%m%d-%H%M%S)-$$}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-${REPO_DIR}/results/retrieval_ours/${EXPERIMENT_ID}}"

mkdir -p "${EXPERIMENT_DIR}"
if [[ -z "${PROFILE_SEED_DIR}" && "${AUTO_CALIBRATE_WEIGHT_PROFILES}" == "true" ]]; then
  calibration_dir="${EXPERIMENT_DIR}/weight-profile-calibration"
  echo "[matched] calibrating opaque weight residency profiles: ${calibration_dir}"
  env \
    GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
    MODEL_PATH="${MODEL_PATH}" \
    POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
    MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC}" \
    INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES}" \
    INDEX_START_POOL="${INDEX_START_POOL}" \
    EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES}" \
    RUN_DIR="${calibration_dir}" \
    bash "${SCRIPT_DIR}/calibrate_retrieval_weight_profiles.sh"
  PROFILE_SEED_DIR="${calibration_dir}/profile-snapshot"
fi
if [[ -n "${PROFILE_SEED_DIR}" && ! -f "${PROFILE_SEED_DIR}/snapshot.json" ]]; then
  echo "PROFILE_SEED_DIR is not an immutable profile snapshot" >&2
  exit 2
fi
if [[ -n "${PROFILE_SEED_DIR}" ]]; then
  INPUT_PROFILE_SNAPSHOT="${EXPERIMENT_DIR}/input-profile-snapshot"
  [[ ! -e "${INPUT_PROFILE_SNAPSHOT}" ]] || {
    echo "matched input snapshot already exists: ${INPUT_PROFILE_SNAPSHOT}" >&2
    exit 2
  }
  cp -a "${PROFILE_SEED_DIR}" "${INPUT_PROFILE_SNAPSHOT}"
  PROFILE_SEED_DIR="${INPUT_PROFILE_SNAPSHOT}"
else
  printf '%s\n' \
    'profile_prior=COLD_DEPLOYMENT_ENVELOPE' \
    'cross_run_observations=NONE' \
    >"${EXPERIMENT_DIR}/input-profile-cold.txt"
fi

NAIVE_INPUT_PROFILE_SNAPSHOT=""
if [[ " ${ARM_CASES} " == *" without_lmm "* ]]; then
  [[ -n "${NAIVE_PROFILE_SEED_DIR}" && -f "${NAIVE_PROFILE_SEED_DIR}/snapshot.json" ]] || {
    echo "NAIVE_PROFILE_SEED_DIR must be an immutable profile snapshot for without_lmm" >&2
    exit 2
  }
  NAIVE_INPUT_PROFILE_SNAPSHOT="${EXPERIMENT_DIR}/input-profile-snapshot-naive"
  [[ ! -e "${NAIVE_INPUT_PROFILE_SNAPSHOT}" ]] || {
    echo "naive input snapshot already exists: ${NAIVE_INPUT_PROFILE_SNAPSHOT}" >&2
    exit 2
  }
  cp -a "${NAIVE_PROFILE_SEED_DIR}" "${NAIVE_INPUT_PROFILE_SNAPSHOT}"
  NAIVE_PROFILE_SEED_DIR="${NAIVE_INPUT_PROFILE_SNAPSHOT}"
fi

for arm in ${ARM_CASES}; do
  case "${arm}" in
    static|ours_os|without_lmm|ours_full) ;;
    *) echo "unsupported arm: ${arm}" >&2; exit 2 ;;
  esac
  control_arm="${arm}"
  experiment_mode=CUSTOM
  local_policy="ours"
  profile_namespace="retrieval-profile-v1"
  case_profile_seed_dir="${PROFILE_SEED_DIR}"
  if [[ "${arm}" == "without_lmm" ]]; then
    control_arm="ours_full"
    experiment_mode=NO_CMM
    local_policy="naive"
    profile_namespace="retrieval-profile-v2-strict-no-lmm"
    case_profile_seed_dir="${NAIVE_PROFILE_SEED_DIR}"
  fi

  for rps in ${RPS_CASES}; do
    if [[ "${rps}" == "inf" || "${rps}" == "-1" ]]; then
      effective_rps=-1
      label=inf
    else
      effective_rps="${rps}"
      label="${rps}"
    fi
    case_dir="${EXPERIMENT_DIR}/${arm}-rps-${label}"
    echo "[matched] arm=${arm} control=${control_arm} local=${local_policy} rps=${label} result=${case_dir}"
    env \
      EXPERIMENT_MODE="${experiment_mode}" ARM="${control_arm}" EXPERIMENT_ARM="${arm}" LOCAL_POLICY="${local_policy}" WORKLOAD=search-r1 \
      MODEL_PATH="${MODEL_PATH}" \
      CONTEXT_LENGTH="${CONTEXT_LENGTH}" \
      MODEL_COMPONENT_ID=retrieval-llm-llama3p3-70b \
      MODEL_IPC_NAME="matched_${arm}_${label}_$$" \
      GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
      POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
      MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC}" \
      INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES}" \
      INDEX_START_POOL="${INDEX_START_POOL}" \
      EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES}" \
      CONTROL_INTERVAL_SECONDS="${CONTROL_INTERVAL_SECONDS}" \
      SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
      NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
      RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY}" RPS="${effective_rps}" \
      PROFILE_NAMESPACE="${profile_namespace}" PROFILE_SEED_DIR="${case_profile_seed_dir}" \
      RUN_DIR="${case_dir}" \
      bash "${SCRIPT_DIR}/run_retrieval_ours_online_gmm.sh"
  done
done

echo "[matched] completed: ${EXPERIMENT_DIR}"
