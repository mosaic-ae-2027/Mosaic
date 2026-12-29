#!/usr/bin/env bash
# Independent, fresh-engine Search-R1 runs for one orthogonal ablation mode.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-FULL}"
source "${SCRIPT_DIR}/ablation_mode.sh"
resolve_ablation_mode "${EXPERIMENT_MODE}"
[[ "${EXPERIMENT_MODE}" != "CUSTOM" ]] || {
  echo "CUSTOM is not supported by this paper-sweep wrapper; use run_retrieval_ours_online_gmm.sh" >&2
  exit 2
}
MODE_TAG="${EXPERIMENT_MODE,,}"
MODE_TAG="${MODE_TAG//_/-}"
if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
  CALIBRATION_LOCAL_POLICY=naive
  PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-profile-v2-strict-no-lmm}"
else
  CALIBRATION_LOCAL_POLICY=ours
  PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-profile-v1}"
fi

MODEL_PATH="${MODEL_PATH:-/opt/mosaic-ae/models/Llama-3.3-70B-Instruct}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
# The elastic pool excludes model/framework/CUDA workspace.  Under the full
# 500-task burst, 37 GiB reaches 78,167--78,349 MiB (95.4--95.6% of the
# 81,920-MiB device) and completes without allocator failure.  The next
# whole-GiB point (38 GiB) crosses the physical-guard boundary during a
# transient allocation.
# This is a deployment envelope; callers may override it without changing GMM.
POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES:-39728447488}"       # 37 GiB per GPU
INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES:-9596567552}"
INDEX_START_POOL="${INDEX_START_POOL:-9596567552}"
EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES:-1120543744}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"
SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"
NUM_REQUESTS="${NUM_REQUESTS:-500}"
CONCURRENCY="${CONCURRENCY:-500}"
RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY:-16}"
RPS_CASES="${RPS_CASES:--1 2}"
PROFILE_SEED_DIR="${PROFILE_SEED_DIR:-}"
AUTO_CALIBRATE_WEIGHT_PROFILES="${AUTO_CALIBRATE_WEIGHT_PROFILES:-true}"
SWEEP_ID="${SWEEP_ID:-search-r1-llama3p3-70b-tp4-ours-${MODE_TAG}-$(date -u +%Y%m%d-%H%M%S)-$$}"
SWEEP_DIR="${SWEEP_DIR:-${REPO_DIR}/results/retrieval_ours/${SWEEP_ID}}"

mkdir -p "${SWEEP_DIR}"
if [[ -z "${PROFILE_SEED_DIR}" && "${AUTO_CALIBRATE_WEIGHT_PROFILES}" == "true" ]]; then
  calibration_dir="${SWEEP_DIR}/weight-profile-calibration"
  echo "[retrieval-sweep] calibrating opaque weight residency profiles: ${calibration_dir}"
  env \
    GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
    MODEL_PATH="${MODEL_PATH}" \
    POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
    MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC}" \
    INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES}" \
    INDEX_START_POOL="${INDEX_START_POOL}" \
    EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES}" \
    LOCAL_POLICY="${CALIBRATION_LOCAL_POLICY}" \
    PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" \
    RUN_DIR="${calibration_dir}" \
    bash "${SCRIPT_DIR}/calibrate_retrieval_weight_profiles.sh"
  PROFILE_SEED_DIR="${calibration_dir}/profile-snapshot"
fi
if [[ -n "${PROFILE_SEED_DIR}" && ! -f "${PROFILE_SEED_DIR}/snapshot.json" ]]; then
  echo "PROFILE_SEED_DIR is not an immutable component profile snapshot" >&2
  exit 2
fi
printf '%s\n' \
  "experiment_mode=${EXPERIMENT_MODE}" \
  "ams_enabled=${ABLATION_AMS_ENABLE}" \
  "gmm_actuation_enabled=${ABLATION_GMM_ACTUATION}" \
  "cmm_enabled=${ABLATION_CMM_ENABLE}" \
  "model=${MODEL_PATH}" \
  "gpu_ids=${GPU_IDS}" \
  "tp_size=${TP_SIZE}" \
  "context_length=${CONTEXT_LENGTH}" \
  "component_placement=all-components-on-all-gpus" \
  "pool_budget_bytes=${POOL_BUDGET_BYTES}" \
  "execution_mem_fraction_static=${MEM_FRACTION_STATIC}" \
  "index_initial_budget_bytes=${INDEX_INITIAL_BUDGET_BYTES}" \
  "embedder_initial_budget_bytes=${EMBEDDER_INITIAL_BUDGET_BYTES}" \
  "initial_residency=llm-kv+ivf+embedder-on-gpu" \
  "replay_records=${SEARCH_R1_RECORDS}" \
  "replay_no_thinking=false" \
  "num_requests=${NUM_REQUESTS}" \
  "concurrency=${CONCURRENCY}" \
  "retrieval_concurrency=${RETRIEVAL_CONCURRENCY}" \
  "profile_seed_dir=${PROFILE_SEED_DIR}" \
  "runtime_profile_correction=enabled" \
  "rps_cases=${RPS_CASES}" >"${SWEEP_DIR}/sweep.config"

for rps in ${RPS_CASES}; do
  if [[ "${rps}" == "inf" || "${rps}" == "-1" ]]; then
    effective_rps=-1
    label=inf
  else
    effective_rps="${rps}"
    label="${rps}"
  fi
  case_dir="${SWEEP_DIR}/rps-${label}"
  echo "[retrieval-sweep] starting fresh ${EXPERIMENT_MODE} case rps=${label} result=${case_dir}"
  env \
    EXPERIMENT_MODE="${EXPERIMENT_MODE}" WORKLOAD=search-r1 \
    MODEL_PATH="${MODEL_PATH}" \
    MODEL_COMPONENT_ID=retrieval-llm-llama3p3-70b \
    MODEL_IPC_NAME="ours_retrieval_llama3p3_70b_${label//./p}_$$" \
    GPU_IDS="${GPU_IDS}" TP_SIZE="${TP_SIZE}" \
    CONTEXT_LENGTH="${CONTEXT_LENGTH}" \
    POOL_BUDGET_BYTES="${POOL_BUDGET_BYTES}" \
    MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC}" \
    INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES}" \
    INDEX_START_POOL="${INDEX_START_POOL}" \
    EMBEDDER_INITIAL_BUDGET_BYTES="${EMBEDDER_INITIAL_BUDGET_BYTES}" \
    SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
    PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" PROFILE_SEED_DIR="${PROFILE_SEED_DIR}" \
    NUM_REQUESTS="${NUM_REQUESTS}" CONCURRENCY="${CONCURRENCY}" \
    RETRIEVAL_CONCURRENCY="${RETRIEVAL_CONCURRENCY}" \
    RPS="${effective_rps}" RUN_DIR="${case_dir}" \
    bash "${SCRIPT_DIR}/run_retrieval_ours_online_gmm.sh"
done

echo "[retrieval-sweep] completed: ${SWEEP_DIR}"
