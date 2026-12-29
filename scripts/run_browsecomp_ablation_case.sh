#!/usr/bin/env bash
# Run one complete BrowseComp ablation with a fresh LLM/retrieval/GMM stack.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:-${EXPERIMENT_MODE:-}}"
source "${SCRIPT_DIR}/ablation_mode.sh"

case "${MODE}" in
  FULL|NO_AMS|NO_GMM|NO_CMM|NO_AMS_NO_GMM|NO_AMS_NO_CMM) ;;
  *)
    echo "usage: $0 {FULL|NO_AMS|NO_GMM|NO_CMM|NO_AMS_NO_GMM|NO_AMS_NO_CMM}" >&2
    exit 2
    ;;
esac
resolve_ablation_mode "${MODE}"

FULL_PROFILE_SEED_DIR="${FULL_PROFILE_SEED_DIR:-${REPO_DIR}/results/retrieval_ours/search-r1-llama70b-fullgpu37-domainfix-profile-500-20260825/weight-profile-calibration/profile-snapshot}"
NO_CMM_PROFILE_SEED_DIR="${NO_CMM_PROFILE_SEED_DIR:-${REPO_DIR}/results/retrieval_calibration/browsecomp-no-cmm-calibration-20260904-170830/profile-snapshot}"
if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
  PROFILE_NAMESPACE="retrieval-profile-v2-strict-no-lmm"
  PROFILE_SEED_DIR="${NO_CMM_PROFILE_SEED_DIR}"
else
  PROFILE_NAMESPACE="retrieval-profile-v1"
  PROFILE_SEED_DIR="${FULL_PROFILE_SEED_DIR}"
fi
[[ -f "${PROFILE_SEED_DIR}/snapshot.json" ]] || {
  echo "profile snapshot is missing: ${PROFILE_SEED_DIR}" >&2
  exit 2
}

# The fixed-budget NO_GMM arms start IVF at the CMM-published maximum from
# the qualified profile. Other arms retain the matched approximately-10-GB
# initial point and allow online GMM actuation.
DEFAULT_INDEX_BUDGET_BYTES="${DEFAULT_INDEX_BUDGET_BYTES:-9596567552}"
if [[ "${ABLATION_GMM_ACTUATION}" == "0" ]]; then
  INDEX_INITIAL_BUDGET_BYTES="$(${FAISS_PYTHON:-/usr/bin/python3} - "${PROFILE_SEED_DIR}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
matches = []
for path in root.glob("*.service-profile.json"):
    value = json.loads(path.read_text())
    if value.get("component_instance_id") == "vector-index":
        matches.append(int(value["budget_domain"]["maximum_bytes"]))
if len(matches) != 1:
    raise SystemExit(f"expected one vector-index service profile, found {len(matches)}")
print(matches[0])
PY
)"
else
  INDEX_INITIAL_BUDGET_BYTES="${DEFAULT_INDEX_BUDGET_BYTES}"
fi

MODE_TAG="${MODE,,}"
MODE_TAG="${MODE_TAG//_/-}"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
RUN_ID="${RUN_ID:-browsecomp-ablation-${MODE_TAG}-${STAMP}}"
RUN_DIR="${RUN_DIR:-${REPO_DIR}/results/retrieval_ours/${RUN_ID}}"
[[ ! -e "${RUN_DIR}" ]] || {
  echo "result directory already exists: ${RUN_DIR}" >&2
  exit 2
}

printf '[browsecomp-ablation] mode=%s run_dir=%s index_initial_bytes=%s profile=%s\n' \
  "${MODE}" "${RUN_DIR}" "${INDEX_INITIAL_BUDGET_BYTES}" "${PROFILE_SEED_DIR}"
if [[ "${PRINT_CONFIG_ONLY:-0}" == "1" ]]; then
  exit 0
fi

env \
  EXPERIMENT_MODE="${MODE}" WORKLOAD=browsecomp-plus \
  GPU_IDS=0,1,2,3 TP_SIZE=4 \
  MODEL_PATH=/opt/mosaic-ae/models/Llama-3.3-70B-Instruct \
  CONTEXT_LENGTH=131072 MEM_FRACTION_STATIC=0.90 \
  POOL_BUDGET_BYTES=39728447488 \
  EMBEDDER_INITIAL_BUDGET_BYTES=1120543744 \
  INDEX_INITIAL_BUDGET_BYTES="${INDEX_INITIAL_BUDGET_BYTES}" INDEX_START_POOL=10GB \
  NUM_REQUESTS=41 CONCURRENCY=41 RETRIEVAL_CONCURRENCY=16 RPS=-1 \
  NPROBE=512 BROWSECOMP_MAX_TURNS=0 BROWSECOMP_REQUEST_TIMEOUT_SECONDS=7200 \
  BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS:-${REPO_DIR}/data/traces/deep_research/records_success_trunc.json}" \
  CONTROL_TIMEOUT_SECONDS=43200 \
  PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" PROFILE_SEED_DIR="${PROFILE_SEED_DIR}" \
  RUN_ID="${RUN_ID}" RUN_DIR="${RUN_DIR}" \
  bash "${SCRIPT_DIR}/run_retrieval_ours_online_gmm.sh"

"${FAISS_PYTHON:-/usr/bin/python3}" - \
  "${RUN_DIR}/workload/summary.json" "${RUN_DIR}/manifest.json" "${MODE}" <<'PY'
import json
import sys
from pathlib import Path

summary_path, manifest_path, expected_mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
summary = json.loads(summary_path.read_text())
manifest = json.loads(manifest_path.read_text())
assert summary.get("count") == summary.get("success") == 41, summary
assert manifest.get("experiment_mode") == expected_mode, manifest.get("experiment_mode")
assert manifest.get("rps") == -1 and manifest.get("retrieval_concurrency") == 16
assert manifest.get("concurrency") == 41
print(json.dumps({
    "mode": expected_mode,
    "run_dir": str(summary_path.parents[1]),
    "elapsed_s": summary.get("elapsed_s"),
    "throughput_rps": summary.get("throughput_rps"),
    "cache_hit_rate": (summary.get("llm_usage") or {}).get("global_prefix_cache_hit_rate"),
}, sort_keys=True))
PY
