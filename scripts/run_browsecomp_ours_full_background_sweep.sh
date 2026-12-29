#!/usr/bin/env bash
# Detached BrowseComp-Plus sweep for one orthogonal ablation mode. Each RPS
# point owns a fresh stack and starts from the same immutable profile.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-FULL}"
source "${SCRIPT_DIR}/ablation_mode.sh"
resolve_ablation_mode "${EXPERIMENT_MODE}" || exit $?
[[ "${EXPERIMENT_MODE}" != "CUSTOM" ]] || {
  echo "CUSTOM is not supported by this paper-sweep wrapper; use run_retrieval_ours_online_gmm.sh" >&2
  exit 2
}
MODE_TAG="${EXPERIMENT_MODE,,}"
MODE_TAG="${MODE_TAG//_/-}"

RPS_CASES="${RPS_CASES:--1}"
if [[ -z "${SWEEP_ID:-}" ]]; then
  if [[ "${EXPERIMENT_MODE}" == "FULL" ]]; then
    SWEEP_ID="browsecomp-ours-full-rc16-rps-0p002-0p005-0p01-$(date -u +%Y%m%d-%H%M%S)"
  else
    SWEEP_ID="browsecomp-ours-${MODE_TAG}-rc16-$(date -u +%Y%m%d-%H%M%S)"
  fi
fi
SWEEP_DIR="${SWEEP_DIR:-${REPO_DIR}/results/retrieval_ours/${SWEEP_ID}}"
if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
  PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-profile-v2-strict-no-lmm}"
  PROFILE_SEED_DIR="${PROFILE_SEED_DIR:-${NAIVE_PROFILE_SEED_DIR:-${REPO_DIR}/ae/calibration/retrieval_4a800_no_cmm_profile_snapshot}}"
  [[ -f "${PROFILE_SEED_DIR}/snapshot.json" ]] || {
    echo "NO_CMM combinations require PROFILE_SEED_DIR (or NAIVE_PROFILE_SEED_DIR) for the native local policy" >&2
    exit 2
  }
else
  PROFILE_NAMESPACE="${PROFILE_NAMESPACE:-retrieval-profile-v1}"
  PROFILE_SEED_DIR="${PROFILE_SEED_DIR:-${REPO_DIR}/results/retrieval_ours/search-r1-llama70b-fullgpu37-domainfix-profile-500-20260825/weight-profile-calibration/profile-snapshot}"
fi
# Historical inf/0.008 defaults are valid only for FULL. Other modes must not
# silently combine their results with a different treatment.
if [[ "${EXPERIMENT_MODE}" == "FULL" ]]; then
  PREVIOUS_INF_DIR="${PREVIOUS_INF_DIR:-${REPO_DIR}/results/retrieval_ours/browsecomp-ams-full41-rc16-inf-20260826-074540}"
  PREVIOUS_0P008_DIR="${PREVIOUS_0P008_DIR:-${REPO_DIR}/results/retrieval_ours/browsecomp-ams-full41-rc16-0p008-20260826-074540}"
else
  PREVIOUS_INF_DIR="${PREVIOUS_INF_DIR:-${SWEEP_DIR}/external-rps-inf-not-provided}"
  PREVIOUS_0P008_DIR="${PREVIOUS_0P008_DIR:-${SWEEP_DIR}/external-rps-0p008-not-provided}"
fi
FAISS_PYTHON="${FAISS_PYTHON:-/usr/bin/python3}"

mkdir -p "${SWEEP_DIR}"
printf '%s\n' "$$" >"${SWEEP_DIR}/runner.pid"
printf 'RUNNING %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${SWEEP_DIR}/sweep.status"

active_child=""
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ "${active_child}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM "${active_child}" 2>/dev/null || true
    wait "${active_child}" 2>/dev/null || true
  fi
  printf 'STOPPED status=%s time=%s\n' "${status}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >"${SWEEP_DIR}/sweep.status"
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

declare -a statuses=()
for rps in ${RPS_CASES}; do
  tag="${rps//./p}"
  run_id="${SWEEP_ID}-rps-${tag}"
  run_dir="${SWEEP_DIR}/rps-${tag}"
  printf '[sweep] start rps=%s run_dir=%s time=%s\n' \
    "${rps}" "${run_dir}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'RUNNING rps=%s time=%s\n' "${rps}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >"${SWEEP_DIR}/sweep.status"

  env \
    EXPERIMENT_MODE="${EXPERIMENT_MODE}" WORKLOAD=browsecomp-plus \
    GPU_IDS=0,1,2,3 TP_SIZE=4 \
    MODEL_PATH=/opt/mosaic-ae/models/Llama-3.3-70B-Instruct \
    CONTEXT_LENGTH=131072 MEM_FRACTION_STATIC=0.90 \
    POOL_BUDGET_BYTES=39728447488 \
    EMBEDDER_INITIAL_BUDGET_BYTES=1120543744 \
    INDEX_INITIAL_BUDGET_BYTES=9596567552 INDEX_START_POOL=10GB \
    NUM_REQUESTS=41 CONCURRENCY=41 RETRIEVAL_CONCURRENCY=16 \
    RPS="${rps}" NPROBE=512 BROWSECOMP_MAX_TURNS=0 \
    BROWSECOMP_REQUEST_TIMEOUT_SECONDS=7200 \
    CONTROL_TIMEOUT_SECONDS=43200 \
    PROFILE_NAMESPACE="${PROFILE_NAMESPACE}" PROFILE_SEED_DIR="${PROFILE_SEED_DIR}" \
    RUN_ID="${run_id}" RUN_DIR="${run_dir}" \
    bash "${SCRIPT_DIR}/run_retrieval_ours_online_gmm.sh" \
    >"${SWEEP_DIR}/rps-${tag}.runner.log" 2>&1 &
  active_child=$!
  wait "${active_child}"
  status=$?
  active_child=""
  statuses+=("${rps}:${status}")
  printf '[sweep] finish rps=%s status=%s time=%s\n' \
    "${rps}" "${status}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
done

"${FAISS_PYTHON}" - \
  "${SWEEP_DIR}" "${PREVIOUS_INF_DIR}" "${PREVIOUS_0P008_DIR}" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

sweep, previous_inf, previous_0008 = map(Path, sys.argv[1:])
cases = {
    "inf": previous_inf,
    "0.002": sweep / "rps-0p002",
    "0.005": sweep / "rps-0p005",
    "0.008": previous_0008,
    "0.01": sweep / "rps-0p01",
}
rows = []
for rps, root in cases.items():
    summary_path = root / "workload" / "summary.json"
    if not summary_path.is_file():
        rows.append({"rps": rps, "run_dir": str(root), "status": "missing"})
        continue
    value = json.loads(summary_path.read_text())
    latency = value.get("latency_ms") or {}
    usage = value.get("llm_usage") or {}
    gpu_values = []
    telemetry = root / "gpu-telemetry.csv"
    if telemetry.is_file():
        for line in telemetry.read_text().splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 3:
                try:
                    gpu_values.append(float(fields[2]))
                except ValueError:
                    pass
    rows.append({
        "rps": rps,
        "run_dir": str(root),
        "status": "complete" if value.get("count") == 41 and value.get("success") == 41 else "incomplete",
        "count": value.get("count"),
        "success": value.get("success"),
        "elapsed_s": value.get("elapsed_s"),
        "throughput_rps": value.get("throughput_rps"),
        "avg_latency_ms": latency.get("avg"),
        "p50_latency_ms": latency.get("p50"),
        "p90_latency_ms": latency.get("p90"),
        "p99_latency_ms": latency.get("p99"),
        "prompt_tokens": usage.get("prompt_tokens_total"),
        "cached_tokens": usage.get("cached_tokens_total"),
        "cache_hit_rate": usage.get("global_prefix_cache_hit_rate"),
        "gpu_util_mean": statistics.fmean(gpu_values) if gpu_values else None,
    })

fields = [
    "rps", "run_dir", "status", "count", "success", "elapsed_s",
    "throughput_rps", "avg_latency_ms", "p50_latency_ms",
    "p90_latency_ms", "p99_latency_ms", "prompt_tokens", "cached_tokens",
    "cache_hit_rate", "gpu_util_mean",
]
with (sweep / "combined-summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
(sweep / "combined-summary.json").write_text(json.dumps(rows, indent=2) + "\n")
PY

final_status=0
for row in "${statuses[@]}"; do
  [[ "${row##*:}" == "0" ]] || final_status=1
done
printf 'COMPLETE status=%s time=%s\n' "${final_status}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  >"${SWEEP_DIR}/sweep.status"
trap - EXIT INT TERM
exit "${final_status}"
