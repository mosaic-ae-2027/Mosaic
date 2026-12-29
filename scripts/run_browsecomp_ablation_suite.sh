#!/usr/bin/env bash
# Run selected BrowseComp ablations sequentially; each receives a fresh stack.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if (($#)); then
  MODES=("$@")
else
  read -r -a MODES <<<"${ABLATION_MODES:-FULL NO_AMS NO_GMM NO_CMM NO_AMS_NO_GMM NO_AMS_NO_CMM}"
fi
if ((${#MODES[@]} == 0)); then
  echo "no ablation modes selected" >&2
  exit 2
fi
declare -A seen_modes=()
for mode in "${MODES[@]}"; do
  case "${mode}" in
    FULL|NO_AMS|NO_GMM|NO_CMM|NO_AMS_NO_GMM|NO_AMS_NO_CMM) ;;
    *) echo "unsupported BrowseComp ablation mode: ${mode}" >&2; exit 2 ;;
  esac
  [[ -z "${seen_modes[${mode}]:-}" ]] || {
    echo "duplicate ablation mode: ${mode}" >&2
    exit 2
  }
  seen_modes["${mode}"]=1
done

STAMP="$(date -u +%Y%m%d-%H%M)"
SUITE_ID="${SUITE_ID:-browsecomp-ablation-suite-${STAMP}}"
SUITE_DIR="${SUITE_DIR:-${REPO_DIR}/results/retrieval_ours/${SUITE_ID}}"
[[ ! -e "${SUITE_DIR}" ]] || {
  echo "suite directory already exists: ${SUITE_DIR}" >&2
  exit 2
}
mkdir -p "${SUITE_DIR}"
printf 'mode\tstatus\trun_dir\tthroughput_rps\telapsed_s\tcache_hit_rate\n' \
  >"${SUITE_DIR}/summary.tsv"
printf '%s\n' "$$" >"${SUITE_DIR}/runner.pid"

active_child=""
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ "${active_child}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM -- "-${active_child}" 2>/dev/null || true
    wait "${active_child}" 2>/dev/null || true
  fi
  printf 'EXIT status=%s time=%s\n' "${status}" "$(date -u +%FT%TZ)" >"${SUITE_DIR}/status"
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for mode in "${MODES[@]}"; do
  tag="${mode,,}"
  tag="${tag//_/-}"
  run_dir="${SUITE_DIR}/${tag}"
  printf 'RUNNING mode=%s time=%s\n' "${mode}" "$(date -u +%FT%TZ)" >"${SUITE_DIR}/status"
  setsid env RUN_ID="${SUITE_ID}-${tag}" RUN_DIR="${run_dir}" \
    bash "${SCRIPT_DIR}/run_browsecomp_ablation_case.sh" "${mode}" \
    >"${SUITE_DIR}/${tag}.log" 2>&1 &
  active_child=$!
  wait "${active_child}"
  active_child=""
  "${FAISS_PYTHON:-/usr/bin/python3}" - \
    "${run_dir}/workload/summary.json" "${mode}" "${run_dir}" \
    >>"${SUITE_DIR}/summary.tsv" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
usage = summary.get("llm_usage") or {}
print("\t".join(map(str, (
    sys.argv[2], "complete", sys.argv[3], summary.get("throughput_rps"),
    summary.get("elapsed_s"), usage.get("global_prefix_cache_hit_rate"),
))))
PY
done

printf 'COMPLETE time=%s\n' "$(date -u +%FT%TZ)" >"${SUITE_DIR}/status"
trap - EXIT INT TERM
