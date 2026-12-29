#!/usr/bin/env bash
# =============================================================================
# ae/run_all_main.sh
# One-click ASPLOS AE runner for all Main Experiments + automatic result
# aggregation and figure plotting.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/env.sh"

MODE="burst"               # smoke | burst | online | full
WORKLOAD_GROUP="all"       # all (A800 7) | rtx4090 (4090 3) | all_10 | multi_comp | single_comp | csv
SYSTEM_PROFILE="core"         # core | mosaic_only
TAG="ae-main-$(date -u +%Y%m%d-%H%M%S)"
MOCK_TOOLS=1
PLOT_ONLY=0
SKIP_CHECK=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash ae/run_all_main.sh [options]

Options:
  --mode <smoke|burst|online|full>   Workload scale (default: burst)
  --workloads <group|csv>            all (default: 7 A800 workloads)
                                     | rtx4090     (search_r1_4090,bfcl_qwen4b,mini_swe_qwen4b)
                                     | all_10      (all 10 A800 + RTX 4090 configurations)
                                     | multi_comp  (opencode,search_r1,deep_research — Fig. 8/10/11)
                                     | single_comp (bfcl,bfcl_llama70b,mini_swe,mini_swe_llama70b — Fig. 9/12/13)
                                     | comma-separated list e.g. opencode,bfcl,bfcl_llama70b
  --systems <core|mosaic_only>          core: Mosaic + key baselines per workload (default)
                                       - opencode:       sglang, ta, prism, mosaic
                                       - search_r1:      sglang, ta, vectorliterag, mosaic
                                       - search_r1_4090: sglang, vllm, ta, hedrarag, vectorliterag, mosaic
                                       - deep_research:  sglang, ta, vectorliterag, mosaic
                                       - bfcl*:          sglang, vllm, ta, mosaic
                                       - mini_swe*:      sglang, vllm, ta, mosaic
                                     mosaic_only: Mosaic only (fastest smoke check)
  --mock-tools                       Use Docker-free recorded-tool replay for OpenCode & mini-swe-agent (default)
  --real-docker                      Disable --mock-tools and execute live SWE-bench Docker containers
  --tag <name>                       Shared run tag prefix
  --plot-only                        Skip running experiments; collect & plot existing results
  --skip-check                       Skip ae/check_env.sh preflight
  --dry-run                          Print execution plan without launching GPUs
  -h, --help                         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)        MODE="$2"; shift 2 ;;
    --workloads)   WORKLOAD_GROUP="$2"; shift 2 ;;
    --systems)        SYSTEM_PROFILE="$2"; shift 2 ;;
    --mock-tools)  MOCK_TOOLS=1; shift ;;
    --real-docker) MOCK_TOOLS=0; shift ;;
    --tag)         TAG="$2"; shift 2 ;;
    --plot-only)   PLOT_ONLY=1; shift ;;
    --skip-check)  SKIP_CHECK=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             ae_die "Unknown option: $1" ;;
  esac
done

case "${MODE}" in
  smoke|burst|online|full) ;;
  *) ae_die "Unsupported --mode '${MODE}'" ;;
esac

case "${SYSTEM_PROFILE}" in
  core|mosaic_only) ;;
  *) ae_die "Unsupported --systems '${SYSTEM_PROFILE}' (expected: core|mosaic_only)" ;;
esac

case "${WORKLOAD_GROUP}" in
  all|a800)    WORKLOADS=(opencode search_r1 deep_research bfcl bfcl_llama70b mini_swe mini_swe_llama70b) ;;
  rtx4090)     WORKLOADS=(search_r1_4090 bfcl_qwen4b mini_swe_qwen4b) ;;
  all_10)      WORKLOADS=(opencode search_r1 search_r1_4090 deep_research bfcl_qwen4b bfcl bfcl_llama70b mini_swe_qwen4b mini_swe mini_swe_llama70b) ;;
  multi_comp)  WORKLOADS=(opencode search_r1 deep_research) ;;
  single_comp) WORKLOADS=(bfcl bfcl_llama70b mini_swe mini_swe_llama70b) ;;
  *)           IFS=',' read -r -a WORKLOADS <<<"${WORKLOAD_GROUP}" ;;
esac

systems_for_workload() {
  local wl="$1"
  if [[ "${SYSTEM_PROFILE}" == "mosaic_only" ]]; then
    echo "mosaic"
    return
  fi
  case "${wl}" in
    opencode)                               echo "sglang ta prism mosaic" ;;
    search_r1)                              echo "sglang ta vectorliterag mosaic" ;;
    search_r1_4090)                         echo "sglang vllm ta hedrarag vectorliterag mosaic" ;;
    deep_research)                          echo "sglang ta vectorliterag mosaic" ;;
    bfcl|bfcl_qwen4b|bfcl_llama70b)         echo "sglang vllm ta mosaic" ;;
    mini_swe|mini_swe_qwen4b|mini_swe_llama70b) echo "sglang vllm ta mosaic" ;;
    *)                                      ae_die "Unknown workload: ${wl}" ;;
  esac
}

run_workload_system() {
  local wl="$1"
  local sys="$2"
  shift 2
  local -a mock_args=()
  if [[ "${MOCK_TOOLS}" == "1" ]]; then
    case "${wl}" in
      opencode) mock_args=(--mock-tools) ;;
      mini_swe|mini_swe_llama70b|mini_swe_qwen4b) mock_args=(--mock-tools --mock-tool-delay 0.7) ;;
    esac
  else
    case "${wl}" in
      opencode|mini_swe|mini_swe_llama70b|mini_swe_qwen4b) mock_args=(--real-docker) ;;
    esac
  fi
  case "${wl}" in
    bfcl_qwen4b)
      bash "${SCRIPT_DIR}/main_exp/run_bfcl.sh" --model-preset qwen4b --system "${sys}" "$@"
      ;;
    bfcl_llama70b)
      bash "${SCRIPT_DIR}/main_exp/run_bfcl.sh" --model-preset llama70b --system "${sys}" "$@"
      ;;
    mini_swe_qwen4b)
      bash "${SCRIPT_DIR}/main_exp/run_mini_swe.sh" --model-preset qwen4b --system "${sys}" "${mock_args[@]}" "$@"
      ;;
    mini_swe_llama70b)
      bash "${SCRIPT_DIR}/main_exp/run_mini_swe.sh" --model-preset llama70b --system "${sys}" "${mock_args[@]}" "$@"
      ;;
    mini_swe)
      bash "${SCRIPT_DIR}/main_exp/run_mini_swe.sh" --model-preset qwen32b --system "${sys}" "${mock_args[@]}" "$@"
      ;;
    opencode)
      bash "${SCRIPT_DIR}/main_exp/run_opencode.sh" --system "${sys}" "${mock_args[@]}" "$@"
      ;;
    *)
      bash "${SCRIPT_DIR}/main_exp/run_${wl}.sh" --system "${sys}" "$@"
      ;;
  esac
}

if [[ "${PLOT_ONLY}" == "0" ]]; then
  if [[ "${SKIP_CHECK}" == "0" && "${DRY_RUN}" == "0" ]]; then
    ae_log "Running environment preflight (ae/check_env.sh)..."
    bash "${SCRIPT_DIR}/check_env.sh"
  fi

  declare -a DRY_FLAG=()
  [[ "${DRY_RUN}" == "1" ]] && DRY_FLAG=(--dry-run)

  for wl in "${WORKLOADS[@]}"; do
    IFS=',' read -r -a four_gpus_arr <<<"${FOUR_GPU_IDS:-}"
    if [[ "${wl}" == "opencode" && "${SYSTEM_PROFILE}" == "core" && ${#four_gpus_arr[@]} -ge 4 ]]; then
      ae_log "=== Running workload=opencode system=all (4-GPU parallel across ${FOUR_GPU_IDS}) mode=${MODE} ==="
      run_workload_system "opencode" "all" \
        --gpus "${FOUR_GPU_IDS}" --mode "${MODE}" --tag "${TAG}" "${DRY_FLAG[@]}"
      continue
    fi
    read -r -a systems <<<"$(systems_for_workload "${wl}")"
    for sys in "${systems[@]}"; do
      ae_log "=== Running workload=${wl} system=${sys} mode=${MODE} ==="
      run_workload_system "${wl}" "${sys}" \
        --mode "${MODE}" --tag "${TAG}" "${DRY_FLAG[@]}"
    done
  done
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  declare -a PLOT_FLAGS=()
  [[ "${MODE}" == "smoke" ]] && PLOT_FLAGS+=(--include-smoke --measured-only)
  ae_log "Collecting results and generating AE summary tables & plots..."
  MPLCONFIGDIR="${TMPDIR:-/tmp}/ae_mpl" "${SGLANG_PYTHON}" "${SCRIPT_DIR}/collect_and_plot.py" \
    --results-root "${AE_RESULTS_ROOT}" \
    "${PLOT_FLAGS[@]}"
else
  echo "[DRY-RUN] Would run: ${SGLANG_PYTHON} ${SCRIPT_DIR}/collect_and_plot.py --results-root ${AE_RESULTS_ROOT}"
fi
