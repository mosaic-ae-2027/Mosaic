#!/usr/bin/env bash
# =============================================================================
# ae/run_all.sh
# Master ASPLOS '27 Artifact Evaluation orchestrator for Mosaic:
#   1. Environment preflight (ae/check_env.sh)
#   2. Main Experiments (Fig. 8 - Fig. 13): burst & online across A800 / RTX 4090
#   3. Multi-Component Ablation Study (Fig. 15): Search-R1, Deep Research, OpenCode
#   4. Microbenchmarks (Fig. 14a Faiss Hit/Tail, Fig. 14c Initial Budget Sensitivity)
#   5. Unified Table & Figure Generation (ae/collect_and_plot.py -> results/ae/plots/)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/env.sh"

SUITE="all"          # all | main | ablation | microbench | plot
PLATFORM="a800"      # a800 | rtx4090
MODE="smoke"         # smoke | core | burst | online | full
MOCK_TOOLS=1         # Default Docker-free recorded-tool replay for reproducible AE
SMOKE_ALL_SYSTEMS=0     # In --suite all --mode smoke (20-min Kick-the-Tires), run mosaic_only main + faiss smoke by default
TAG="ae-$(date -u +%Y%m%d-%H%M%S)"
SKIP_CHECK=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash ae/run_all.sh [options]

Options:
  --suite <all|main|ablation|microbench|plot>
                                     Evaluation suite to execute (default: all)
  --platform <a800|rtx4090>          Hardware node profile (default: a800)
                                       a800:    4xA800-80GB node (7 main configs + Fig. 14a/14c + Fig. 15)
                                       rtx4090: RTX 4090-24GB node (source ae/env_4090.sh first; 3 main configs)
  --mode <smoke|core|burst|online|full>
                                     Execution preset (default: smoke)
                                       smoke:  Functional verification (~20m on A800; ~10m on RTX 4090)
                                       core:   ~15.5h representative subset covering Claims C1-C6 on A800 (~8.5h on RTX 4090)
                                       burst:  All offline burst throughput, ablation, and sensitivity runs (Fig. 8, 9, 14c, 15)
                                       online: All online arrival-rate latency & hit-rate sweeps (Fig. 10-13)
                                       full:   Complete single-node sweep across every model scale and RPS
  --real-docker                      Disable --mock-tools and execute live Docker containers for OpenCode/SWE
  --mock-tools                       Enable Docker-free causal tool-delay replay (default)
  --smoke-all-systems                   In --mode smoke --suite all, also smoke-test every baseline, ablation, and sensitivity config (~3h)
  --tag <name>                       Shared run tag prefix
  --skip-check                       Skip ae/check_env.sh preflight
  --dry-run                          Print execution commands without launching GPUs
  -h, --help                         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)       SUITE="$2"; shift 2 ;;
    --platform)    PLATFORM="$2"; shift 2 ;;
    --mode)        MODE="$2"; shift 2 ;;
    --mock-tools)      MOCK_TOOLS=1; shift ;;
    --real-docker)     MOCK_TOOLS=0; shift ;;
    --smoke-all-systems)  SMOKE_ALL_SYSTEMS=1; shift ;;
    --tag)             TAG="$2"; shift 2 ;;
    --skip-check)  SKIP_CHECK=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             ae_die "Unknown option: $1" ;;
  esac
done

case "${SUITE}" in
  all|main|ablation|microbench|plot) ;;
  *) ae_die "Unsupported --suite '${SUITE}' (expected: all|main|ablation|microbench|plot)" ;;
esac

case "${PLATFORM}" in
  a800|rtx4090) ;;
  *) ae_die "Unsupported --platform '${PLATFORM}' (expected: a800|rtx4090)" ;;
esac

case "${MODE}" in
  smoke|core|burst|online|full) ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|core|burst|online|full)" ;;
esac

declare -a DRY_FLAG=()
[[ "${DRY_RUN}" == "1" ]] && DRY_FLAG=(--dry-run)
declare -a MOCK_FLAG=(--real-docker)
[[ "${MOCK_TOOLS}" == "1" ]] && MOCK_FLAG=(--mock-tools)

if [[ "${SUITE}" != "plot" && "${SKIP_CHECK}" == "0" && "${DRY_RUN}" == "0" ]]; then
  ae_log "Running AE environment preflight (platform=${PLATFORM})..."
  bash "${SCRIPT_DIR}/check_env.sh" --platform "${PLATFORM}"
fi

# 0. Representative Core Subset (--mode core: ~15.5h on 4xA800, ~8.5h on RTX 4090)
if [[ "${MODE}" == "core" ]]; then
  if [[ "${PLATFORM}" == "rtx4090" ]]; then
    if [[ "${SUITE}" == "all" || "${SUITE}" == "main" ]]; then
      bash "${SCRIPT_DIR}/run_all_main.sh" \
        --workloads search_r1_4090,bfcl_qwen4b --systems core --mode burst --skip-check \
        --tag "${TAG}-burst" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
      for sys in sglang vllm ta hedrarag vectorliterag mosaic; do
        bash "${SCRIPT_DIR}/main_exp/run_search_r1_4090.sh" \
          --system "${sys}" --mode online --rps-list "3" --tag "${TAG}-online" "${DRY_FLAG[@]}"
      done
      for sys in sglang vllm ta mosaic; do
        bash "${SCRIPT_DIR}/main_exp/run_bfcl.sh" \
          --model-preset qwen4b --system "${sys}" --mode online --rps-list "0.3" \
          --gpu "${SINGLE_GPU_ID}" --tag "${TAG}-online" "${DRY_FLAG[@]}"
      done
    fi
  else
    # 1) Main Claims C1-C3 (Fig. 8, 9, 10, 12, 13; Fig. 14b uses online OpenCode telemetry)
    if [[ "${SUITE}" == "all" || "${SUITE}" == "main" ]]; then
      # Burst: Search-R1 70B (~45m) + OpenCode 4-GPU parallel (~4.0h) + BFCL 70B (~2.8h)
      bash "${SCRIPT_DIR}/run_all_main.sh" \
        --workloads search_r1,opencode,bfcl_llama70b --systems core --mode burst --skip-check \
        --tag "${TAG}-burst" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
      # Online high-RPS latency & prefix cache hit rate: Search-R1 RPS=4 (~40m) + BFCL-70B RPS=0.3 (~2.3h)
      for sys in sglang ta vectorliterag mosaic; do
        bash "${SCRIPT_DIR}/main_exp/run_search_r1.sh" \
          --system "${sys}" --mode online --rps-list "4" --gpus "${FOUR_GPU_IDS}" \
          --tag "${TAG}-online" "${DRY_FLAG[@]}"
      done
      for sys in sglang vllm ta mosaic; do
        bash "${SCRIPT_DIR}/main_exp/run_bfcl.sh" \
          --model-preset llama70b --system "${sys}" --mode online --rps-list "0.3" \
          --gpu "${FOUR_GPU_IDS}" --tag "${TAG}-online" "${DRY_FLAG[@]}"
      done
    fi
    # 2) Ablation Claim C6 (Fig. 15: Search-R1 70B all 7 bars ~55m + OpenCode +LA/+GA/+LG parallel across 3 GPUs ~3.5h)
    if [[ "${SUITE}" == "all" || "${SUITE}" == "ablation" ]]; then
      bash "${SCRIPT_DIR}/ablation/run_ablation.sh" \
        --workload search_r1 --variant all_mid --mode burst \
        --gpus "${FOUR_GPU_IDS}" --tag "${TAG}-abl" "${DRY_FLAG[@]}"
      bash "${SCRIPT_DIR}/ablation/run_ablation.sh" \
        --workload opencode --variant la,ga,lg --mode burst \
        --gpus "${FOUR_GPU_IDS}" "${MOCK_FLAG[@]}" --tag "${TAG}-abl" "${DRY_FLAG[@]}"
    fi
    # 3) Microbenchmarks Claims C4 & C5 (Fig. 14a full ~35m + Fig. 14c 4 extreme corners ~45m)
    if [[ "${SUITE}" == "all" || "${SUITE}" == "microbench" ]]; then
      bash "${SCRIPT_DIR}/microbench/run_faiss_hit_tail.sh" \
        --gpu "${SINGLE_GPU_ID}" --mode full --tag "${TAG}-faiss" "${DRY_FLAG[@]}"
      bash "${SCRIPT_DIR}/microbench/run_sensitivity.sh" \
        --workload search_r1 --points "1_cpu 90_cpu 1_gpu 90_gpu" --mode burst \
        --gpus "${FOUR_GPU_IDS}" --tag "${TAG}-sens" "${DRY_FLAG[@]}"
    fi
  fi

  if [[ "${DRY_RUN}" == "0" ]]; then
    ae_log "Generating consolidated AE tables and PDF/PNG plots (overlaying newly measured points onto reference baseline)..."
    MPLCONFIGDIR="${TMPDIR:-/tmp}/ae_mpl" "${SGLANG_PYTHON}" "${SCRIPT_DIR}/collect_and_plot.py" \
      --results-root "${AE_RESULTS_ROOT}"
  else
    echo "[DRY-RUN] Would run: ${SGLANG_PYTHON} ${SCRIPT_DIR}/collect_and_plot.py --results-root ${AE_RESULTS_ROOT}"
  fi
  exit 0
fi

# 1. Main Experiments (Fig. 8 - Fig. 13)
if [[ "${SUITE}" == "all" || "${SUITE}" == "main" ]]; then
  wl_group="a800"
  [[ "${PLATFORM}" == "rtx4090" ]] && wl_group="rtx4090"
  sys_prof="core"
  if [[ "${MODE}" == "smoke" && "${SUITE}" == "all" && "${SMOKE_ALL_SYSTEMS}" == "0" ]]; then
    sys_prof="mosaic_only"
  fi
  if [[ "${MODE}" == "full" ]]; then
    for sub_mode in burst online; do
      bash "${SCRIPT_DIR}/run_all_main.sh" \
        --workloads "${wl_group}" --systems "${sys_prof}" --mode "${sub_mode}" --skip-check \
        --tag "${TAG}-${sub_mode}" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
    done
  else
    bash "${SCRIPT_DIR}/run_all_main.sh" \
      --workloads "${wl_group}" --systems "${sys_prof}" --mode "${MODE}" --skip-check \
      --tag "${TAG}" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
  fi
fi

# 2. Multi-Component Ablation Study (Fig. 15, A800 node)
if [[ "${PLATFORM}" == "a800" && ( "${SUITE}" == "ablation" || ( "${SUITE}" == "all" && ( "${MODE}" != "smoke" || "${SMOKE_ALL_SYSTEMS}" == "1" ) ) ) && "${MODE}" != "online" ]]; then
  abl_mode="burst"
  [[ "${MODE}" == "smoke" ]] && abl_mode="smoke"
  for wl in search_r1 deep_research opencode; do
    if [[ "${wl}" == "opencode" ]]; then
      bash "${SCRIPT_DIR}/ablation/run_ablation.sh" \
        --workload "${wl}" --variant all_mid --mode "${abl_mode}" \
        --gpus "${FOUR_GPU_IDS}" --tag "${TAG}-abl" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
    else
      bash "${SCRIPT_DIR}/ablation/run_ablation.sh" \
        --workload "${wl}" --variant all_mid --mode "${abl_mode}" \
        --gpus "${FOUR_GPU_IDS}" --tag "${TAG}-abl" "${DRY_FLAG[@]}"
    fi
  done
fi

# 3. Microbenchmarks (Fig. 14a & Fig. 14c, A800 node)
if [[ "${PLATFORM}" == "a800" && ( "${SUITE}" == "all" || "${SUITE}" == "microbench" ) && "${MODE}" != "online" ]]; then
  faiss_mode="full"
  sens_mode="burst"
  if [[ "${MODE}" == "smoke" ]]; then
    faiss_mode="smoke"
    sens_mode="smoke"
  fi

  bash "${SCRIPT_DIR}/microbench/run_faiss_hit_tail.sh" \
    --gpu "${SINGLE_GPU_ID}" --mode "${faiss_mode}" \
    --tag "${TAG}-faiss" "${DRY_FLAG[@]}"

  if [[ "${SUITE}" == "microbench" || "${MODE}" != "smoke" || "${SMOKE_ALL_SYSTEMS}" == "1" ]]; then
    bash "${SCRIPT_DIR}/microbench/run_sensitivity.sh" \
      --workload search_r1 --mode "${sens_mode}" \
      --gpus "${FOUR_GPU_IDS}" --tag "${TAG}-sens" "${DRY_FLAG[@]}"

    bash "${SCRIPT_DIR}/microbench/run_sensitivity.sh" \
      --workload opencode --mode "${sens_mode}" \
      --gpu "${SINGLE_GPU_ID}" --tag "${TAG}-sens" "${MOCK_FLAG[@]}" "${DRY_FLAG[@]}"
  fi
fi

# 4. Aggregate & Plot All Figures
if [[ "${DRY_RUN}" == "0" ]]; then
  declare -a PLOT_FLAGS=()
  [[ "${MODE}" == "smoke" ]] && PLOT_FLAGS+=(--include-smoke --measured-only)
  ae_log "Generating consolidated AE tables and PDF/PNG plots..."
  MPLCONFIGDIR="${TMPDIR:-/tmp}/ae_mpl" "${SGLANG_PYTHON}" "${SCRIPT_DIR}/collect_and_plot.py" \
    --results-root "${AE_RESULTS_ROOT}" "${PLOT_FLAGS[@]}"
else
  echo "[DRY-RUN] Would run: ${SGLANG_PYTHON} ${SCRIPT_DIR}/collect_and_plot.py --results-root ${AE_RESULTS_ROOT}"
fi
