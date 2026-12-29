#!/usr/bin/env bash
# =============================================================================
# ae/microbench/run_sensitivity.sh
# Unified AE runner for Paper Fig. 14c (Initial Budget Sensitivity, RPS = inf):
#   - search_r1 (4xA800): 8 initial partitions:
#       {1% (0.3125 GiB), 20% (4.0625 GiB), 45% (8.9375 GiB), 90% (16.9375 GiB)}
#       x {GPU embedder (1120543744 B), CPU embedder (0 B)}
#   - opencode  (1xA800): 5 initial Main:Subagent ratios (45 GiB total pool):
#       1:8 (5:40), 1:2 (15:30), 1:1 (22.5:22.5), 2:1 (30:15), 8:1 (40:5)
# Verifies that throughput across all initial splits varies within +-5%.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

WORKLOAD=""          # search_r1 | opencode
MODE="burst"         # smoke | burst
GPU_IDS=""
POINTS_OVERRIDE=""
MOCK_TOOLS=1
MOCK_TOOL_DELAY_S="${OPENCODE_MOCK_TOOL_DELAY_S:-0.2}"
DRY_RUN=0
RUN_TAG="sens-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/microbench/run_sensitivity.sh --workload <search_r1|opencode> [options]

Options:
  --workload <name>      search_r1 (4xA800) | opencode (1xA800)
  --points "<p1 p2...>"  Optional subset of points:
                           search_r1 default: "1_gpu 20_gpu 45_gpu 90_gpu 1_cpu 20_cpu 45_cpu 90_cpu"
                           opencode default:  "5:40 15:30 30:15 40:5" (22.5:22.5 reuses main_exp burst; include 22.5:22.5 to re-run)
  --mode <smoke|burst>   Preset scale (default: burst)
  --gpus <ids>           Physical GPU ID(s) (default: 0,1,2,3 for search_r1; 0 for opencode)
  --mock-tools           Enable Docker-free causal tool-sleep replay for OpenCode (default)
  --real-docker          Disable --mock-tools and execute live SWE-bench Docker containers
  --tag <name>           Output tag under AE_RESULTS_ROOT/microbench/sensitivity/<workload>
  --dry-run              Print resolved byte/GiB configurations without launching
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workload)    WORKLOAD="$2"; shift 2 ;;
    --points)      POINTS_OVERRIDE="$2"; shift 2 ;;
    --mode)        MODE="$2"; shift 2 ;;
    --gpus|--gpu)  GPU_IDS="$2"; shift 2 ;;
    --mock-tools)  MOCK_TOOLS=1; shift ;;
    --real-docker) MOCK_TOOLS=0; shift ;;
    --tag)         RUN_TAG="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             ae_die "Unknown option: $1" ;;
  esac
done

case "${MODE}" in
  smoke|burst) ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst)" ;;
esac

case "${WORKLOAD}" in
  search_r1)
    GPU_IDS="${GPU_IDS:-${FOUR_GPU_IDS}}"
    POINTS_STR="${POINTS_OVERRIDE:-1_gpu 20_gpu 45_gpu 90_gpu 1_cpu 20_cpu 45_cpu 90_cpu}"
    ;;
  opencode)
    GPU_IDS="${GPU_IDS:-${SINGLE_GPU_ID}}"
    POINTS_STR="${POINTS_OVERRIDE:-5:40 15:30 30:15 40:5}"
    ;;
  *)
    ae_die "Specify --workload <search_r1|opencode>"
    ;;
esac

read -r -a POINTS <<<"${POINTS_STR}"

if [[ "${WORKLOAD}" == "search_r1" ]]; then
  num_req=500; conc=500
  if [[ "${MODE}" == "smoke" ]]; then
    num_req=8; conc=8
  fi
  for pt in "${POINTS[@]}"; do
    case "${pt}" in
      1_gpu)  ivf_bytes=335544320;   emb_bytes=1120543744 ;;  # 0.3125 GiB (5x64MiB), GPU emb
      20_gpu) ivf_bytes=4362076160;  emb_bytes=1120543744 ;;  # 4.0625 GiB (65x64MiB), GPU emb
      45_gpu) ivf_bytes=9596567552;  emb_bytes=1120543744 ;;  # 8.9375 GiB (143x64MiB), GPU emb
      90_gpu) ivf_bytes=18186502144; emb_bytes=1120543744 ;;  # 16.9375 GiB (271x64MiB), GPU emb
      1_cpu)  ivf_bytes=335544320;   emb_bytes=0 ;;           # 0.3125 GiB, CPU emb
      20_cpu) ivf_bytes=4362076160;  emb_bytes=0 ;;           # 4.0625 GiB, CPU emb
      45_cpu) ivf_bytes=9596567552;  emb_bytes=0 ;;           # 8.9375 GiB, CPU emb
      90_cpu) ivf_bytes=18186502144; emb_bytes=0 ;;           # 16.9375 GiB, CPU emb
      *) ae_die "Unknown search_r1 sensitivity point '${pt}'" ;;
    esac
    out_dir="${AE_RESULTS_ROOT}/microbench/sensitivity/search_r1/${RUN_TAG}-${pt}-${MODE}"
    ae_log "[Fig. 14c] Search-R1 point=${pt} INDEX_INITIAL_BUDGET_BYTES=${ivf_bytes} EMBEDDER_INITIAL_BUDGET_BYTES=${emb_bytes} -> ${out_dir}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[DRY-RUN] Search-R1 ${pt}: ivf=${ivf_bytes} emb=${emb_bytes} tasks=${num_req} gpus=${GPU_IDS}"
      continue
    fi
    ae_require_path "Retrieval weight profile snapshot" "${RETRIEVAL_PROFILE_SEED_DIR}/snapshot.json"
    ae_require_free_port 18000
    ae_require_free_port 18033
    mkdir -p "${out_dir}"
    env \
      EXPERIMENT_MODE=FULL WORKLOAD=search-r1 \
      GPU_IDS="${GPU_IDS}" TP_SIZE=4 \
      MODEL_PATH="${LLAMA70B_MODEL}" \
      EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
      INDEX_PATH="${WIKI_INDEX_PATH}" CORPUS_PATH="${WIKI_CORPUS_PATH}" \
      CONTEXT_LENGTH=32768 MEM_FRACTION_STATIC=0.90 \
      POOL_BUDGET_BYTES=39728447488 \
      INDEX_INITIAL_BUDGET_BYTES="${ivf_bytes}" \
      INDEX_START_POOL="${ivf_bytes}" \
      EMBEDDER_INITIAL_BUDGET_BYTES="${emb_bytes}" \
      NPROBE=512 RETRIEVAL_CONCURRENCY=16 \
      NUM_REQUESTS="${num_req}" CONCURRENCY="${conc}" RPS=-1 \
      SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
      PROFILE_NAMESPACE=retrieval-profile-v1 \
      PROFILE_SEED_DIR="${RETRIEVAL_PROFILE_SEED_DIR}" \
      RUN_ID="${RUN_TAG}-sr1-${pt}-${MODE}" \
      RUN_DIR="${out_dir}/rps-inf" \
      bash "${REPO_DIR}/scripts/run_retrieval_ours_online_gmm.sh"
  done
  exit 0
fi

# OpenCode initial Main:Subagent budget ratio sensitivity (1xA800, 45 GiB pool)
limit_val=""
workers_val="100"
if [[ "${MODE}" == "smoke" ]]; then
  limit_val="4"
  workers_val="4"
fi

for pair in "${POINTS[@]}"; do
  IFS=: read -r p_gib c_gib extra <<<"${pair}"
  [[ -n "${p_gib}" && -n "${c_gib}" && -z "${extra:-}" ]] || ae_die "Invalid OpenCode pair '${pair}' (expected PARENT_GIB:CHILD_GIB)"
  pair_tag="p${p_gib//./p}-c${c_gib//./p}"
  out_dir="${AE_RESULTS_ROOT}/microbench/sensitivity/opencode/${RUN_TAG}-${pair_tag}-${MODE}"
  ae_log "[Fig. 14c] OpenCode initial split Main=${p_gib} GiB : Sub=${c_gib} GiB -> ${out_dir}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY-RUN] OpenCode ${pair}: OURS_PARENT_INITIAL_GIB=${p_gib} OURS_CHILD_INITIAL_GIB=${c_gib} gpu=${GPU_IDS} mock=${MOCK_TOOLS}"
    continue
  fi
  ae_require_path "OpenCode parent recovery profile" "${OPENCODE_PARENT_RECOVERY_PROFILE}"
  ae_require_path "OpenCode child recovery profile" "${OPENCODE_CHILD_RECOVERY_PROFILE}"
  ae_require_free_port 8000
  ae_require_free_port 8001
  mkdir -p "${out_dir}"
  env -u OURS_POOL_GIB \
    EXPERIMENT_MODE=FULL \
    USE_HICACHE=0 \
    OURS_PARENT_INITIAL_GIB="${p_gib}" \
    OURS_CHILD_INITIAL_GIB="${c_gib}" \
    RUN_UNLIMITED=1 \
    TASK_RPS_LIST="" \
    WORKERS="${workers_val}" \
    WORKLOAD_LIMIT="${limit_val}" \
    WORKLOAD_MODE=replay \
    PARENT_MODEL="${QWEN3_8B_MODEL}" \
    CHILD_MODEL="${QWEN3_4B_MODEL}" \
    REPLAY_TRACE="${OPENCODE_REPLAY_TRACE}" \
    RECOVERY_CALIBRATION_PARENT="${OPENCODE_PARENT_RECOVERY_PROFILE}" \
    RECOVERY_CALIBRATION_CHILD="${OPENCODE_CHILD_RECOVERY_PROFILE}" \
    GPU_ID="${GPU_IDS}" \
    OPENCODE_MOCK_TOOLS="${MOCK_TOOLS}" \
    OPENCODE_MOCK_TOOL_DELAY_S="${MOCK_TOOL_DELAY_S}" \
    WORKLOAD_OUTPUT_ROOT="${out_dir}/workload" \
    SWEEP_ID="${RUN_TAG}-${pair_tag}-${MODE}" \
    SWEEP_ROOT="${out_dir}" \
    bash "${REPO_DIR}/scripts/run_multiple_ours_online_gmm.sh"
done
