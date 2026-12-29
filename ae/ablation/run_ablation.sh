#!/usr/bin/env bash
# =============================================================================
# ae/ablation/run_ablation.sh
# Unified AE runner for Paper Fig. 15 (Ablation Study of AMS, LMM, GMM) across
# the three multi-component workloads under burst submission (RPS = inf):
#   - search_r1     (Llama-3.3-70B TP4 + 80GB IVF + Embedder, 4xA800, 500 tasks)
#   - deep_research (Llama-3.3-70B TP4 + 80GB IVF + Embedder, 4xA800, 41 tasks)
#   - opencode      (Qwen3-8B + Qwen3-4B, 1xA800, 100 tasks)
#
# Paper Fig. 15 bar -> Code switch (scripts/ablation_mode.sh):
#   naive  : Vanilla static SGLang baseline (no LMM, no GMM, no AMS, no HiCache)
#   l      : +L   (LMM only)          -> EXPERIMENT_MODE=NO_AMS_NO_GMM
#   la     : +LA  (LMM + AMS)         -> EXPERIMENT_MODE=NO_GMM
#   g      : +G   (GMM only)          -> EXPERIMENT_MODE=NO_AMS_NO_CMM
#   ga     : +GA  (GMM + AMS)         -> EXPERIMENT_MODE=NO_CMM
#   lg     : +LG  (LMM + GMM, no AMS) -> EXPERIMENT_MODE=NO_AMS
#   full   : Full (LMM + GMM + AMS)   -> EXPERIMENT_MODE=FULL
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"
# shellcheck source=scripts/ablation_mode.sh
source "${REPO_DIR}/scripts/ablation_mode.sh"

RETRIEVAL_NO_CMM_PROFILE_SEED_DIR="${RETRIEVAL_NO_CMM_PROFILE_SEED_DIR:-${REPO_DIR}/ae/calibration/retrieval_4a800_no_cmm_profile_snapshot}"

WORKLOAD=""          # search_r1 | deep_research | opencode
VARIANT="all_mid"    # naive | l | la | g | ga | lg | full | all_mid | all
MODE="burst"         # smoke | burst
GPU_IDS=""
MOCK_TOOLS=1
MOCK_TOOL_DELAY_S="${OPENCODE_MOCK_TOOL_DELAY_S:-0.2}"
DRY_RUN=0
RUN_TAG="ablation-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/ablation/run_ablation.sh --workload <search_r1|deep_research|opencode> [options]

Options:
  --workload <name>      Multi-component workload: search_r1 | deep_research | opencode
  --variant <v>          Ablation bar(s) to run (default: all_mid):
                           naive   : Vanilla SGLang static baseline
                           l       : +L   (EXPERIMENT_MODE=NO_AMS_NO_GMM)
                           la      : +LA  (EXPERIMENT_MODE=NO_GMM)
                           g       : +G   (EXPERIMENT_MODE=NO_AMS_NO_CMM)
                           ga      : +GA  (EXPERIMENT_MODE=NO_CMM)
                           lg      : +LG  (EXPERIMENT_MODE=NO_AMS)
                           full    : Full (EXPERIMENT_MODE=FULL)
                           all_mid : l la g ga lg (reuses main_exp naive & full)
                           all     : naive l la g ga lg full
                           csv     : comma-separated subset, e.g. la,ga,lg
  --mode <smoke|burst>   Preset scale (default: burst; smoke runs 4-8 tasks)
  --gpus <ids>           Physical GPU ID(s) (default: 0,1,2,3 for retrieval; 0 for opencode)
  --mock-tools           Enable Docker-free causal tool-sleep replay for OpenCode (default)
  --real-docker          Disable --mock-tools and execute live SWE-bench Docker containers
  --tag <name>           Output tag under AE_RESULTS_ROOT/ablation/<workload>
  --dry-run              Print resolved switches and commands without launching
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workload)  WORKLOAD="$2"; shift 2 ;;
    --variant)   VARIANT="$2"; shift 2 ;;
    --mode)      MODE="$2"; shift 2 ;;
    --gpus|--gpu) GPU_IDS="$2"; shift 2 ;;
    --mock-tools) MOCK_TOOLS=1; shift ;;
    --real-docker) MOCK_TOOLS=0; shift ;;
    --tag)       RUN_TAG="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           ae_die "Unknown option: $1" ;;
  esac
done

case "${WORKLOAD}" in
  search_r1|deep_research)
    GPU_IDS="${GPU_IDS:-${FOUR_GPU_IDS}}"
    ;;
  opencode)
    GPU_IDS="${GPU_IDS:-${SINGLE_GPU_ID}}"
    ;;
  *)
    ae_die "Specify --workload <search_r1|deep_research|opencode>"
    ;;
esac

case "${MODE}" in
  smoke|burst) ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst)" ;;
esac

declare -a VARIANTS=()
case "${VARIANT}" in
  naive|l|la|g|ga|lg|full) VARIANTS=("${VARIANT}") ;;
  all_mid)                 VARIANTS=(l la g ga lg) ;;
  all)                     VARIANTS=(naive l la g ga lg full) ;;
  *,*)
    IFS=',' read -r -a VARIANTS <<<"${VARIANT}"
    for _v in "${VARIANTS[@]}"; do
      case "${_v}" in naive|l|la|g|ga|lg|full) ;; *) ae_die "Unsupported variant '${_v}' in '${VARIANT}'" ;; esac
    done
    ;;
  *) ae_die "Unsupported --variant '${VARIANT}'" ;;
esac

variant_to_experiment_mode() {
  case "$1" in
    l)    echo "NO_AMS_NO_GMM" ;;
    la)   echo "NO_GMM" ;;
    g)    echo "NO_AMS_NO_CMM" ;;
    ga)   echo "NO_CMM" ;;
    lg)   echo "NO_AMS" ;;
    full) echo "FULL" ;;
    *)    ae_die "No EXPERIMENT_MODE for variant '$1'" ;;
  esac
}

run_one_variant() {
  local v="$1"
  local out_dir="${AE_RESULTS_ROOT}/ablation/${WORKLOAD}/${RUN_TAG}-${v}-${MODE}"

  if [[ "${v}" == "naive" ]]; then
    ae_log "[Ablation] ${WORKLOAD} variant=naive (vanilla static SGLang, no HiCache)"
    local -a cmd=(bash "${AE_DIR}/main_exp/run_${WORKLOAD}.sh" --system sglang --mode "${MODE}" --tag "${RUN_TAG}-naive")
    if [[ "${WORKLOAD}" == "opencode" ]]; then
      cmd+=(--gpu "${GPU_IDS}")
      [[ "${MOCK_TOOLS}" == "1" ]] && cmd+=(--mock-tools)
    else
      cmd+=(--gpus "${GPU_IDS}")
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[DRY-RUN] ${cmd[*]} -> ${out_dir}"
      return 0
    fi
    local stage_root="${out_dir}/.naive_stage"
    mkdir -p "${out_dir}"
    AE_RESULTS_ROOT="${stage_root}" "${cmd[@]}"
    local staged_run="${stage_root}/main_exp/${WORKLOAD}/${RUN_TAG}-naive-sglang-${MODE}"
    if [[ -d "${staged_run}" ]]; then
      cp -a "${staged_run}/." "${out_dir}/"
      rm -rf "${stage_root}"
    fi
    return 0
  fi

  local exp_mode
  exp_mode="$(variant_to_experiment_mode "${v}")"
  resolve_ablation_mode "${exp_mode}"

  ae_log "[Ablation] ${WORKLOAD} variant=+${v^^} -> EXPERIMENT_MODE=${exp_mode} (AMS=${ABLATION_AMS_ENABLE}, GMM=${ABLATION_GMM_ACTUATION}, LMM=${ABLATION_CMM_ENABLE}) -> ${out_dir}"

  if [[ "${WORKLOAD}" == "opencode" ]]; then
    local limit_val="" workers_val="100"
    # Controlled 1:1 (22.5:22.5 GiB) initial split across all ablation arms (+L, +LA, +G, +GA, +LG, Full)
    local p_init="22.5" c_init="22.5"
    if [[ "${MODE}" == "smoke" ]]; then
      limit_val="4"
      workers_val="4"
    fi
    local single_gpu="${GPU_IDS%%,*}"
    local p_port="${PARENT_PORT:-$((8000 + single_gpu * 100))}"
    local c_port="${CHILD_PORT:-$((p_port + 1))}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[DRY-RUN] OpenCode EXPERIMENT_MODE=${exp_mode} MIN_COMPONENT_BUDGET_GIB=8 P=${p_init} C=${c_init} USE_HICACHE=0 GPU_ID=${single_gpu} PORTS=${p_port}/${c_port} MOCK_TOOLS=${MOCK_TOOLS} -> ${out_dir}"
      return 0
    fi
    ae_require_path "OpenCode parent recovery profile" "${OPENCODE_PARENT_RECOVERY_PROFILE}"
    ae_require_path "OpenCode child recovery profile" "${OPENCODE_CHILD_RECOVERY_PROFILE}"
    ae_require_free_port "${p_port}"
    ae_require_free_port "${c_port}"
    mkdir -p "${out_dir}"
    env \
      PARENT_PORT="${p_port}" CHILD_PORT="${c_port}" \
      EXPERIMENT_MODE="${exp_mode}" \
      MIN_COMPONENT_BUDGET_GIB="${MIN_COMPONENT_BUDGET_GIB:-8}" \
      OURS_PARENT_INITIAL_GIB="${p_init}" \
      OURS_CHILD_INITIAL_GIB="${c_init}" \
      USE_HICACHE=0 \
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
      GPU_ID="${single_gpu}" \
      OPENCODE_MOCK_TOOLS="${MOCK_TOOLS}" \
      OPENCODE_MOCK_TOOL_DELAY_S="${MOCK_TOOL_DELAY_S}" \
      WORKLOAD_OUTPUT_ROOT="${out_dir}/workload" \
      SWEEP_ID="${RUN_TAG}-${v}-${MODE}" \
      SWEEP_ROOT="${out_dir}" \
      bash "${REPO_DIR}/scripts/run_multiple_ours_online_gmm.sh"
    return 0
  fi

  # Retrieval multi-component workloads: search_r1 | deep_research
  local profile_ns profile_seed
  if [[ "${ABLATION_CMM_ENABLE}" == "0" ]]; then
    profile_ns="retrieval-profile-v2-strict-no-lmm"
    profile_seed="${RETRIEVAL_NO_CMM_PROFILE_SEED_DIR}"
  else
    profile_ns="retrieval-profile-v1"
    profile_seed="${RETRIEVAL_PROFILE_SEED_DIR}"
  fi
  ae_require_path "Ablation profile snapshot (${profile_ns})" "${profile_seed}/snapshot.json"

  local index_initial_bytes="9596567552"
  if [[ "${ABLATION_GMM_ACTUATION}" == "0" ]]; then
    index_initial_bytes="$("${FAISS_PYTHON}" - "${profile_seed}" <<'PY'
import json, sys
from pathlib import Path
matches = [
    int(json.loads(p.read_text())["budget_domain"]["maximum_bytes"])
    for p in Path(sys.argv[1]).glob("*.service-profile.json")
    if json.loads(p.read_text()).get("component_instance_id") == "vector-index"
]
if len(matches) != 1:
    raise SystemExit(f"expected 1 vector-index profile, got {len(matches)}")
print(matches[0])
PY
)"
  fi

  local retr_workload num_req conc ctx_len
  if [[ "${WORKLOAD}" == "search_r1" ]]; then
    retr_workload="search-r1"
    ctx_len="32768"
    if [[ "${MODE}" == "smoke" ]]; then
      num_req=8; conc=8
    else
      num_req=500; conc=500
    fi
  else
    retr_workload="browsecomp-plus"
    ctx_len="131072"
    if [[ "${MODE}" == "smoke" ]]; then
      num_req=4; conc=4
    else
      num_req=41; conc=41
    fi
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY-RUN] ${WORKLOAD} (${retr_workload}) EXPERIMENT_MODE=${exp_mode} PROFILE_NAMESPACE=${profile_ns} INDEX_INITIAL_BUDGET_BYTES=${index_initial_bytes} NUM_REQUESTS=${num_req} -> ${out_dir}/rps-inf"
    return 0
  fi

  ae_require_free_port 18000
  ae_require_free_port 18033
  mkdir -p "${out_dir}"
  env \
    EXPERIMENT_MODE="${exp_mode}" \
    WORKLOAD="${retr_workload}" \
    GPU_IDS="${GPU_IDS}" TP_SIZE=4 \
    MODEL_PATH="${LLAMA70B_MODEL}" \
    EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL}" \
    INDEX_PATH="${WIKI_INDEX_PATH}" \
    CORPUS_PATH="${WIKI_CORPUS_PATH}" \
    CONTEXT_LENGTH="${ctx_len}" MEM_FRACTION_STATIC=0.90 \
    POOL_BUDGET_BYTES=39728447488 \
    EMBEDDER_INITIAL_BUDGET_BYTES=1120543744 \
    INDEX_INITIAL_BUDGET_BYTES="${index_initial_bytes}" \
    INDEX_START_POOL=10GB \
    NPROBE=512 RETRIEVAL_CONCURRENCY=16 \
    NUM_REQUESTS="${num_req}" CONCURRENCY="${conc}" RPS=-1 \
    SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS}" \
    BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS}" \
    BROWSECOMP_MAX_TURNS=0 BROWSECOMP_REQUEST_TIMEOUT_SECONDS=7200 \
    CONTROL_TIMEOUT_SECONDS=43200 \
    PROFILE_NAMESPACE="${profile_ns}" \
    PROFILE_SEED_DIR="${profile_seed}" \
    RUN_ID="${RUN_TAG}-${WORKLOAD}-${v}-${MODE}" \
    RUN_DIR="${out_dir}/rps-inf" \
    bash "${REPO_DIR}/scripts/run_retrieval_ours_online_gmm.sh"
}

IFS=',' read -r -a ABL_GPU_ARR <<<"${GPU_IDS}"
if [[ "${WORKLOAD}" == "opencode" ]] && (( ${#VARIANTS[@]} > 1 && ${#ABL_GPU_ARR[@]} > 1 )); then
  ae_log "[Ablation] OpenCode multi-GPU parallel mode across GPUs (${GPU_IDS}) for variants (${VARIANTS[*]})"
  declare -a fwd_abl=(--workload opencode --mode "${MODE}" --tag "${RUN_TAG}")
  if [[ "${MOCK_TOOLS}" == "1" ]]; then fwd_abl+=(--mock-tools); else fwd_abl+=(--real-docker); fi
  [[ "${DRY_RUN}" == "1" ]] && fwd_abl+=(--dry-run)
  num_v=${#VARIANTS[@]}
  num_g=${#ABL_GPU_ARR[@]}
  idx=0
  while (( idx < num_v )); do
    if [[ "${DRY_RUN}" == "1" ]]; then
      for (( g=0; g<num_g && idx+g<num_v; g++ )); do
        bash "${BASH_SOURCE[0]}" --variant "${VARIANTS[$((idx+g))]}" --gpu "${ABL_GPU_ARR[$g]}" "${fwd_abl[@]}"
      done
    else
      log_dir="${AE_RESULTS_ROOT}/ablation/opencode"
      mkdir -p "${log_dir}"
      declare -a wave_pids=()
      declare -a wave_vars=()
      for (( g=0; g<num_g && idx+g<num_v; g++ )); do
        sub_v="${VARIANTS[$((idx+g))]}"
        sub_g="${ABL_GPU_ARR[$g]}"
        sub_p=$((8000 + sub_g * 100))
        sub_c=$((sub_p + 1))
        drv_log="${log_dir}/${RUN_TAG}-${sub_v}-${MODE}.driver.log"
        ae_log "  [Parallel launch] variant=+${sub_v^^} gpu=${sub_g} ports=${sub_p}/${sub_c} log=${drv_log}"
        PARENT_PORT="${sub_p}" CHILD_PORT="${sub_c}" \
          bash "${BASH_SOURCE[0]}" --variant "${sub_v}" --gpu "${sub_g}" "${fwd_abl[@]}" \
          >"${drv_log}" 2>&1 &
        wave_pids+=("$!")
        wave_vars+=("${sub_v}")
      done
      wave_rc=0
      for (( k=0; k<${#wave_pids[@]}; k++ )); do
        if wait "${wave_pids[$k]}"; then
          ae_log "  [Parallel done] variant=+${wave_vars[$k]^^} (OK)"
        else
          rc=$?
          ae_log "  [Parallel WARN] variant=+${wave_vars[$k]^^} exited ${rc} (see ${log_dir}/${RUN_TAG}-${wave_vars[$k]}-${MODE}.driver.log)"
          wave_rc="${rc}"
        fi
      done
      (( wave_rc == 0 )) || ae_log "[Ablation] Wave completed with non-zero status ${wave_rc}; continuing"
    fi
    idx=$((idx + num_g))
  done
else
  for v in "${VARIANTS[@]}"; do
    run_one_variant "${v}"
  done
fi

ae_log "[Ablation] Finished ${WORKLOAD} variants=(${VARIANTS[*]}) mode=${MODE}"
