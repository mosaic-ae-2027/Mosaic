#!/usr/bin/env bash
# =============================================================================
# ae/main_exp/run_opencode.sh
# Unified AE runner for Multi-Component OpenCode (Qwen3-8B + Qwen3-4B, 1xA800).
# Corresponds to Paper Fig. 8 (OpenCode), Fig. 11, and Fig. 14b.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

SYSTEM="mosaic"        # mosaic | sglang | ta | prism | all
MODE="burst"        # smoke | burst | online | full
GPU_ID="${SINGLE_GPU_ID}"
PARALLEL_GPUS=""
PARENT_PORT_ENV="${PARENT_PORT:-}"
CHILD_PORT_ENV="${CHILD_PORT:-}"
TA_PARENT_PORT_ENV="${TA_PARENT_PORT:-}"
TA_CHILD_PORT_ENV="${TA_CHILD_PORT:-}"
ARBITER_PORT_ENV="${ARBITER_PORT:-}"
WORKERS=""
WORKLOAD_LIMIT=""
RPS_LIST_OVERRIDE=""
RUN_UNLIMITED_OVERRIDE=""
MOCK_TOOLS=1
MOCK_TOOL_DELAY_S="${OPENCODE_MOCK_TOOL_DELAY_S:-0.2}"
export OPENCODE_DONE_PROBE_INTERVAL="${OPENCODE_DONE_PROBE_INTERVAL:-10}"
export OPENCODE_DONE_PROBE_TIMEOUT="${OPENCODE_DONE_PROBE_TIMEOUT:-300}"
export OPENCODE_JSC_MAX_HEAP_BYTES="${OPENCODE_JSC_MAX_HEAP_BYTES:-536870912}"
export OPENCODE_JSC_LARGE_HEAP_BYTES="${OPENCODE_JSC_LARGE_HEAP_BYTES:-268435456}"
DRY_RUN=0
RUN_TAG="opencode-$(date -u +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: bash ae/main_exp/run_opencode.sh [options]

Options:
  --system <mosaic|sglang|ta|prism|all>
                                   Target system to run (default: mosaic; 'all' runs all 4 systems
                                     concurrently across 4 GPUs when --gpus a,b,c,d is available)
  --mode <smoke|burst|online|full> Preset workload mode (default: burst)
                                     smoke:  4 tasks, unlimited RPS
                                     burst:  100 tasks, unlimited RPS (Fig. 8)
                                     online: 100 tasks, RPS 0.008 0.016 0.024 (Fig. 11)
                                     full:   100 tasks, unlimited + 0.004..0.024
  --gpu <id>                       Physical GPU ID for single-system run (default: SINGLE_GPU_ID=0)
  --gpus <id0,id1,id2,id3>         4 GPU IDs for '--system all' parallel execution (default: FOUR_GPU_IDS)
  --rps-list "<r1 r2 ...>"         Override finite RPS list
  --workers <N>                    Override worker concurrency
  --limit <N>                      Override task count limit
  --mock-tools                     Docker-free mode (default): causal sleep-replay client
  --real-docker                    Execute live SWE-bench Docker containers instead of --mock-tools
  --mock-tool-delay <sec>          Inter-turn sleep delay in --mock-tools mode (default: 0.2)
  --tag <name>                     Output tag under AE_RESULTS_ROOT/main_exp/opencode
  --dry-run                        Print resolved config and commands without launching
  -h, --help                       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system)      SYSTEM="$2"; shift 2 ;;
    --mode)     MODE="$2"; shift 2 ;;
    --gpu)      GPU_ID="$2"; shift 2 ;;
    --gpus)     PARALLEL_GPUS="$2"; shift 2 ;;
    --rps-list) RPS_LIST_OVERRIDE="$2"; shift 2 ;;
    --workers)  WORKERS="$2"; shift 2 ;;
    --limit|--num-requests) WORKLOAD_LIMIT="$2"; shift 2 ;;
    --mock-tools)      MOCK_TOOLS=1; shift ;;
    --real-docker)     MOCK_TOOLS=0; shift ;;
    --mock-tool-delay) MOCK_TOOL_DELAY_S="$2"; shift 2 ;;
    --tag)             RUN_TAG="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          ae_die "Unknown option: $1" ;;
  esac
done

case "${SYSTEM}" in
  mosaic|sglang|ta|prism|all) ;;
  *) ae_die "Unsupported --system '${SYSTEM}' (expected: mosaic|sglang|ta|prism|all)" ;;
esac

# Handle '--system all' (4-GPU parallel execution across mosaic, sglang, ta, prism)
if [[ "${SYSTEM}" == "all" ]]; then
  PARALLEL_GPUS="${PARALLEL_GPUS:-${FOUR_GPU_IDS:-}}"
  IFS=',' read -r -a gpu_arr <<<"${PARALLEL_GPUS}"
  declare -a fwd_args=(--mode "${MODE}" --tag "${RUN_TAG}")
  [[ -n "${RPS_LIST_OVERRIDE}" ]] && fwd_args+=(--rps-list "${RPS_LIST_OVERRIDE}")
  [[ -n "${WORKERS}" ]] && fwd_args+=(--workers "${WORKERS}")
  [[ -n "${WORKLOAD_LIMIT}" ]] && fwd_args+=(--limit "${WORKLOAD_LIMIT}")
  if [[ "${MOCK_TOOLS}" == "1" ]]; then
    fwd_args+=(--mock-tools --mock-tool-delay "${MOCK_TOOL_DELAY_S}")
  else
    fwd_args+=(--real-docker)
  fi
  [[ "${DRY_RUN}" == "1" ]] && fwd_args+=(--dry-run)

  all_systems=(mosaic sglang ta prism)
  if (( ${#gpu_arr[@]} >= 4 )); then
    ae_log "OpenCode 4-GPU parallel mode: mosaic->GPU${gpu_arr[0]}, sglang->GPU${gpu_arr[1]}, ta->GPU${gpu_arr[2]}, prism->GPU${gpu_arr[3]}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      for i in 0 1 2 3; do
        bash "${BASH_SOURCE[0]}" --system "${all_systems[$i]}" --gpu "${gpu_arr[$i]}" "${fwd_args[@]}"
      done
      exit 0
    fi
    log_dir="${AE_RESULTS_ROOT}/main_exp/opencode"
    mkdir -p "${log_dir}"
    declare -a child_pids=()
    cleanup_parallel() {
      local rc=$?
      trap - INT TERM
      for pid in "${child_pids[@]}"; do
        kill -TERM "${pid}" 2>/dev/null || true
      done
      wait 2>/dev/null || true
      exit "${rc}"
    }
    trap cleanup_parallel INT TERM
    for i in 0 1 2 3; do
      sub_sys="${all_systems[$i]}"
      sub_gpu="${gpu_arr[$i]}"
      drv_log="${log_dir}/${RUN_TAG}-${sub_sys}-${MODE}.driver.log"
      ae_log "  [Parallel launch] system=${sub_sys} gpu=${sub_gpu} log=${drv_log}"
      env -u PARENT_PORT -u CHILD_PORT -u TA_PARENT_PORT -u TA_CHILD_PORT -u ARBITER_PORT \
        bash "${BASH_SOURCE[0]}" --system "${sub_sys}" --gpu "${sub_gpu}" "${fwd_args[@]}" \
        >"${drv_log}" 2>&1 &
      child_pids+=("$!")
    done
    fail_rc=0
    for i in 0 1 2 3; do
      if wait "${child_pids[$i]}"; then
        ae_log "  [Parallel done] system=${all_systems[$i]} gpu=${gpu_arr[$i]} (OK)"
      else
        rc=$?
        ae_log "  [Parallel FAIL] system=${all_systems[$i]} gpu=${gpu_arr[$i]} (exit=${rc}; see ${log_dir}/${RUN_TAG}-${all_systems[$i]}-${MODE}.driver.log)"
        fail_rc="${rc}"
      fi
    done
    trap - INT TERM
    exit "${fail_rc}"
  else
    ae_log "Fewer than 4 GPUs in '${PARALLEL_GPUS}'; running OpenCode systems sequentially on GPU ${GPU_ID}"
    for sub_sys in "${all_systems[@]}"; do
      bash "${BASH_SOURCE[0]}" --system "${sub_sys}" --gpu "${GPU_ID}" "${fwd_args[@]}"
    done
    exit 0
  fi
fi

# Auto-offset baseline ports by GPU_ID so concurrent GPUs never collide with GPU 0 (8000/8001)
if [[ "${SYSTEM}" == "mosaic" ]]; then
  default_base_port=8000
elif [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  default_base_port=$((8000 + GPU_ID * 100))
else
  default_base_port=8000
fi
PARENT_PORT="${PARENT_PORT_ENV:-${default_base_port}}"
CHILD_PORT="${CHILD_PORT_ENV:-$((PARENT_PORT + 1))}"
TA_PARENT_PORT="${TA_PARENT_PORT_ENV:-$((PARENT_PORT + 10))}"
TA_CHILD_PORT="${TA_CHILD_PORT_ENV:-$((CHILD_PORT + 10))}"
ARBITER_PORT="${ARBITER_PORT_ENV:-$((PARENT_PORT + 1000))}"

case "${MODE}" in
  smoke)
    RUN_UNLIMITED="${RUN_UNLIMITED_OVERRIDE:-1}"
    TASK_RPS_LIST="${RPS_LIST_OVERRIDE:-}"
    WORKERS="${WORKERS:-4}"
    WORKLOAD_LIMIT="${WORKLOAD_LIMIT:-4}"
    ;;
  burst)
    RUN_UNLIMITED="${RUN_UNLIMITED_OVERRIDE:-1}"
    TASK_RPS_LIST="${RPS_LIST_OVERRIDE:-}"
    WORKERS="${WORKERS:-100}"
    ;;
  online)
    RUN_UNLIMITED="${RUN_UNLIMITED_OVERRIDE:-0}"
    TASK_RPS_LIST="${RPS_LIST_OVERRIDE:-0.008 0.016 0.024}"
    WORKERS="${WORKERS:-100}"
    ;;
  full)
    RUN_UNLIMITED="${RUN_UNLIMITED_OVERRIDE:-1}"
    TASK_RPS_LIST="${RPS_LIST_OVERRIDE:-0.004 0.008 0.012 0.016 0.02 0.024}"
    WORKERS="${WORKERS:-100}"
    ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|burst|online|full)" ;;
esac

OUT_DIR="${AE_RESULTS_ROOT}/main_exp/opencode/${RUN_TAG}-${SYSTEM}-${MODE}"
OPENCODE_DIR="${REPO_DIR}/agent_playground/opencode-agent-team"

ae_require_path "Qwen3-8B model" "${QWEN3_8B_MODEL}/config.json"
ae_require_path "Qwen3-4B model" "${QWEN3_4B_MODEL}/config.json"
ae_require_path "OpenCode replay trace" "${OPENCODE_REPLAY_TRACE}"

ae_log "OpenCode AE run: system=${SYSTEM} mode=${MODE} gpu=${GPU_ID} unlimited=${RUN_UNLIMITED} rps='${TASK_RPS_LIST}' workers=${WORKERS} limit=${WORKLOAD_LIMIT:-all}"
ae_log "Output dir: ${OUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] Ready to execute OpenCode (${SYSTEM}/${MODE}) -> ${OUT_DIR}"
  exit 0
fi

mkdir -p "${OUT_DIR}"

# ── Mosaic system delegates directly to the maintained online GMM launcher ──────
if [[ "${SYSTEM}" == "mosaic" ]]; then
  ae_require_path "OpenCode parent recovery profile" "${OPENCODE_PARENT_RECOVERY_PROFILE}"
  ae_require_path "OpenCode child recovery profile" "${OPENCODE_CHILD_RECOVERY_PROFILE}"
  ae_require_free_port "${PARENT_PORT}"
  ae_require_free_port "${CHILD_PORT}"

  exec env \
    RUN_UNLIMITED="${RUN_UNLIMITED}" \
    TASK_RPS_LIST="${TASK_RPS_LIST}" \
    WORKERS="${WORKERS}" \
    WORKLOAD_LIMIT="${WORKLOAD_LIMIT}" \
    WORKLOAD_MODE=replay \
    GMM_ARM=OURS_FULL \
    PARENT_MODEL="${QWEN3_8B_MODEL}" \
    CHILD_MODEL="${QWEN3_4B_MODEL}" \
    REPLAY_TRACE="${OPENCODE_REPLAY_TRACE}" \
    RECOVERY_CALIBRATION_PARENT="${OPENCODE_PARENT_RECOVERY_PROFILE}" \
    RECOVERY_CALIBRATION_CHILD="${OPENCODE_CHILD_RECOVERY_PROFILE}" \
    GPU_ID="${GPU_ID}" \
    OPENCODE_DONE_PROBE_INTERVAL="${OPENCODE_DONE_PROBE_INTERVAL}" \
    OPENCODE_DONE_PROBE_TIMEOUT="${OPENCODE_DONE_PROBE_TIMEOUT}" \
    OPENCODE_JSC_MAX_HEAP_BYTES="${OPENCODE_JSC_MAX_HEAP_BYTES}" \
    OPENCODE_JSC_LARGE_HEAP_BYTES="${OPENCODE_JSC_LARGE_HEAP_BYTES}" \
    OPENCODE_MOCK_TOOLS="${MOCK_TOOLS}" \
    OPENCODE_MOCK_TOOL_DELAY_S="${MOCK_TOOL_DELAY_S}" \
    WORKLOAD_OUTPUT_ROOT="${OUT_DIR}/workload" \
    SWEEP_ID="${RUN_TAG}-${SYSTEM}-${MODE}" \
    SWEEP_ROOT="${OUT_DIR}" \
    bash "${REPO_DIR}/scripts/run_multiple_ours_online_gmm.sh"
fi

# ── Baseline systems (sglang | ta | prism): auto-start + sweep + auto-cleanup ───
declare -a SERVER_PGIDS=()
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if ((${#SERVER_PGIDS[@]} > 0)); then
    ae_log "Stopping OpenCode baseline servers (pgids: ${SERVER_PGIDS[*]})"
    ae_stop_pgids "${SERVER_PGIDS[@]}"
  fi
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ae_require_free_port "${PARENT_PORT}"
ae_require_free_port "${CHILD_PORT}"

start_static_pair() {
  # Hindsight static memory shares matching scripts/start_multi_sglang_server_naive.sh:
  # parent 0.57, child 0.28 -> normalized child fraction = 0.28 / (1 - 0.57) = 0.651163
  ae_log "Starting static SGLang pair on GPU ${GPU_ID} (ports ${PARENT_PORT}, ${CHILD_PORT})"
  setsid env -u SGL_PORT -u SGLANG_PORT \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    "${SGLANG_PYTHON}" -m sglang.launch_server \
      --model "${QWEN3_8B_MODEL}" --trust-remote-code \
      --port "${PARENT_PORT}" --tp 1 \
      --mem-fraction-static 0.57 --context-length 131072 \
      --enable-cache-report --enable-metrics --skip-server-warmup \
      --tool-call-parser qwen \
      >"${OUT_DIR}/sglang_parent_${PARENT_PORT}.log" 2>&1 &
  local p1=$!
  SERVER_PGIDS+=("${p1}")
  ae_wait_sglang_ready "${p1}" "${PARENT_PORT}" "sglang-parent-8b" 600

  setsid env -u SGL_PORT -u SGLANG_PORT \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    "${SGLANG_PYTHON}" -m sglang.launch_server \
      --model "${QWEN3_4B_MODEL}" --trust-remote-code \
      --port "${CHILD_PORT}" --tp 1 \
      --mem-fraction-static 0.651163 --context-length 131072 \
      --enable-cache-report --enable-metrics --skip-server-warmup \
      --tool-call-parser qwen \
      >"${OUT_DIR}/sglang_child_${CHILD_PORT}.log" 2>&1 &
  local p2=$!
  SERVER_PGIDS+=("${p2}")
  ae_wait_sglang_ready "${p2}" "${CHILD_PORT}" "sglang-child-4b" 600
}

start_prism_pair() {
  command -v kvarbiter >/dev/null 2>&1 || \
    ae_die "kvarbiter not on PATH. Install with: ${SGLANG_PYTHON} -m pip install -e '${PRISM_KVCACHED_DIR}[arbiter]' --no-build-isolation"
  ae_require_path "Prism kvcached repo" "${PRISM_KVCACHED_DIR}"
  ae_log "Starting Prism KVCached SGLang pair on GPU ${GPU_ID} (ports ${PARENT_PORT}, ${CHILD_PORT})"

  local prism_pypath="${PRISM_KVCACHED_DIR}:${REPO_DIR}/scripts/sglang_sitecustomize:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  for spec in \
    "${QWEN3_8B_MODEL}|${PARENT_PORT}|opencode-parent-qwen3-8b" \
    "${QWEN3_4B_MODEL}|${CHILD_PORT}|opencode-child-qwen3-4b"; do
    IFS='|' read -r model port comp_id <<<"${spec}"
    local ipc_name="kvcached_${comp_id}_${port}"
    PYTHONPATH="${prism_pypath}" "${SGLANG_PYTHON}" - "${ipc_name}" <<'PY'
import sys
from kvcached.cli.utils import delete_kv_cache_segment
delete_kv_cache_segment(sys.argv[1])
PY
    setsid env -u SGL_PORT -u SGLANG_PORT \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME="${ipc_name}" \
      SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
      PYTHONPATH="${prism_pypath}" \
      "${SGLANG_PYTHON}" -m sglang.launch_server \
        --model "${model}" --trust-remote-code \
        --port "${port}" --tp 1 --context-length 131072 \
        --enable-cache-report --enable-metrics --skip-server-warmup \
        --tool-call-parser qwen \
        >"${OUT_DIR}/prism_${comp_id}_${port}.log" 2>&1 &
    local pid=$!
    SERVER_PGIDS+=("${pid}")
    ae_wait_sglang_ready "${pid}" "${port}" "prism-${comp_id}" 600
  done
}

flush_pair_caches() {
  for p in "${PARENT_PORT}" "${CHILD_PORT}"; do
    curl --noproxy '*' -sS -X POST "http://127.0.0.1:${p}/flush_cache" >/dev/null || true
  done
}

case "${SYSTEM}" in
  sglang|ta) start_static_pair ;;
  prism)     start_prism_pair ;;
esac

declare -a RPS_POINTS=()
if [[ "${RUN_UNLIMITED}" == "1" ]]; then
  RPS_POINTS+=("")
fi
if [[ -n "${TASK_RPS_LIST}" ]]; then
  read -r -a extra_rps <<<"${TASK_RPS_LIST}"
  RPS_POINTS+=("${extra_rps[@]}")
fi

for rps in "${RPS_POINTS[@]}"; do
  rps_label="${rps:-inf}"
  case_out="${OUT_DIR}/rps-${rps_label}"
  mkdir -p "${case_out}"
  flush_pair_caches
  ae_log "Running OpenCode system=${SYSTEM} rps=${rps_label} -> ${case_out}"

  if [[ "${MOCK_TOOLS}" == "1" ]]; then
    mock_main_url="http://127.0.0.1:${PARENT_PORT}"
    mock_sub_url="http://127.0.0.1:${CHILD_PORT}"
    declare -a mock_extra_pgids=()
    declare -a mock_args=(
      --replay-trace "${OPENCODE_REPLAY_TRACE}"
      --instance-id-file "${REPO_DIR}/ae/calibration/opencode_instances_100.txt"
      --output-dir "${case_out}"
      --main-model "${QWEN3_8B_MODEL}"
      --subagent-model "${QWEN3_4B_MODEL}"
      --workers "${WORKERS}"
      --limit "${WORKLOAD_LIMIT:-0}"
      --task-rps "${rps:-0}"
      --tool-delay-s "${MOCK_TOOL_DELAY_S}"
    )
    if [[ "${SYSTEM}" == "ta" ]]; then
      ae_require_free_port "${TA_PARENT_PORT}"
      ae_require_free_port "${TA_CHILD_PORT}"
      mkdir -p "${case_out}/thunderagent"
      ta_srv="${OPENCODE_DIR}/src/opencode_agent_team/thunderagent_server.py"
      setsid "${THUNDERAGENT_PYTHON}" "${ta_srv}" \
        --backend-type sglang --backends "http://127.0.0.1:${PARENT_PORT}" \
        --port "${TA_PARENT_PORT}" --metrics --profile \
        --profile-dir "${case_out}/thunderagent/main-8b-profile" --router tr \
        >"${case_out}/thunderagent/main-8b.log" 2>&1 &
      p_ta1=$!
      mock_extra_pgids+=("${p_ta1}")
      ae_wait_http "${p_ta1}" "http://127.0.0.1:${TA_PARENT_PORT}/health" "ta-main-8b" 120

      setsid "${THUNDERAGENT_PYTHON}" "${ta_srv}" \
        --backend-type sglang --backends "http://127.0.0.1:${CHILD_PORT}" \
        --port "${TA_CHILD_PORT}" --metrics --profile \
        --profile-dir "${case_out}/thunderagent/subagent-4b-profile" --router tr \
        >"${case_out}/thunderagent/subagent-4b.log" 2>&1 &
      p_ta2=$!
      mock_extra_pgids+=("${p_ta2}")
      ae_wait_http "${p_ta2}" "http://127.0.0.1:${TA_CHILD_PORT}/health" "ta-subagent-4b" 120

      mock_main_url="http://127.0.0.1:${TA_PARENT_PORT}"
      mock_sub_url="http://127.0.0.1:${TA_CHILD_PORT}"
      mock_args+=(--thunderagent-program-id)
    elif [[ "${SYSTEM}" == "prism" ]]; then
      ae_require_free_port "${ARBITER_PORT}"
      arbiter_cfg="${case_out}/arbiter-gpu${GPU_ID}.json"
      cat >"${arbiter_cfg}" <<EOF
{
  "concurrency_cap": 100,
  "chars_per_token": 4.0,
  "auto_calibrate": true,
  "ema_alpha": 0.3,
  "max_wait_s": 300.0,
  "default": { "ttft_slo_s": 8.0, "prefill_speed_tok_s": 4000.0 },
  "models": {
    "${QWEN3_8B_MODEL}": { "ttft_slo_s": 10.0, "prefill_speed_tok_s": 3000.0 },
    "${QWEN3_4B_MODEL}": { "ttft_slo_s": 8.0, "prefill_speed_tok_s": 4000.0 }
  }
}
EOF
      setsid kvarbiter \
        --host 127.0.0.1 --port "${ARBITER_PORT}" \
        --gpu-key "gpu${GPU_ID}" \
        --backends "${QWEN3_8B_MODEL}=http://127.0.0.1:${PARENT_PORT}/v1,${QWEN3_4B_MODEL}=http://127.0.0.1:${CHILD_PORT}/v1" \
        --config "${arbiter_cfg}" \
        --timeout 14400 \
        >"${case_out}/arbiter-gpu${GPU_ID}.log" 2>&1 &
      p_arb=$!
      mock_extra_pgids+=("${p_arb}")
      ae_wait_http "${p_arb}" "http://127.0.0.1:${ARBITER_PORT}/health" "prism-arbiter" 120

      mock_main_url="http://127.0.0.1:${ARBITER_PORT}"
      mock_sub_url="http://127.0.0.1:${ARBITER_PORT}"
    fi
    mock_args+=(--main-url "${mock_main_url}" --subagent-url "${mock_sub_url}")
    set +e
    "${FAISS_PYTHON}" "${REPO_DIR}/ae/tools/opencode_mock_replay.py" "${mock_args[@]}" \
      2>&1 | tee "${case_out}/opencode_mock.log"
    mock_rc=${PIPESTATUS[0]}
    set -e
    if ((${#mock_extra_pgids[@]} > 0)); then
      ae_stop_pgids "${mock_extra_pgids[@]}"
    fi
    if (( mock_rc != 0 )); then
      if [[ -f "${case_out}/summary.json" ]] && "${SGLANG_PYTHON}" - "${case_out}/summary.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
tot = int(d.get("task_count") or 0)
ok = int(d.get("successful_task_count") or 0)
sys.exit(0 if (tot > 0 and ok * 100 >= tot * 90) else 1)
PY
      then
        ae_log "[WARN] OpenCode system=${SYSTEM} rps=${rps_label} completed >=90% tasks with partial baseline request timeouts; continuing sweep"
      else
        exit "${mock_rc}"
      fi
    fi
  elif [[ "${SYSTEM}" == "sglang" ]]; then
    engine_cfg="${case_out}/engine_config_sglang.json"
    cat >"${engine_cfg}" <<EOF
{
  "log_dir": "${case_out}/launcher_logs",
  "generated_endpoint_config": "${case_out}/launcher_logs/endpoints.json",
  "engines": {
    "main-8b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_8B_MODEL}",
      "host": "127.0.0.1",
      "port": ${PARENT_PORT}
    },
    "subagent-4b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_4B_MODEL}",
      "host": "127.0.0.1",
      "port": ${CHILD_PORT}
    }
  },
  "roles": {
    "swe-lead": "main-8b",
    "investigator": "subagent-4b",
    "patch-planner": "subagent-4b",
    "reviewer": "subagent-4b"
  }
}
EOF
    MODE=replay \
    ENGINE_CONFIG="${engine_cfg}" \
    REPLAY_TRACE="${OPENCODE_REPLAY_TRACE}" \
    WORKERS="${WORKERS}" \
    WORKLOAD_LIMIT="${WORKLOAD_LIMIT}" \
    TASK_RPS="${rps}" \
    OUTPUT_DIR="${case_out}" \
    ENABLE_THUNDERAGENT=0 \
    bash "${OPENCODE_DIR}/scripts/run_swebench_lite.sh"
  elif [[ "${SYSTEM}" == "ta" ]]; then
    ae_require_free_port "${TA_PARENT_PORT}"
    ae_require_free_port "${TA_CHILD_PORT}"
    engine_cfg="${case_out}/engine_config_ta.json"
    cat >"${engine_cfg}" <<EOF
{
  "log_dir": "${case_out}/thunderagent",
  "generated_endpoint_config": "${case_out}/thunderagent/endpoints.json",
  "engines": {
    "main-8b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_8B_MODEL}",
      "host": "127.0.0.1",
      "port": ${PARENT_PORT},
      "thunderagent": {
        "enabled": true,
        "port": ${TA_PARENT_PORT},
        "profile_dir": "${case_out}/thunderagent/main-8b-profile",
        "extra_args": ["--router", "tr"],
        "backends": ["http://127.0.0.1:${PARENT_PORT}"]
      }
    },
    "subagent-4b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_4B_MODEL}",
      "host": "127.0.0.1",
      "port": ${CHILD_PORT},
      "thunderagent": {
        "enabled": true,
        "port": ${TA_CHILD_PORT},
        "profile_dir": "${case_out}/thunderagent/subagent-4b-profile",
        "extra_args": ["--router", "tr"],
        "backends": ["http://127.0.0.1:${CHILD_PORT}"]
      }
    }
  },
  "roles": {
    "swe-lead": "main-8b",
    "investigator": "subagent-4b",
    "patch-planner": "subagent-4b",
    "reviewer": "subagent-4b"
  }
}
EOF
    MODE=replay \
    ENGINE_CONFIG="${engine_cfg}" \
    REPLAY_TRACE="${OPENCODE_REPLAY_TRACE}" \
    WORKERS="${WORKERS}" \
    WORKLOAD_LIMIT="${WORKLOAD_LIMIT}" \
    TASK_RPS="${rps}" \
    OUTPUT_DIR="${case_out}" \
    ENABLE_THUNDERAGENT=1 \
    THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON}" \
    THUNDERAGENT_ARTIFACT_DIR="${case_out}/thunderagent" \
    bash "${OPENCODE_DIR}/scripts/run_swebench_lite.sh"
  elif [[ "${SYSTEM}" == "prism" ]]; then
    ae_require_free_port "${ARBITER_PORT}"
    arbiter_cfg="${case_out}/arbiter-gpu${GPU_ID}.json"
    cat >"${arbiter_cfg}" <<EOF
{
  "concurrency_cap": 100,
  "chars_per_token": 4.0,
  "auto_calibrate": true,
  "ema_alpha": 0.3,
  "max_wait_s": 300.0,
  "default": { "ttft_slo_s": 8.0, "prefill_speed_tok_s": 4000.0 },
  "models": {
    "${QWEN3_8B_MODEL}": { "ttft_slo_s": 10.0, "prefill_speed_tok_s": 3000.0 },
    "${QWEN3_4B_MODEL}": { "ttft_slo_s": 8.0, "prefill_speed_tok_s": 4000.0 }
  }
}
EOF
    engine_cfg="${case_out}/engine_config_prism.json"
    cat >"${engine_cfg}" <<EOF
{
  "log_dir": "${case_out}/prism_logs",
  "generated_endpoint_config": "${case_out}/prism_logs/endpoints.json",
  "engines": {
    "main-8b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_8B_MODEL}",
      "host": "127.0.0.1",
      "port": ${PARENT_PORT},
      "health_url": "http://127.0.0.1:${PARENT_PORT}/get_model_info"
    },
    "subagent-4b": {
      "kind": "sglang",
      "start": false,
      "check_health": true,
      "served_model_name": "${QWEN3_4B_MODEL}",
      "host": "127.0.0.1",
      "port": ${CHILD_PORT},
      "health_url": "http://127.0.0.1:${CHILD_PORT}/get_model_info"
    }
  },
  "arbiters": {
    "gpu${GPU_ID}": {
      "port": ${ARBITER_PORT},
      "gpu_key": "gpu${GPU_ID}",
      "engines": ["main-8b", "subagent-4b"],
      "config": "${arbiter_cfg}"
    }
  },
  "roles": {
    "swe-lead": "main-8b",
    "investigator": "subagent-4b",
    "patch-planner": "subagent-4b",
    "reviewer": "subagent-4b"
  }
}
EOF
    extra_prism_args=()
    if [[ -n "${WORKLOAD_LIMIT}" ]]; then
      mapfile -t ids < <(head -n "${WORKLOAD_LIMIT}" "${REPO_DIR}/ae/calibration/opencode_instances_100.txt")
      for id in "${ids[@]}"; do extra_prism_args+=(--instance-id "${id}"); done
    fi
    PYTHON="${SGLANG_PYTHON}" \
    ENABLE_ARBITRATION=1 \
    MODE=replay \
    ENGINE_CONFIG="${engine_cfg}" \
    REPLAY_TRACE="${OPENCODE_REPLAY_TRACE}" \
    WORKERS="${WORKERS}" \
    TASK_RPS="${rps}" \
    OUTPUT_DIR="${case_out}" \
    bash "${OPENCODE_DIR}/scripts/run_swebench_arbitration.sh" "${extra_prism_args[@]}"
  fi
done

ae_log "OpenCode AE run completed: ${OUT_DIR}"
