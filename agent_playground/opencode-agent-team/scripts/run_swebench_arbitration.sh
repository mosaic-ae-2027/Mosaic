#!/usr/bin/env bash
# Run SWE-bench Lite through opencode-agent-team with Slack-Aware Request
# Arbitration (Prism §6.2) in front of ALREADY-RUNNING kvcached SGLang engines.
#
# Assumes two kvcached SGLang servers are already up (e.g. started with
# scripts/start_multi_sglang_server_kvcached.sh):
#     Qwen3-8B on 127.0.0.1:8000
#     Qwen3-4B on 127.0.0.1:8001
# The launcher does NOT start them (engines are "start:false, check_health"); it
# only health-checks them and starts one shared per-GPU `kvarbiter` in front,
# rewriting both role endpoints to the arbiter.
#
# Toggle arbitration on/off with ENABLE_ARBITRATION (1=arbiter, 0=direct engine
# baseline) for A/B comparison. Tune SLO / prefill-speed / concurrency_cap in
# configs/arbiter-gpu0-qwen-8b-4b.json.
#
# Prereq: `kvarbiter` must be on PATH (pip install -e '<kvcached>[arbiter]').
set -euo pipefail

scene_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${scene_dir}"
repo_dir="$(cd "${scene_dir}/../.." && pwd)"
export PYTHONPATH="${scene_dir}/src:${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"

# --- Arbitration toggle + engine config selection ---------------------------
ENABLE_ARBITRATION="${ENABLE_ARBITRATION:-1}"   # 1 = slack-aware arbiter, 0 = direct baseline
if [[ "${ENABLE_ARBITRATION}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  DEFAULT_ENGINE_CONFIG="${scene_dir}/configs/prestarted-qwen-8b-4b-arbiter.json"
else
  DEFAULT_ENGINE_CONFIG="${scene_dir}/configs/prestarted-qwen-8b-4b-direct.json"
fi
ENGINE_CONFIG="${ENGINE_CONFIG:-${DEFAULT_ENGINE_CONFIG}}"

# --- Standard knobs (same names as run_swebench_lite.sh) --------------------
MODE="${MODE:-replay}"                          # "record" or "replay"
REPLAY_TRACE="${REPLAY_TRACE:-${scene_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727}"
WORKERS="${WORKERS:-100}"
TASK_RPS="${TASK_RPS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${scene_dir}/runs/arbitration-qwen-8b-4b-${MODE}-w${WORKERS}-$(date -u +%Y%m%d-%H%M%S)}"
DATASET="${DATASET:-/opt/mosaic-ae/data/SWE-bench_Lite}"
SPLIT="${SPLIT:-test}"
IMAGE_DIR="${IMAGE_DIR:-/opt/mosaic-ae/images}"
INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-${repo_dir}/ae/calibration/opencode_instances_100.txt}"
OPENCODE_BIN="${OPENCODE_BIN:-${scene_dir}/.opencode/node_modules/.bin/opencode}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
TASK_TIMEOUT="${TASK_TIMEOUT:-36000}"
CONTINUE_ON_REPLAY_MISMATCH="${CONTINUE_ON_REPLAY_MISMATCH:-1}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE HF_DATASETS_OFFLINE

# Local engines need no API key. Default to a throwaway env file with a dummy key
# so the runner is happy; override ENV_FILE to use a real one.
ENV_FILE="${ENV_FILE:-${scene_dir}/configs/local-noauth.env}"
if [[ ! -f "${ENV_FILE}" ]]; then
  printf 'API_KEY=EMPTY\n' > "${ENV_FILE}"
fi

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

if is_enabled "${ENABLE_ARBITRATION}" && ! command -v kvarbiter >/dev/null 2>&1; then
  echo "kvarbiter not found on PATH. Install it with:" >&2
  echo "  ${PYTHON:-python3} -m pip install -e '<path-to>/kvcached[arbiter]' --no-build-isolation" >&2
  exit 1
fi

launcher_args=(
  --config "${ENGINE_CONFIG}"
  --mode "${MODE}"
  --health-timeout "${HEALTH_TIMEOUT}"
  --disable-thunderagent
)
if [[ "${MODE}" == "replay" ]]; then
  if [[ -z "${REPLAY_TRACE}" ]]; then
    echo "REPLAY_TRACE is required when MODE=replay" >&2
    exit 2
  fi
  launcher_args+=(--replay-trace "${REPLAY_TRACE}")
fi

runner_args=(
  --env-file "${ENV_FILE}"
  --dataset "${DATASET}"
  --split "${SPLIT}"
  --image-dir "${IMAGE_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --workers "${WORKERS}"
  --opencode-bin "${OPENCODE_BIN}"
  --instance-id-file "${INSTANCE_ID_FILE}"
  --timeout "${TASK_TIMEOUT}"
)
if [[ -n "${TASK_RPS}" ]]; then
  runner_args+=(--task-rps "${TASK_RPS}")
fi
if is_enabled "${CONTINUE_ON_REPLAY_MISMATCH}"; then
  runner_args+=(--continue-on-replay-mismatch)
fi

echo "[run] arbitration=${ENABLE_ARBITRATION} engine_config=${ENGINE_CONFIG}"
echo "[run] mode=${MODE} workers=${WORKERS} instances=${INSTANCE_ID_FILE}"
if is_enabled "${ENABLE_ARBITRATION}"; then
  echo "[run] arbiter live metrics: curl http://127.0.0.1:9000/arbiter/stats"
fi

"${PYTHON:-python3}" -m opencode_agent_team.launch \
  "${launcher_args[@]}" \
  -- \
  "${runner_args[@]}" \
  "$@"
