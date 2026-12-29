#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${OPENCODE_SCENE_DIR_OVERRIDE:-}" ]]; then
  scene_dir="$(cd "${OPENCODE_SCENE_DIR_OVERRIDE}" && pwd)"
else
  scene_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${scene_dir}"
repo_dir="$(cd "${scene_dir}/../.." && pwd)"
export PYTHONPATH="${scene_dir}/src:${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"

# Unified record/replay entry point. Every setting can be overridden via the
# environment, while additional opencode-agent-team CLI flags can be appended
# directly to this script.
MODE="${MODE:-replay}"  # "record" or "replay"
ENGINE_CONFIG="${ENGINE_CONFIG:-${scene_dir}/configs/prestarted-qwen-4b-1.7b.json}"
REPLAY_TRACE="${REPLAY_TRACE:-${scene_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727}"
WORKERS="${WORKERS:-100}"
TASK_RPS="${TASK_RPS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${scene_dir}/runs/qwen-4b-1.7b-replay-w32-$(date -u +%Y%m%d-%H%M%S)}"
DATASET="${DATASET:-/opt/mosaic-ae/data/SWE-bench_Lite}"
SPLIT="${SPLIT:-test}"
IMAGE_DIR="${IMAGE_DIR:-/opt/mosaic-ae/images}"
ENV_FILE="${ENV_FILE:-${scene_dir}/../../.env}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-14400}"
TASK_TIMEOUT="${TASK_TIMEOUT:-14400}"
OPENCODE_BIN="${OPENCODE_BIN:-${scene_dir}/.opencode/node_modules/.bin/opencode}"
INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-${repo_dir}/ae/calibration/opencode_instances_100.txt}"
WORKLOAD_LIMIT="${WORKLOAD_LIMIT:-}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
# Direct engine access is the default. ThunderAgent is an optional comparison
# path and must be enabled explicitly by callers that need it.
ENABLE_THUNDERAGENT="${ENABLE_THUNDERAGENT:-0}"
THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-/usr/bin/python3}"
CONTINUE_ON_REPLAY_MISMATCH="${CONTINUE_ON_REPLAY_MISMATCH:-1}"
OPENCODE_DONE_PROBE_TIMEOUT="${OPENCODE_DONE_PROBE_TIMEOUT:-60}"
OPENCODE_DONE_PROBE_INTERVAL="${OPENCODE_DONE_PROBE_INTERVAL:-2}"
OPENCODE_DOCKER_RUN_TIMEOUT="${OPENCODE_DOCKER_RUN_TIMEOUT:-600}"
OPENCODE_DOCKER_INSPECT_TIMEOUT="${OPENCODE_DOCKER_INSPECT_TIMEOUT:-90}"
OPENCODE_DOCKER_REMOVE_TIMEOUT="${OPENCODE_DOCKER_REMOVE_TIMEOUT:-180}"
export HF_HUB_OFFLINE HF_DATASETS_OFFLINE OPENCODE_DONE_PROBE_TIMEOUT OPENCODE_DONE_PROBE_INTERVAL
export OPENCODE_DOCKER_RUN_TIMEOUT OPENCODE_DOCKER_INSPECT_TIMEOUT OPENCODE_DOCKER_REMOVE_TIMEOUT

if [[ "${OPENCODE_MOCK_TOOLS:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  mock_args=(
    --replay-trace "${REPLAY_TRACE}"
    --instance-id-file "${INSTANCE_ID_FILE}"
    --output-dir "${OUTPUT_DIR}"
    --main-url "http://127.0.0.1:${PARENT_PORT:-8000}"
    --subagent-url "http://127.0.0.1:${CHILD_PORT:-8001}"
    --main-model "${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
    --subagent-model "${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
    --workers "${WORKERS}"
    --limit "${WORKLOAD_LIMIT:-0}"
    --task-rps "${TASK_RPS:-0}"
    --tool-delay-s "${OPENCODE_MOCK_TOOL_DELAY_S:-0.2}"
    --timeout "${TASK_TIMEOUT}"
    --session-aware
  )
  if [[ -n "${OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG:-}" && "${OPENCODE_AMS_ENABLE:-1}" != "0" ]]; then
    mock_args+=(--ams-publisher-config "${OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG}")
  fi
  exec "${FAISS_PYTHON:-${SGLANG_PYTHON:-python3}}" "${repo_dir}/ae/tools/opencode_mock_replay.py" "${mock_args[@]}"
fi

is_enabled() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

launcher_args=(
  --config "${ENGINE_CONFIG}"
  --mode "${MODE}"
  --health-timeout "${HEALTH_TIMEOUT}"
)
if is_enabled "${ENABLE_THUNDERAGENT}"; then
  launcher_args+=(--enable-thunderagent)
  if [[ -n "${THUNDERAGENT_PYTHON}" ]]; then
    launcher_args+=(--thunderagent-python "${THUNDERAGENT_PYTHON}")
  fi
else
  launcher_args+=(--disable-thunderagent)
fi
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
  --timeout "${TASK_TIMEOUT}"
)
if [[ -n "${WORKLOAD_LIMIT}" ]]; then
  if ! [[ "${WORKLOAD_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "WORKLOAD_LIMIT must be a positive integer when set" >&2
    exit 2
  fi
  mapfile -t selected_instance_ids < <(head -n "${WORKLOAD_LIMIT}" "${INSTANCE_ID_FILE}")
  if ((${#selected_instance_ids[@]} != WORKLOAD_LIMIT)); then
    echo "WORKLOAD_LIMIT=${WORKLOAD_LIMIT} exceeds instances in ${INSTANCE_ID_FILE}" >&2
    exit 2
  fi
  for instance_id in "${selected_instance_ids[@]}"; do
    runner_args+=(--instance-id "${instance_id}")
  done
else
  runner_args+=(--instance-id-file "${INSTANCE_ID_FILE}")
fi
if [[ -n "${TASK_RPS}" ]]; then
  runner_args+=(--task-rps "${TASK_RPS}")
fi
if is_enabled "${CONTINUE_ON_REPLAY_MISMATCH}"; then
  runner_args+=(--continue-on-replay-mismatch)
fi

python -m opencode_agent_team.launch \
  "${launcher_args[@]}" \
  -- \
  "${runner_args[@]}" \
  "$@"
