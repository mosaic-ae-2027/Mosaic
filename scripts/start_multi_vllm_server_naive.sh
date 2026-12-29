#!/usr/bin/env bash
# Start independent vLLM or continuum servers. Multiple entries may share one GPU.
set -euo pipefail

BACKEND="${BACKEND:-vllm}"
case "${BACKEND}" in
  vllm) PYTHON="${PYTHON:-/usr/bin/python3}" ;;
  continuum) PYTHON="${PYTHON:-/usr/bin/python3}" ;;
  *) echo "BACKEND must be vllm or continuum" >&2; exit 2 ;;
esac

TP_SIZE="${TP_SIZE:-1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-98304}"
LEAD_CONTEXT_LENGTH="${LEAD_CONTEXT_LENGTH:-${CONTEXT_LENGTH}}"
SUBAGENT_CONTEXT_LENGTH="${SUBAGENT_CONTEXT_LENGTH:-65536}"
LEAD_ROPE_FACTOR="${LEAD_ROPE_FACTOR:-3.0}"
SUBAGENT_ROPE_FACTOR="${SUBAGENT_ROPE_FACTOR:-2.0}"
ROPE_ORIGINAL_CONTEXT_LENGTH="${ROPE_ORIGINAL_CONTEXT_LENGTH:-32768}"

if [[ -n "${SERVER_CONFIGS_TEXT:-}" ]]; then
  mapfile -t SERVER_CONFIGS <<< "${SERVER_CONFIGS_TEXT}"
else
  # GPU_ID|MODEL_PATH_OR_HF_ID|GPU_MEMORY_UTILIZATION|PORT|CONTEXT_LENGTH|ROPE_FACTOR
  SERVER_CONFIGS=(
    "0|/opt/mosaic-ae/models/Qwen3-8B|0.58|8000|${LEAD_CONTEXT_LENGTH}|${LEAD_ROPE_FACTOR}"
    "0|/opt/mosaic-ae/models/Qwen3-4B|0.29|8001|${SUBAGENT_CONTEXT_LENGTH}|${SUBAGENT_ROPE_FACTOR}"
  )
fi

TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_json}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-FLASH_ATTN}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-600}"
STARTUP_POLL_SECONDS="${STARTUP_POLL_SECONDS:-2}"
RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-logs/${BACKEND}-multi}"
DRY_RUN="${DRY_RUN:-0}"

export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

declare -a SERVER_PIDS=()
declare -A USED_PORTS=()
declare -A GPU_SHARES=()

cleanup() {
  local exit_code="$1"
  trap - EXIT INT TERM
  if ((${#SERVER_PIDS[@]})); then
    echo "Stopping ${BACKEND} servers: ${SERVER_PIDS[*]}" >&2
    kill "${SERVER_PIDS[@]}" 2>/dev/null || true
    wait "${SERVER_PIDS[@]}" 2>/dev/null || true
  fi
  exit "${exit_code}"
}

trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

wait_for_server() {
  local pid="$1" port="$2" elapsed=0
  while ((elapsed < STARTUP_TIMEOUT_SECONDS)); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "${BACKEND} server on port ${port} exited before becoming healthy" >&2
      return 1
    fi
    if curl --fail --silent --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
      || curl --fail --silent --max-time 5 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep "${STARTUP_POLL_SECONDS}"
    elapsed=$((elapsed + STARTUP_POLL_SECONDS))
  done
  echo "Timed out waiting for ${BACKEND} server on port ${port}" >&2
  return 1
}

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
[[ -x "${PYTHON}" ]] || { echo "Python executable not found: ${PYTHON}" >&2; exit 1; }
if ! "${PYTHON}" -c 'import vllm_grammar_stop_patch, xgrammar' >/dev/null 2>&1; then
  echo "Install agent_playground/vllm_grammar_stop_patch in ${PYTHON}'s environment" >&2
  exit 1
fi

for config in "${SERVER_CONFIGS[@]}"; do
  IFS='|' read -r gpu_id model memory_share port context_length rope_factor extra <<< "${config}"
  context_length="${context_length:-${CONTEXT_LENGTH}}"
  if [[ -n "${extra:-}" || -z "${gpu_id}" || -z "${model}" || -z "${memory_share}" || -z "${port}" ]]; then
    echo "Invalid server config: ${config}" >&2
    exit 2
  fi
  if ! [[ "${gpu_id}" =~ ^[0-9]+$ && "${port}" =~ ^[1-9][0-9]*$ \
    && "${context_length}" =~ ^[1-9][0-9]*$ ]] \
    || ((port > 65535)) \
    || ! awk -v value="${memory_share}" 'BEGIN { exit !(value > 0 && value < 1) }'; then
    echo "Invalid GPU, memory utilization, port, context length, or RoPE factor: ${config}" >&2
    exit 2
  fi
  if [[ -n "${rope_factor:-}" ]] \
    && { ! [[ "${rope_factor}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
      || ! awk -v value="${rope_factor}" 'BEGIN { exit !(value > 1) }'; }; then
    echo "Invalid GPU, memory utilization, port, context length, or RoPE factor: ${config}" >&2
    exit 2
  fi
  [[ ! -v "USED_PORTS[${port}]" ]] || { echo "Duplicate port: ${port}" >&2; exit 2; }
  USED_PORTS["${port}"]=1
  GPU_SHARES["${gpu_id}"]+=" ${memory_share}"
done

for gpu_id in "${!GPU_SHARES[@]}"; do
  if ! awk -v shares="${GPU_SHARES[${gpu_id}]}" 'BEGIN {
    split(shares, values, " "); for (i in values) sum += values[i]; exit !(sum < 1)
  }'; then
    echo "GPU memory utilizations for GPU ${gpu_id} must sum to less than 1" >&2
    exit 2
  fi
done

for config in "${SERVER_CONFIGS[@]}"; do
  IFS='|' read -r gpu_id model memory_share port context_length rope_factor <<< "${config}"
  context_length="${context_length:-${CONTEXT_LENGTH}}"
  command=(
    "${PYTHON}" -m vllm.entrypoints.openai.api_server
    --model "${model}"
    --served-model-name "${model}"
    --host 127.0.0.1
    --port "${port}"
    --tensor-parallel-size "${TP_SIZE}"
    --gpu-memory-utilization "${memory_share}"
    --max-model-len "${context_length}"
    --enable-prefix-caching
    --enable-prompt-tokens-details
    --enable-auto-tool-choice
    --tool-call-parser "${TOOL_CALL_PARSER}"
    --trust-remote-code
  )
  if [[ -n "${rope_factor:-}" ]]; then
    command+=(
      --hf-overrides
      "{\"rope_parameters\":{\"rope_type\":\"yarn\",\"rope_theta\":1000000,\"factor\":${rope_factor},\"original_max_position_embeddings\":${ROPE_ORIGINAL_CONTEXT_LENGTH}}}"
    )
  fi
  if [[ "${BACKEND}" == "vllm" ]]; then
    command+=(
      --attention-backend "${ATTENTION_BACKEND}"
      --structured-outputs-config '{"backend":"xgrammar"}'
    )
  else
    command+=(--guided-decoding-backend xgrammar --scheduling-policy continuum)
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q RUN_OUTPUT_DIR=%q VLLM_ATTENTION_BACKEND=%q' \
      "${gpu_id}" "${RUN_OUTPUT_ROOT}/port-${port}" "${ATTENTION_BACKEND}"
    printf ' %q' "${command[@]}"
    printf '\n'
    continue
  fi

  mkdir -p "${RUN_OUTPUT_ROOT}/port-${port}"
  echo "Starting ${BACKEND}: GPU=${gpu_id}, model=${model}, memory=${memory_share}, port=${port}, context=${context_length}, rope_factor=${rope_factor:-none}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" RUN_OUTPUT_DIR="${RUN_OUTPUT_ROOT}/port-${port}" \
    VLLM_ATTENTION_BACKEND="${ATTENTION_BACKEND}" VLLM_SERVER_DEV_MODE=1 \
    "${command[@]}" > >(tee -a "${RUN_OUTPUT_ROOT}/port-${port}/server.log") 2>&1 &
  pid="$!"
  SERVER_PIDS+=("${pid}")
  wait_for_server "${pid}" "${port}"
done

[[ "${DRY_RUN}" == "1" ]] && { SERVER_PIDS=(); exit 0; }

status=0
wait -n "${SERVER_PIDS[@]}" || status=$?
echo "A ${BACKEND} server exited; stopping the remaining servers" >&2
exit "${status}"
