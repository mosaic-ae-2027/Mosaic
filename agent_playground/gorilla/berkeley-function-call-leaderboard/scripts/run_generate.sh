#!/usr/bin/env bash
set -euo pipefail

MODEL=Qwen/Qwen3-32B-FC
TEST_CATEGORY=multi_turn_long_context
REPLAY_RECORDS=/opt/mosaic-ae/Mosaic-feat-hicache/agent_playground/gorilla/berkeley-function-call-leaderboard/result/minimax-m2.5-FC/multi_turn/BFCL_v4_multi_turn_long_context_result.json
# REPLAY_RECORDS=/opt/mosaic-ae/Mosaic-feat-hicache/agent_playground/gorilla/berkeley-function-call-leaderboard/result/Qwen_Qwen3-32B-FC/multi_turn/BFCL_v4_multi_turn_base_result_raw.json
LOCAL_MODEL_PATH=/path/to/Qwen3-32B
LOCAL_SERVER_PORT=8000
BACKEND=sglang  # vllm, sglang, or continuum
MODE=replay # generate_local, generate_remote, replay
ENABLE_THUNDERAGENT=0 # 1 to route inference through ThunderAgent at localhost:$THUNDER_AGENT_PORT

THUNDERAGENT_FLAG=()
if [ "$ENABLE_THUNDERAGENT" = "1" ]; then
  THUNDERAGENT_FLAG=(--enable-thunderagent)
fi

RPS_LIST=(inf 0.05 0.1 0.15 0.2 0.25 0.3)
for RPS in "${RPS_LIST[@]}"; do
  echo "Running with RPS: $RPS"

if [ "$MODE" = "generate_local" ]; then
  bfcl generate \
    --model $MODEL \
    --backend $BACKEND \
    --local-model-path $LOCAL_MODEL_PATH \
      --local-server-port $LOCAL_SERVER_PORT \
    --skip-server-setup \
      "${THUNDERAGENT_FLAG[@]}" \
    --allow-overwrite \
    --temperature 0.6 \
    --test-category $TEST_CATEGORY \
      --request-rps $RPS
elif [ "$MODE" = "generate_remote" ]; then
  bfcl generate \
    --model $MODEL \
    --temperature 1.0 \
      --num-threads 16 \
      --test-category $TEST_CATEGORY
elif [ "$MODE" = "replay" ]; then
  # For vLLM replay, the server must be started with the xgrammar backend to ensure
  # constrained decoding works correctly with special/added tokens (e.g. Qwen3 <think>):
  #   vllm serve $LOCAL_MODEL_PATH --structured-outputs-config '{"backend": "xgrammar"}' ...
  # When using --skip-server-setup, start the server manually with the above flag.
  # When not using --skip-server-setup, bfcl will pass the flag automatically.
    # If ENABLE_THUNDERAGENT=1, start ThunderAgent separately on localhost:$THUNDER_AGENT_PORT
    # and point it at the underlying vLLM/SGLang engine on localhost:$LOCAL_SERVER_PORT.
  bfcl generate \
    --model $MODEL \
    --backend $BACKEND \
    --local-model-path $LOCAL_MODEL_PATH \
      "${THUNDERAGENT_FLAG[@]}" \
    --replay-records $REPLAY_RECORDS \
    --test-category $TEST_CATEGORY \
      --local-server-port $LOCAL_SERVER_PORT \
    --skip-server-setup \
    --temperature 1.0 \
      --allow-overwrite \
      --request-rps $RPS
else
  echo "Invalid mode: $MODE"
  exit 1
fi
done