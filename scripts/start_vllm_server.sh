#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=/path/to/vllm:$PYTHONPATH
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export LMCACHE_LOG_LEVEL=WARNING
# MODEL="/share_data/public_models/Qwen3-32B"
MODEL="/share_data/public_models/Meta-Llama-3-70B-Instruct/"
TP=4
ORIGINAL_CONTEXT_LENGTH=40960
CONTEXT_LENGTH=131072
ROPE_FACTOR=3.2
HF_OVERRIDES=$(cat <<EOF
{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":${ROPE_FACTOR},"original_max_position_embeddings":${ORIGINAL_CONTEXT_LENGTH}}}
EOF
)
export LMCACHE_MAX_LOCAL_CPU_SIZE=80

VLLM_SERVER_DEV_MODE=1 python -m vllm.entrypoints.openai.api_server \
    --model ${MODEL} \
    --gpu-memory-utilization 0.82 \
    --structured-outputs-config '{"backend": "xgrammar"}' \
    -tp ${TP} \
    --enable-prompt-tokens-details \
    --hf-overrides "${HF_OVERRIDES}" \
    --kv-offloading-backend lmcache \
    --kv-offloading-size 320 \
    --disable-hybrid-kv-cache-manager \
    --max-model-len ${CONTEXT_LENGTH} \
    --attention-backend FLASHINFER \
    --port 8089
