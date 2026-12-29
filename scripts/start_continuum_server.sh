#!/bin/bash
export PYTHONPATH=/path/to/vllm-continuum:$PYTHONPATH
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export LMCACHE_LOG_LEVEL=WARNING
export VLLM_ATTENTION_BACKEND=FLASHINFER
MODEL="Qwen3-32B"
TP=2
export LMCACHE_MAX_LOCAL_CPU_SIZE=80
ORIGINAL_CONTEXT_LENGTH=40960
CONTEXT_LENGTH=131072
ROPE_FACTOR=3.2
HF_OVERRIDES=$(cat <<EOF
{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":${ROPE_FACTOR},"original_max_position_embeddings":${ORIGINAL_CONTEXT_LENGTH}}}
EOF
)
VLLM_SERVER_DEV_MODE=1 python -m vllm.entrypoints.openai.api_server \
    --model ${MODEL} \
    --gpu-memory-utilization 0.88 \
    -tp ${TP} \
    --hf-overrides "${HF_OVERRIDES}" \
    --scheduling-policy continuum \
    --enable-prompt-tokens-details \
    --max-model-len ${CONTEXT_LENGTH} \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    --port 8888
