#!/bin/bash
set -x

MODEL="meta-llama/Llama-3.2-1B"
SGL_PORT=8000
TP_SIZE=1
CONTEXT_LENGTH=131072
USE_HICACHE=1
HICACHE_SIZE=80

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

HICACHE_ARGS=""
if [ "$USE_HICACHE" == "1" ]; then
    HICACHE_ARGS="--enable-hierarchical-cache --hicache-size $HICACHE_SIZE"
fi

python3 -m sglang.launch_server --model "$MODEL" \
    --trust-remote-code \
    --port "$SGL_PORT" \
    --tp "$TP_SIZE" \
    --enable-cache-report \
    --context-length $CONTEXT_LENGTH \
    $HICACHE_ARGS
