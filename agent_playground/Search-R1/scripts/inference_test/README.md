# Search-R1 Inference Bench

## Install
```bash
python3 -m pip install -r requirements.txt
```

## Run
```bash
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL=/path/to/model_or_served_name
export RETRIEVAL_URL=http://127.0.0.1:8080/retrieve
export LLM_ENGINE=sglang

python3 run.py \
  --dataset /path/to/dataset \
  --num-requests 200 \
  --rps 2.0 \
  --concurrency 64 \
  --prompt-version v2 \
  --llm-engine $LLM_ENGINE \
  --out-dir ./out/search_r1_bench \
  --flush-cache-url http://127.0.0.1:8000/flush_cache
```

For `vllm`, do not enable `SGLANG_SESSION_ENABLE`. If you want to flush prefix cache before the run, use `--flush-cache-url http://127.0.0.1:8000/reset_prefix_cache`:
```bash
export LLM_ENGINE=vllm
export LLM_GUIDED_DECODING_BACKEND=xgrammar

python3 run.py \
  --dataset /path/to/dataset \
  --num-requests 200 \
  --rps 2.0 \
  --concurrency 64 \
  --prompt-version v2 \
  --llm-engine $LLM_ENGINE \
  --llm-guided-decoding-backend $LLM_GUIDED_DECODING_BACKEND \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model /path/to/model_or_served_name \
  --retrieval-url http://127.0.0.1:8080/retrieve \
  --flush-cache-url http://127.0.0.1:8000/reset_prefix_cache \
  --out-dir ./out/search_r1_bench_vllm
```

## Replay (Trajectory)
Replay an existing `records.jsonl` using constrained decoding via the chat completions endpoint:
```bash
python3 run.py \
  --replay-records ./out/search_r1_bench/records.jsonl \
  --replay-use-recorded-information \
  --replay-constraint auto \
  --llm-engine $LLM_ENGINE \
  --llm-guided-decoding-backend $LLM_GUIDED_DECODING_BACKEND \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model /path/to/model_or_served_name \
  --retrieval-url http://127.0.0.1:8080/retrieve \
  --num-requests 50 \
  --rps 1.0 \
  --concurrency 1 \
  --out-dir ./out/replay
```

You can also reuse `run_test.sh`:
```bash
LLM_ENGINE=sglang bash run_test.sh ./out/search_r1_bench/records.jsonl
LLM_ENGINE=vllm bash run_test.sh
```

`run_test.sh` uses `http://127.0.0.1:$LLM_PORT/flush_cache` for `sglang`, `http://127.0.0.1:$LLM_PORT/reset_prefix_cache` for `vllm`, and defaults to `LLM_GUIDED_DECODING_BACKEND=xgrammar` when `LLM_ENGINE=vllm`.

For replay on `vllm`, this script defaults to `ebnf` constraint with `--llm-guided-decoding-backend xgrammar`. The EBNF grammar correctly handles special tokens (e.g. `<think>`) that `guided_choice` cannot handle due to vLLM's internal EBNF escaping bug.

**Important**: Start vLLM with `--guided-decoding-backend xgrammar` (or `--structured-outputs-config '{"backend": "xgrammar"}'`) to avoid fallback to the `guidance` backend, which has known issues with special tokens like `<think>`. Also enable prefix caching for better performance:
```bash
vllm serve Qwen/Qwen3-32B --guided-decoding-backend xgrammar --enable-prefix-caching
```

Note: Unlike sglang, vLLM does not stop generation when the grammar is fully satisfied. The replay script works around this by calling the `/tokenize` endpoint to compute the exact token count for `max_tokens`.

If regex constrained decoding is still unstable for long sequences, try EBNF constraint (requires XGrammar backend):
```bash
python3 run.py \
  --replay-records ./out/search_r1_bench/records.jsonl \
  --llm-engine sglang \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model /path/to/model_or_served_name \
  --retrieval-url http://127.0.0.1:8080/retrieve \
  --replay-constraint ebnf \
  --num-requests 50 \
  --rps 1.0 \
  --concurrency 1 \
  --out-dir ./out/replay_ebnf
```

## Outputs
- `records.jsonl`：Every request in one line(including latency/success/answer, etc.)
- `summary.json`：Summary of metrics(p50/p90/p99 latency, throughput, accuracy, prefix caching hit rate)
