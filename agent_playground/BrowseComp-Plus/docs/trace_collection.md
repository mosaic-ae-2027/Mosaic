# Trace Collection & Replay (AGInf-Mem compatible)

This directory implements **Search-R1 / DeepResearch trace 采集 (collection)** and
**trace 回放 (replay)** on the BrowseComp-Plus corpus, in the format used by
[`../AGInf-Mem`](../../AGInf-Mem). LLM inference uses an **OpenAI client**
(Chat Completions API, also works against any OpenAI-compatible local server),
and retrieval uses a **local FAISS** index (the BrowseComp-Plus searcher).

```
collect_trace.py   采集: OpenAI client + local FAISS  ->  records.jsonl
extract_queries.py 解析: records.jsonl  ->  queries.json / prompts.json
replay_trace.py    回放: queries.json   ->  HTTP load on a FAISS server
trace_schema.py    shared record schema + helpers
```

## Why two layers of trace?

AGInf-Mem keeps two distinct trace layers, and so do we:

1. **Agent trace** (`records.jsonl`) — one line per question/session, describing
   the agent's interleaved reasoning + retrieval (`trace_turns`). **This is what
   we produce.** It feeds AGInf's query/prompt extractor and replayers.
2. **System trace** (`traces/faiss/*.jsonl`: `trace_id`, `latency_us`,
   `batch_timing_us`, `scheduler{}`, `search{probed_list_ids}`) — emitted by
   AGInf's *instrumented FAISS server* while it serves replayed load. We don't
   write these; the replayer generates the HTTP load that causes the server to
   write them.

## Parallel retrieval (waves)

DeepResearch agents (OpenAI / Anthropic / Gemini) can emit **multiple `search`
tool calls in a single assistant turn** — parallel retrieval. The Search-R1
linear schema (one `search_query` per turn) cannot represent this, so the record
schema is **wave-aware**:

* `trace_turns[i].searches[]` — every search fired in turn `i` (a "wave").
* `trace_turns[i].parallel`  — `true` when the wave had >1 search.
* `trace_turns[i].search_query` / `retrieval_result` / `information_injected` —
  **scalar back-compat fields** mirroring `searches[0]`, so the *unmodified*
  AGInf `bench/extract_queries.py` still reads our records (it just sees one
  query per turn). Our `extract_queries.py` reads the full `searches[]` list.

On replay, queries in a wave fire **concurrently**; waves within a session run
**sequentially** (barrier between waves, mirroring turn-by-turn reasoning). All
queries of a session share one `session_id`, so the FAISS server's session
affinity / cluster grouping behaves as in the real run.

## 1. 采集 — collect traces

LLM credentials are read from `.env` (gitignored) via `python-dotenv`:

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.example.com/maas/v1
TRACE_LLM_MODEL=minimax-m2.5
```

`--model` / `--base-url` / `--api-key` default to `TRACE_LLM_MODEL` /
`OPENAI_BASE_URL` / `OPENAI_API_KEY`; pass the flags to override. With the `.env`
above, collection against the configured endpoint + FAISS index is:

```bash
python trace/collect_trace.py \
    --searcher-type faiss \
    --index-path "indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
    --model-name "Qwen/Qwen3-Embedding-8B" --normalize \
    --query topics-qrels/queries.tsv \
    --output-dir runs/faiss/minimax_m2_5 \
    --k 5 --max-iterations 20 --num-threads 4
```

(`--model minimax-m2.5` and `--base-url https://api.example.com/maas/v1`
are picked up from `.env` automatically.)

Outputs `runs/faiss/minimax_m2_5/records.jsonl` (one line per question). Add
`--emit-run-files` to also write native BrowseComp-Plus `run_<ts>.json` files for
the BCP evaluator.

Point at a different **OpenAI-compatible LLM** (e.g. a local vLLM / SGLang) by
overriding the flags:

```bash
python trace/collect_trace.py --searcher-type bm25 --index-path indexes/bm25 \
    --model Qwen/Qwen3-32B --base-url http://localhost:9090/v1 --api-key EMPTY \
    --query topics-qrels/queries.tsv --output-dir runs/bm25/qwen32b
```

Resumable: re-running skips `question_id`s already present in `records.jsonl`.

## 2. 解析 — extract queries / prompts

```bash
# Search workload for the FAISS replayer (preserves waves)
python trace/extract_queries.py --trace runs/faiss/gpt_4_1/records.jsonl \
    --mode search --output runs/faiss/gpt_4_1/queries.json

# LLM-prompt workload for an LLM/KV-cache replayer
python trace/extract_queries.py --trace runs/faiss/gpt_4_1/records.jsonl \
    --mode llm_prompts --output runs/faiss/gpt_4_1/prompts.json
```

`queries.json` carries both a flat `queries` list (AGInf-compatible) and a
`waves` list (parallel-aware).

## 3. 回放 — replay against a FAISS server

Launch a FAISS retrieval server first. Either AGInf's instrumented server
(emits the system trace) or BrowseComp-Plus's own server:

```bash
# BrowseComp-Plus server (protocol: /retrieve)
python searcher/search_r1_server.py --searcher-type faiss \
    --index-path "indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
    --model-name "Qwen/Qwen3-Embedding-8B" --normalize --port 8001
```

Replay (whole wave as one server-side batch — most faithful to "agent fired K in
one turn"):

```bash
python trace/replay_trace.py \
    --queries runs/faiss/gpt_4_1/queries.json \
    --faiss-url http://localhost:8011 \
    --protocol batch_search --parallel-mode batch \
    --rps 4 --top-k 5 \
    --output runs/faiss/gpt_4_1/replay_results.json
```

Options:

| flag | meaning |
|---|---|
| `--protocol batch_search` | AGInf `/api/v1/batch_search` (`queries:[...]`, `session_id`) |
| `--protocol retrieve` | BrowseComp-Plus `/retrieve` (`query`), wave → N concurrent calls |
| `--parallel-mode batch` | a wave = one `batch_search` with all wave queries |
| `--parallel-mode concurrent` | a wave = N concurrent single-query calls (let the server scheduler batch) |
| `--rps` | session arrival rate (Poisson); `<=0` = max burst |
| `--wave-gap-ms` | sleep between waves within a session (mimics LLM decode) |

Verify parallelism reached the server: in the system trace, records of the same
`session_id` in a parallel wave show `batch_timing_us.batch_size > 1`.

## Interop with AGInf-Mem

`records.jsonl` is directly consumable by AGInf-Mem without modification:

```bash
cd ../AGInf-Mem
# our records feed AGInf's own extractor / loadgen / replay
python bench/extract_queries.py --trace .../records.jsonl --format search_r1 --mode search --output q.json
SEARCH_R1_TRACE=.../records.jsonl bash bench/run_budget_sweep.sh --component faiss --workload search_r1
```

(The unmodified AGInf extractor reads the scalar `search_query` fields, so it
sees one query per turn; use *this* directory's `extract_queries.py` to keep the
full parallel waves.) This lets BrowseComp-Plus's ~100K-doc corpus + real
DeepResearch reasoning traces drive AGInf's FAISS / KV-cache budget×RPS
system-level analysis.

## Record schema

See [`trace_schema.py`](trace_schema.py) for the authoritative dataclasses. One
`records.jsonl` line:

```jsonc
{
  "question_id": "q1", "session_id": "sf_q1", "question": "...",
  "answer": "...", "success": true, "num_searches": 3,
  "latency_ms": 323.6, "llm_time_ms": 240.5, "retrieval_time_ms": 83.1,
  "llm_usage": {"prompt_tokens": 183, "completion_tokens": 425,
                "cached_tokens": 158, "prefix_cache_hit_rate": 0.86},
  "trace_turns": [
    {
      "step": "0", "wave_id": 0, "parallel": true,
      "llm_output": "<think>...</think>", "step_llm_time_ms": 120.5,
      "search_query": "who is X",                       // scalar back-compat
      "retrieval_result": "Doc 1(Title: X) ...",
      "information_injected": "<information>...</information>\n<information>...</information>",
      "searches": [                                     // wave-aware
        {"call_id": "c1", "query": "who is X", "k": 5,
         "retrieval_result": "Doc 1(Title: X) ...",
         "docids": ["d1","d2"], "scores": [0.9,0.8], "retrieval_time_ms": 30.1},
        {"call_id": "c2", "query": "who is Y", "k": 5, "...": "..."}
      ]
    }
  ]
}
```
