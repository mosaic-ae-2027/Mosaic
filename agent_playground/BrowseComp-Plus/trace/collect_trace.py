#!/usr/bin/env python3
"""
collect_trace.py — Collect Search-R1 / DeepResearch agent traces on the
BrowseComp-Plus corpus, using an OpenAI client for LLM inference and a local
FAISS index for retrieval, writing AGInf-Mem-compatible ``records.jsonl``.

Design
------
* LLM inference uses the OpenAI **Chat Completions** API (``client.chat.
  completions.create``). Chat Completions returns parallel tool calls as a
  single ``message.tool_calls`` array, which maps cleanly to one "wave" of
  parallel retrieval. ``--base-url`` lets you point at OpenAI or any
  OpenAI-compatible local server (vLLM / SGLang), matching how AGInf-Mem drives
  ``/v1/chat/completions``.
* Retrieval uses the in-process BrowseComp-Plus ``BaseSearcher`` (faiss / bm25 /
  reasonir), so no separate retrieval server is required for collection. Each
  search returns the AGInf ``Doc i(Title: ..) text`` block plus docids/scores.
* Each question becomes one ``records.jsonl`` line with wave-aware
  ``trace_turns`` (see trace_schema.py). Parallel tool calls in one assistant
  turn are preserved as a single turn with ``parallel: true`` and multiple
  ``searches``.

Optionally also emits the native BrowseComp-Plus ``run_<ts>.json`` files
(``--emit-run-files``) so the same collection drives the BCP evaluator.

Usage
-----
    python trace/collect_trace.py \
        --searcher-type faiss \
        --index-path "indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
        --model-name "Qwen/Qwen3-Embedding-8B" --normalize \
        --model gpt-4.1 \
        --query topics-qrels/queries.tsv \
        --output-dir runs/faiss/gpt_4_1 \
        --k 5 --max-iterations 20 --num-threads 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
from tqdm import tqdm

try:  # Load .env (OPENAI_API_KEY / OPENAI_BASE_URL / TRACE_LLM_MODEL) if present.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv optional; env vars still work without it.
    pass

# Make sibling packages importable when run as a script. We add this file's own
# directory (so ``import trace_schema`` works without a ``trace`` package, which
# would otherwise shadow Python's stdlib ``trace`` module) and the repo root (for
# ``search_agent`` / ``searcher``).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from transformers import AutoTokenizer

from search_agent.prompts import format_query
from searcher.searchers import SearcherType
from trace_schema import (
    SearchCall,
    TraceRecord,
    TraceTurn,
    passages_to_string,
    session_id_for,
)


# --------------------------------------------------------------------------- #
# Retrieval                                                                    #
# --------------------------------------------------------------------------- #


PARALLEL_SYSTEM_PROMPT = (
    "You are a deep research agent with a `search` tool. When a question requires "
    "several independent pieces of information, issue ALL the needed search calls "
    "AT ONCE as parallel tool calls in a single turn, instead of one at a time. "
    "Only search sequentially when a later query genuinely depends on an earlier "
    "result. After gathering enough evidence, give your final answer."
)


# Stronger, MANDATORY fan-out/fan-in guidance (vs the softer PARALLEL prompt
# above). Forces the model to decompose the question and retrieve >= 2 queries in
# parallel (fan-out) before synthesizing across them (fan-in). Used by
# --force-fanout, which also defaults parallel_tool_calls=true so the API accepts
# the parallel wave.
FANOUT_SYSTEM_PROMPT = (
    "You are a deep research agent with a `search` tool. Answer by fan-out/fan-in "
    "retrieval, and be efficient with your limited search budget.\n"
    "1. FAN-OUT: On your FIRST turn you MUST decompose the question and issue AT "
    "LEAST TWO `search` calls together as parallel tool calls — one per independent "
    "sub-question, entity, or constraint. Never issue only one search on the first "
    "turn, and never answer before searching.\n"
    "2. FAN-IN: After the parallel results return, cross-reference and combine the "
    "evidence from ALL branches. In your reasoning keep and UPDATE a running "
    "scratchpad of (a) FACTS CONFIRMED so far and (b) SUB-QUESTIONS STILL OPEN, so "
    "you never lose track of your plan across turns. If a follow-up depends on a "
    "combined finding, run more waves — again batching independent lookups into one "
    "parallel turn (>= 2 calls).\n"
    "3. NO REPEATS: Do NOT re-issue a search you already ran, nor a trivial "
    "rephrasing of it (same terms reordered / re-quoted / with a different year or "
    "name guess). If a search did not help, CHANGE STRATEGY — re-decompose, try a "
    "different entity, or broaden/narrow the terms — instead of rephrasing the same "
    "query. Documents shown as '[already retrieved ...]' are ones you have already "
    "seen; do not search again for the same thing.\n"
    "4. KNOW WHEN TO STOP: If one sub-question stays unanswerable after a few "
    "DISTINCT attempts, do NOT loop. Give your best-effort final answer from the "
    "evidence you have and briefly note what stayed uncertain.\n"
    "Whenever two lookups are independent, put them in the SAME parallel turn, never "
    "in consecutive turns."
)

# Injected near the search-budget deadline to force a best-effort answer instead
# of looping to the iteration cap (see --answer-deadline-frac).
ANSWER_DEADLINE_MSG = (
    "You have nearly exhausted your search budget. Do not issue any more searches. "
    "Give your best-effort FINAL answer now using the evidence gathered so far, and "
    "briefly note any sub-question that remained unresolved."
)



class LocalRetriever:
    """In-process retrieval over a BrowseComp-Plus searcher with snippet
    truncation matching the BCP servers."""

    def __init__(self, searcher, snippet_max_tokens: Optional[int], k: int):
        self.searcher = searcher
        self.snippet_max_tokens = snippet_max_tokens
        self.k = k
        self.tokenizer = None
        if snippet_max_tokens and snippet_max_tokens > 0:
            self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    def search(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        kk = k or self.k
        # Thread-safety is the searcher's responsibility (e.g. e5_ivf serializes
        # only its GPU encode and lets faiss search run concurrently). Calling
        # without a blanket lock lets multi-threaded collection overlap retrieval.
        candidates = self.searcher.search(query, kk)

        if self.tokenizer:  # only set when snippet_max_tokens > 0 (see __init__)
            # SHARED per-search budget: the concatenation of ALL k docs of this
            # one search is capped at snippet_max_tokens TOTAL (rank order,
            # top-1 first), instead of up to k*snippet_max_tokens. So a parallel
            # wave of K searches injects ~K*snippet_max_tokens, not K*k*...
            # ponytail: ceiling = lower-ranked docs get truncated to empty when
            # the budget is spent; acceptable since top-1 is most relevant.
            remaining = self.snippet_max_tokens
            for cand in candidates:
                text = cand.get("text", "")
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                take = min(len(tokens), remaining)
                if take < len(tokens):
                    text = self.tokenizer.decode(
                        tokens[:take], skip_special_tokens=True
                    )
                cand["snippet"] = text
                remaining -= take
        else:
            for cand in candidates:
                cand["snippet"] = cand.get("text", "")
        return candidates


def tool_definitions(searcher, k: int, include_get_document: bool) -> List[dict]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": searcher.search_description(k),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string",
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    if include_get_document:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "get_document",
                    "description": searcher.get_document_description(),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "docid": {
                                "type": "string",
                                "description": "Document ID to retrieve",
                            }
                        },
                        "required": ["docid"],
                        "additionalProperties": False,
                    },
                },
            }
        )
    return tools


# --------------------------------------------------------------------------- #
# Per-question agent loop                                                      #
# --------------------------------------------------------------------------- #


def _tool_result_payload(
    candidates: List[Dict[str, Any]], seen_docids: Optional[Dict[str, int]] = None
) -> str:
    """JSON string returned to the model as the tool result (BCP-style:
    docid/score/snippet). If ``seen_docids`` is given, docs already returned
    earlier in the session are collapsed to a short marker instead of their full
    snippet — this cuts the redundant-retrieval context blow-up and signals the
    model it is re-treading ground."""
    results = []
    for cand in candidates:
        docid = cand["docid"]
        if seen_docids is not None and docid in seen_docids:
            results.append(
                {"docid": docid,
                 "snippet": f"[already retrieved in step {seen_docids[docid]}; omitted]"}
            )
            continue
        entry = {"docid": docid, "snippet": cand.get("snippet", "")}
        if cand.get("score") is not None:
            entry["score"] = cand["score"]
        results.append(entry)
    return json.dumps(results, ensure_ascii=False, indent=2)


def process_question(
    *,
    question_id: str,
    question: str,
    client: openai.OpenAI,
    model: str,
    retriever: LocalRetriever,
    tools: List[dict],
    query_template: Optional[str],
    system_prompt: Optional[str],
    temperature: Optional[float],
    max_tokens: int,
    max_iterations: int,
    ground_truth: Optional[str],
    parallel_tool_calls: Optional[bool] = None,
    refeed_reasoning: bool = True,
    dedup_seen_docs: bool = True,
    answer_deadline_frac: float = 0.85,
) -> TraceRecord:
    formatted = format_query(question, query_template)
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": formatted})

    trace_turns: List[TraceTurn] = []
    total_llm_ms = 0.0
    total_retr_ms = 0.0
    num_searches = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    answer = ""
    success = False
    seen_docids: Dict[str, int] = {}  # docid -> step first seen (redundant-retrieval guard)
    deadline_wave = (
        max(1, int(max_iterations * answer_deadline_frac))
        if answer_deadline_frac and answer_deadline_frac > 0
        else None
    )
    deadline_sent = False

    for wave_id in range(max_iterations):
        # Soft deadline: near the budget, force a best-effort answer (no more tools)
        # instead of looping to the cap.
        force_answer = deadline_wave is not None and wave_id >= deadline_wave
        if force_answer and not deadline_sent:
            messages.append({"role": "user", "content": ANSWER_DEADLINE_MSG})
            deadline_sent = True

        create_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # At the deadline, DROP tools entirely (more robust than tool_choice="none",
        # which some OpenAI-compatible servers ignore) so the model must answer now.
        if not force_answer:
            create_kwargs["tools"] = tools
            create_kwargs["tool_choice"] = "auto"
            if parallel_tool_calls is not None:
                create_kwargs["parallel_tool_calls"] = parallel_tool_calls
        if temperature is not None and not model.lower().startswith("o"):
            create_kwargs["temperature"] = temperature

        t0 = time.monotonic()
        response = client.chat.completions.create(**create_kwargs)
        step_llm_ms = (time.monotonic() - t0) * 1000.0
        total_llm_ms += step_llm_ms

        usage = getattr(response, "usage", None)
        if usage:
            prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens += getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached_tokens += getattr(details, "cached_tokens", 0) or 0

        choice = response.choices[0]
        msg = choice.message
        assistant_text = msg.content or ""
        # DeepSeek reasoning models return the chain-of-thought in a separate
        # reasoning_content field; for tool-call turns it MUST be fed back in the
        # context (per DeepSeek docs) so the agent keeps its plan across turns.
        reasoning = (getattr(msg, "reasoning_content", None) or "") if refeed_reasoning else ""
        tool_calls = list(msg.tool_calls or [])

        # BFCL-style: record the tool calls as first-class per-turn OUTPUT
        # (name + arguments), plus THIS call's token usage. On tool-call turns
        # msg.content (-> llm_output) is empty because the model's output IS the
        # tool call; without this the turn's real generation would be lost.
        tc_records = [
            {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
            for tc in tool_calls
        ]
        turn_usage: Dict[str, Any] = {}
        if usage:
            _details = getattr(usage, "prompt_tokens_details", None)
            turn_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "cached_tokens": (getattr(_details, "cached_tokens", 0) or 0)
                if _details is not None else 0,
            }

        # Append the assistant message verbatim to preserve tool_call ids.
        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_text}
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        # No tool calls => final answer turn; record and stop.
        if not tool_calls:
            trace_turns.append(
                TraceTurn(
                    step=str(wave_id),
                    wave_id=wave_id,
                    parallel=False,
                    llm_output=assistant_text,
                    step_llm_time_ms=step_llm_ms,
                    reasoning=reasoning,
                    searches=[],
                    tool_calls=tc_records,
                    usage=turn_usage,
                )
            )
            answer = assistant_text.strip()
            success = bool(answer) and choice.finish_reason in ("stop", "length", None)
            break

        # Execute every tool call in this wave (parallel retrieval).
        wave_cache: Dict[str, List[Dict[str, Any]]] = {}  # within-wave dedup
        search_calls: List[SearchCall] = []
        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}

            if name == "search":
                q = str(args.get("query", "")).strip()
                if not q:
                    # Empty-query guard: don't run/count a blank search.
                    messages.append({
                        "role": "tool", "tool_call_id": tc.id,
                        "content": json.dumps({"error": "empty query; provide a non-empty search term"}),
                    })
                    continue
                if q in wave_cache:
                    # Byte-identical query already fired in THIS wave: reuse, no
                    # re-retrieval (kills the within-wave padding cost).
                    candidates = wave_cache[q]
                    tr_ms = 0.0
                else:
                    tr0 = time.monotonic()
                    candidates = retriever.search(q)
                    tr_ms = (time.monotonic() - tr0) * 1000.0
                    total_retr_ms += tr_ms
                    wave_cache[q] = candidates
                num_searches += 1

                rendered = passages_to_string(candidates)
                docids = [str(c["docid"]) for c in candidates]
                scores = [
                    float(c["score"]) for c in candidates if c.get("score") is not None
                ]
                tool_result = _tool_result_payload(
                    candidates, seen_docids if dedup_seen_docs else None
                )
                # Mark these docs as seen AFTER building this payload, so the first
                # occurrence shows full text and later ones collapse to a marker.
                for d in docids:
                    seen_docids.setdefault(d, wave_id)
                search_calls.append(
                    SearchCall(
                        call_id=tc.id,
                        query=q,
                        k=retriever.k,
                        retrieval_result=rendered,
                        docids=docids,
                        scores=scores,
                        retrieval_time_ms=round(tr_ms, 3),
                    )
                )
            elif name == "get_document":
                docid = str(args.get("docid", ""))
                tr0 = time.monotonic()
                doc = retriever.searcher.get_document(docid)
                total_retr_ms += (time.monotonic() - tr0) * 1000.0
                tool_result = json.dumps(
                    doc if doc is not None else {"error": f"docid '{docid}' not found"},
                    ensure_ascii=False,
                )
            else:
                tool_result = json.dumps({"error": f"unknown tool: {name}"})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result,
                }
            )

        trace_turns.append(
            TraceTurn(
                step=str(wave_id),
                wave_id=wave_id,
                parallel=len(search_calls) > 1,
                llm_output=assistant_text,
                step_llm_time_ms=step_llm_ms,
                reasoning=reasoning,
                searches=search_calls,
                tool_calls=tc_records,
                usage=turn_usage,
            )
        )

    record = TraceRecord(
        question_id=str(question_id),
        session_id=session_id_for(str(question_id)),
        question=question,
        answer=answer,
        ground_truth=ground_truth,
        success=success,
        is_replay=False,
        num_searches=num_searches,
        latency_ms=total_llm_ms + total_retr_ms,
        llm_time_ms=total_llm_ms,
        retrieval_time_ms=total_retr_ms,
        llm_usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "prefix_cache_hit_rate": (cached_tokens / prompt_tokens)
            if prompt_tokens
            else 0.0,
        },
        timestamp=time.time(),
        trace_turns=trace_turns,
    )
    return record


# --------------------------------------------------------------------------- #
# BCP run_*.json emission (optional, for the BCP evaluator)                    #
# --------------------------------------------------------------------------- #


def record_to_bcp_run(record: TraceRecord, model: str, out_dir: str) -> Dict[str, Any]:
    normalized: List[Dict[str, Any]] = []
    retrieved: List[str] = []
    seen = set()
    for turn in record.trace_turns:
        if turn.searches:
            for s in turn.searches:
                normalized.append(
                    {
                        "type": "tool_call",
                        "tool_name": "search",
                        "arguments": {"query": s.query},
                        "output": s.retrieval_result,
                    }
                )
                for d in s.docids:
                    if d not in seen:
                        seen.add(d)
                        retrieved.append(d)
        elif turn.llm_output:
            normalized.append(
                {
                    "type": "output_text",
                    "tool_name": None,
                    "arguments": None,
                    "output": turn.llm_output,
                }
            )
    return {
        "metadata": {"model": model, "output_dir": out_dir},
        "query_id": record.question_id,
        "tool_call_counts": {"search": record.num_searches},
        "status": "completed" if record.success else "incomplete",
        "retrieved_docids": retrieved,
        "result": normalized,
    }


# --------------------------------------------------------------------------- #
# Dataset driver                                                               #
# --------------------------------------------------------------------------- #


def load_queries(path: str) -> List[tuple[str, str]]:
    queries: List[tuple[str, str]] = []
    if path.endswith(".tsv"):
        import csv

        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) < 2:
                    continue
                queries.append((row[0].strip(), row[1].strip()))
    else:
        queries.append(("1", path))
    return queries


def load_existing(records_path: Path) -> List[Dict[str, Any]]:
    """Load previously-collected records for resume.

    Reads the default JSON-array format (``records.json``); tolerantly falls
    back to legacy JSONL (one object per line) so older runs can still be
    resumed. Returns the list of record dicts (empty if missing/unparsable)."""
    if not records_path.exists():
        return []
    text = records_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except json.JSONDecodeError:
        pass
    # Legacy JSONL fallback: one JSON object per line.
    records: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _atomic_write_json(records_path: Path, records: List[Dict[str, Any]]) -> None:
    """Write the full records list as a single JSON array, atomically (temp file
    + rename) so an interrupted run never leaves a half-written / corrupt file.

    Called after every completed record, so ``records.json`` is always valid and
    resume-able mid-run (the JSON-array analogue of appending a JSONL line)."""
    tmp = records_path.with_name(records_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(tmp, records_path)


def main():
    parser = argparse.ArgumentParser(
        description="Collect AGInf-Mem-format Search-R1 traces with OpenAI + local FAISS."
    )
    parser.add_argument("--query", default="topics-qrels/queries.tsv",
                        help="TSV (id<tab>question) or a single question string.")
    parser.add_argument("--output-dir", default="runs/faiss/trace_collect")
    parser.add_argument("--records-file", default="records.json",
                        help="Trace filename inside --output-dir (default: records.json, "
                             "written as a single JSON array). A legacy .jsonl file is "
                             "still read back for resume, but new output is JSON.")
    parser.add_argument("--emit-run-files", action="store_true",
                        help="Also write native BCP run_<ts>.json files.")
    parser.add_argument("--num-sessions", type=int, default=None,
                        help="Collect at most this many questions/sessions (default: all).")
    parser.add_argument("--seed", type=int, default=2026,
                        help="RNG seed for deterministic session sampling when --num-sessions set.")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle queries before applying --num-sessions (else take first N).")

    # LLM (OpenAI client). Defaults fall back to .env / environment.
    parser.add_argument("--model", default=os.getenv("TRACE_LLM_MODEL", "gpt-4.1"),
                        help="LLM model name (default from TRACE_LLM_MODEL env or gpt-4.1).")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"),
                        help="OpenAI-compatible base URL (default from OPENAI_BASE_URL env).")
    parser.add_argument("--api-key", default=None,
                        help="API key; falls back to OPENAI_API_KEY env (or 'EMPTY').")
    parser.add_argument("--max-tokens", type=int, default=131072,
                        help="Per-turn output budget. Reasoning models (deepseek-v4, "
                             "max_output_length 393k, context 1M) spend this on "
                             "reasoning_content too; keep it very high (default 128k) "
                             "so a turn never burns the whole budget thinking and "
                             "emits nothing. Billing is on actual output, not the cap.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--system", default=None,
                        help="System prompt. Use --encourage-parallel for a built-in "
                             "parallel-search system prompt.")
    parser.add_argument("--encourage-parallel", action="store_true",
                        help="Prepend a system prompt that tells the model to issue "
                             "independent searches as parallel tool calls in one turn.")
    parser.add_argument("--force-fanout", action="store_true",
                        help="Prepend a MANDATORY fan-out/fan-in system prompt (first "
                             "turn must issue >=2 parallel searches, then synthesize). "
                             "Also defaults --parallel-tool-calls to true. Overrides "
                             "--encourage-parallel; --system still wins if given.")
    parser.add_argument("--parallel-tool-calls", dest="parallel_tool_calls",
                        action="store_true", default=None,
                        help="Send parallel_tool_calls=true to the API (allow parallel waves).")
    parser.add_argument("--no-parallel-tool-calls", dest="parallel_tool_calls",
                        action="store_false",
                        help="Send parallel_tool_calls=false (force one tool call per turn).")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--num-threads", type=int, default=1)
    # Flow optimizations (default ON; flags below disable for A/B).
    parser.add_argument("--no-refeed-reasoning", dest="refeed_reasoning",
                        action="store_false", default=True,
                        help="Do NOT capture/re-feed reasoning_content across turns "
                             "(default: re-feed, per DeepSeek tool-call convention).")
    parser.add_argument("--no-dedup-seen-docs", dest="dedup_seen_docs",
                        action="store_false", default=True,
                        help="Do NOT collapse already-retrieved docs to a marker "
                             "(default: collapse, to cut redundant-retrieval context).")
    parser.add_argument("--answer-deadline-frac", type=float, default=0.85,
                        help="Force a best-effort answer once this fraction of "
                             "--max-iterations is reached (0 disables). Default 0.85.")
    parser.add_argument(
        "--query-template",
        choices=[
            "QUERY_TEMPLATE",
            "QUERY_TEMPLATE_NO_GET_DOCUMENT",
            "QUERY_TEMPLATE_NO_GET_DOCUMENT_NO_CITATION",
            "QUERY_TEMPLATE_PARALLEL",
        ],
        default="QUERY_TEMPLATE_NO_GET_DOCUMENT",
    )

    # Retrieval
    parser.add_argument("--searcher-type", choices=SearcherType.get_choices(),
                        required=True)
    parser.add_argument("--snippet-max-tokens", type=int, default=512,
                        help="Per-SEARCH total snippet budget (tokens): the "
                             "concatenation of that search's k docs is capped at "
                             "this (rank order, top-1 first). So a wave of K "
                             "parallel searches injects ~K*<this>, not K*k*<this>.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--get-document", action="store_true")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--hf-home", default=None)

    temp_args, _ = parser.parse_known_args()
    searcher_class = SearcherType.get_searcher_class(temp_args.searcher_type)
    searcher_class.parse_args(parser)
    args = parser.parse_args()

    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = args.hf_token
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / args.records_file

    # OpenAI client (supports local OpenAI-compatible servers via --base-url).
    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
    client_kwargs: Dict[str, Any] = {"api_key": api_key, "max_retries": 6, "timeout": 600.0}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = openai.OpenAI(**client_kwargs)

    print(f"Loading {args.searcher_type} searcher ...")
    searcher = searcher_class(args)
    retriever = LocalRetriever(searcher, args.snippet_max_tokens, args.k)
    tools = tool_definitions(searcher, args.k, args.get_document)

    # Resolve the system prompt: explicit --system wins; else --force-fanout
    # (mandatory fan-out) beats --encourage-parallel (soft nudge).
    effective_system = args.system
    if effective_system is None:
        if args.force_fanout:
            effective_system = FANOUT_SYSTEM_PROMPT
        elif args.encourage_parallel:
            effective_system = PARALLEL_SYSTEM_PROMPT

    # Fan-out needs the API to accept parallel tool calls; enable it unless the
    # user set an explicit --parallel-tool-calls / --no-parallel-tool-calls.
    if args.force_fanout and args.parallel_tool_calls is None:
        args.parallel_tool_calls = True

    queries = load_queries(args.query)

    # Deterministically pick the session subset from the FULL query list (before
    # the already-done filter) so resumption keeps the same 500 questions.
    if args.num_sessions is not None and args.num_sessions < len(queries):
        if args.shuffle:
            import random as _random

            _random.Random(args.seed).shuffle(queries)
        queries = queries[: args.num_sessions]
        print(f"Selected {len(queries)} sessions "
              f"(shuffle={args.shuffle}, seed={args.seed}).")

    all_records = load_existing(records_path)
    done = {str(r["question_id"]) for r in all_records if r.get("question_id") is not None}
    remaining = [(qid, q) for qid, q in queries if str(qid) not in done]
    print(f"{len(queries)} queries, {len(done)} already done, {len(remaining)} remaining.")

    write_lock = threading.Lock()

    def run_one(qid: str, qtext: str):
        record = process_question(
            question_id=qid,
            question=qtext,
            client=client,
            model=args.model,
            retriever=retriever,
            tools=tools,
            query_template=args.query_template,
            system_prompt=effective_system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_iterations=args.max_iterations,
            ground_truth=None,
            parallel_tool_calls=args.parallel_tool_calls,
            refeed_reasoning=args.refeed_reasoning,
            dedup_seen_docs=args.dedup_seen_docs,
            answer_deadline_frac=args.answer_deadline_frac,
        )
        with write_lock:
            all_records.append(record.to_dict())
            _atomic_write_json(records_path, all_records)
            if args.emit_run_files:
                run_obj = record_to_bcp_run(record, args.model, str(out_dir))
                ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
                run_path = out_dir / f"run_{ts}_{qid}.json"
                with run_path.open("w", encoding="utf-8") as f:
                    json.dump(run_obj, f, ensure_ascii=False, indent=2)
        return qid

    if args.num_threads <= 1:
        for qid, qtext in tqdm(remaining, desc="Collecting"):
            try:
                run_one(qid, qtext)
            except Exception as e:
                print(f"[Error] qid={qid}: {e}")
    else:
        with ThreadPoolExecutor(max_workers=args.num_threads) as ex, tqdm(
            total=len(remaining), desc="Collecting"
        ) as pbar:
            futs = {ex.submit(run_one, qid, q): qid for qid, q in remaining}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[Error] qid={futs[fut]}: {e}")
                finally:
                    pbar.update(1)

    print(f"Done. Traces written to {records_path}")


if __name__ == "__main__":
    main()
