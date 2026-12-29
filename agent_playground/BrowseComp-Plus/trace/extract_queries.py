#!/usr/bin/env python3
"""
extract_queries.py — Wave-aware query/prompt extractor for BrowseComp-Plus
traces, output-compatible with AGInf-Mem's ``bench/extract_queries.py``.

Reads ``records.jsonl`` (produced by trace/collect_trace.py, or any AGInf
Search-R1 trace) and emits either:

  * mode=search       — per-session search query lists for the FAISS replayer.
  * mode=llm_prompts   — per-session chat prompts for the KVCached/LLM replayer.

Compared to the upstream AGInf extractor, this version is **wave-aware**: when a
turn fired multiple parallel searches (``searches`` length > 1 / ``parallel:
true``), all of them are preserved and grouped into a "wave". Output therefore
carries BOTH:

  * ``queries``: flat list (back-compatible with AGInf faiss_loadgen), and
  * ``waves``:   list of waves, each a list of queries fired in parallel.

Per-turn reads (each tolerant to scalar-only AGInf records):
  * wave queries: turn["searches"][*]["query"], else [turn["search_query"]]
  * llm prompts:  turn["llm_output"], turn["searches"][*]["retrieval_result"]
                  (else turn["retrieval_result"] / turn["information_injected"])

Usage:
    python trace/extract_queries.py --trace records.jsonl --mode search \
        --output queries.json
    python trace/extract_queries.py --trace records.jsonl --mode llm_prompts \
        --output prompts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _iter_records(trace_path: str):
    """Yield records from a .jsonl file (one obj/line) or a .json array/obj."""
    text = Path(trace_path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        for rec in json.loads(text):
            yield rec
        return
    if stripped.startswith("{") and "\n" not in stripped.strip():
        yield json.loads(text)
        return
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _turn_queries(turn: Dict[str, Any]) -> List[str]:
    """All search queries fired in this turn (wave), in order."""
    searches = turn.get("searches")
    if isinstance(searches, list) and searches:
        return [str(s.get("query", "")) for s in searches if s.get("query")]
    sq = turn.get("search_query")
    return [str(sq)] if sq else []


def _turn_information(turn: Dict[str, Any]) -> List[str]:
    """Retrieval-result strings injected back to the LLM for this turn."""
    searches = turn.get("searches")
    if isinstance(searches, list) and searches:
        infos = [str(s.get("retrieval_result", "")) for s in searches]
        return [i for i in infos if i]
    info = turn.get("retrieval_result") or turn.get("information_injected")
    return [str(info)] if info else []


def extract_search(records) -> Dict[str, Any]:
    sessions = []
    total_queries = 0
    total_waves = 0
    for rec in records:
        sid = rec.get("session_id", rec.get("question_id", ""))
        question = rec.get("question", "")
        turns = rec.get("trace_turns", [])

        flat: List[Dict[str, Any]] = []
        waves: List[Dict[str, Any]] = []
        for turn in turns:
            qs = _turn_queries(turn)
            if not qs:
                continue
            step = turn.get("step", len(waves))
            wave_id = turn.get("wave_id", len(waves))
            wave_qs = []
            for q in qs:
                flat.append({"session_id": sid, "step": step, "query": q})
                wave_qs.append(q)
                total_queries += 1
            waves.append(
                {
                    "session_id": sid,
                    "wave_id": wave_id,
                    "step": step,
                    "parallel": bool(turn.get("parallel", len(wave_qs) > 1)),
                    "queries": wave_qs,
                }
            )
            total_waves += 1

        if flat:
            sessions.append(
                {
                    "session_id": sid,
                    "question": question,
                    "queries": flat,
                    "waves": waves,
                }
            )

    return {
        "format": "search_r1",
        "mode": "search",
        "num_sessions": len(sessions),
        "total_queries": total_queries,
        "total_waves": total_waves,
        "sessions": sessions,
    }


def extract_llm_prompts(records) -> Dict[str, Any]:
    sessions = []
    total_prompts = 0
    for rec in records:
        sid = rec.get("session_id", rec.get("question_id", ""))
        question = rec.get("question", "")
        turns = rec.get("trace_turns", [])
        usage = rec.get("llm_usage", {}) or {}

        prompts: List[Dict[str, Any]] = []
        context_parts: List[str] = []
        for turn in turns:
            step = turn.get("step", len(prompts))
            llm_output = turn.get("llm_output", "")

            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ]
            if context_parts:
                messages[1]["content"] = question + "\n\n" + "\n".join(context_parts)

            max_tokens = min((usage.get("completion_tokens", 2048) or 2048) + 64, 4096)
            prompts.append(
                {
                    "session_id": sid,
                    "step": step,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "expected_output": str(llm_output)[:200],
                }
            )
            total_prompts += 1

            # Accumulate this turn's (possibly parallel) retrieval context.
            for info in _turn_information(turn):
                context_parts.append(f"<information>{info[:500]}</information>")

        if prompts:
            sessions.append(
                {"session_id": sid, "question": question, "llm_prompts": prompts}
            )

    return {
        "format": "search_r1",
        "mode": "llm_prompts",
        "num_sessions": len(sessions),
        "total_prompts": total_prompts,
        "sessions": sessions,
    }


def main():
    parser = argparse.ArgumentParser(description="Wave-aware trace query extractor")
    parser.add_argument("--trace", required=True, help="records.jsonl (or .json)")
    parser.add_argument("--mode", default="search",
                        choices=["search", "llm_prompts"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    records = list(_iter_records(args.trace))
    if args.mode == "search":
        out = extract_search(records)
    else:
        out = extract_llm_prompts(records)
    out["source"] = args.trace

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    if args.mode == "search":
        print(
            f"Extracted {out['total_queries']} queries in {out['total_waves']} waves "
            f"from {out['num_sessions']} sessions -> {args.output}"
        )
    else:
        print(
            f"Extracted {out['total_prompts']} prompts from {out['num_sessions']} "
            f"sessions -> {args.output}"
        )


if __name__ == "__main__":
    main()
