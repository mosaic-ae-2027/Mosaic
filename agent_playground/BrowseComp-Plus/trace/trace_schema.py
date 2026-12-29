"""
trace_schema.py — Shared schema + helpers for BrowseComp-Plus trace collection
and replay, aligned with the AGInf-Mem Search-R1 ``records.jsonl`` format.

Two layers exist (do not conflate):

  (1) AGENT trace (this module): one JSON object per question/session, written
      to ``records.jsonl``. Each line carries ``trace_turns`` describing the
      agent's interleaved reasoning + retrieval. This is what AGInf-Mem's
      ``bench/extract_queries.py`` reads to build replay workloads.

  (2) SYSTEM trace: the per-request FAISS server records (trace_id, latency_us,
      batch_timing_us, scheduler{}, search{probed_list_ids}) that AGInf's
      instrumented FAISS server emits while serving replayed load. That layer is
      produced by the FAISS server, NOT here — the replayer only generates the
      HTTP load that causes it.

Schema of one ``records.jsonl`` line (agent trace), with a wave-aware extension
for parallel retrieval (multiple tool calls emitted in a single LLM turn):

    {
      "question_id": str,
      "session_id": str,            # e.g. "sf_<question_id>"; groups all turns
      "question": str,
      "ground_truth": str | null,
      "answer": str,
      "success": bool,
      "is_replay": false,
      "num_searches": int,          # total search tool calls across all turns
      "latency_ms": float,
      "llm_time_ms": float,
      "retrieval_time_ms": float,
      "llm_usage": {                # for kvcached llm_prompts replay
        "prompt_tokens": int, "completion_tokens": int,
        "cached_tokens": int, "prefix_cache_hit_rate": float
      },
      "timestamp": float,
      "trace_turns": [
        {
          "step": str,                 # "0", "1", ... (AGInf uses strings)
          "wave_id": int,              # parallel wave index (== turn index here)
          "parallel": bool,            # True when this turn fired >1 search
          "llm_output": str,           # full assistant text for this turn
          "step_llm_time_ms": float,   # LLM decode time for this turn
          # --- AGInf back-compat scalar fields (mirror searches[0]) ---
          "search_query": str | null,
          "retrieval_result": str | null,
          "information_injected": str | null,
          # --- wave-aware extension: all searches in this turn ---
          "searches": [
            {
              "call_id": str,
              "query": str,
              "k": int,
              "retrieval_result": str,   # "Doc i(Title: ..) text\n..."
              "docids": [str],
              "scores": [float],
              "retrieval_time_ms": float
            }
          ]
        }
      ]
    }

The scalar ``search_query`` / ``retrieval_result`` / ``information_injected``
fields make every record readable by the *unmodified* AGInf extractor; the
``searches`` list + ``wave_id`` / ``parallel`` preserve true parallelism for the
wave-aware extractor and replayer shipped alongside this module.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# Passage formatting (matches AGInf-Mem's _passages2string + BCP server split) #
# --------------------------------------------------------------------------- #


def split_title_text(passage_text: str) -> tuple[str, str]:
    """Split a raw corpus passage into (title, text).

    Mirrors ``search_r1_server.format_results_for_api``: handle a
    ``---\\ntitle:`` YAML-style front matter, else treat the first line as the
    title and the remainder as the body.
    """
    if passage_text.startswith("---\ntitle:"):
        title = passage_text.split("\n")[1].strip('"')[7:]
        text = "\n".join(passage_text.split("\n")[2:])
    else:
        lines = passage_text.split("\n")
        title = lines[0].strip('"') if lines else ""
        text = "\n".join(lines[1:]) if len(lines) > 1 else ""
    return title, text


def passages_to_string(candidates: List[Dict[str, Any]]) -> str:
    """Render searcher candidates as the ``Doc i(Title: ..) text`` block used by
    Search-R1 / AGInf-Mem (the ``retrieval_result`` field)."""
    out = ""
    for idx, cand in enumerate(candidates):
        # Candidates may already carry an explicit title, else derive from text.
        if cand.get("title") is not None:
            title = cand["title"]
            text = cand.get("snippet") or cand.get("text") or ""
        else:
            raw = cand.get("snippet") or cand.get("text") or ""
            title, text = split_title_text(raw)
        out += f"Doc {idx + 1}(Title: {title}) {text}\n"
    return out


# --------------------------------------------------------------------------- #
# Dataclasses                                                                  #
# --------------------------------------------------------------------------- #


@dataclass
class SearchCall:
    call_id: str
    query: str
    k: int
    retrieval_result: str
    docids: List[str] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    retrieval_time_ms: float = 0.0


@dataclass
class TraceTurn:
    step: str
    wave_id: int
    parallel: bool
    llm_output: str
    step_llm_time_ms: float = 0.0
    reasoning: str = ""  # model's reasoning_content this turn (DeepSeek thinking)
    searches: List[SearchCall] = field(default_factory=list)
    # BFCL-style: the model's ACTION output this turn (the tool calls it emitted),
    # as [{"id","name","arguments"}] in call order (a parallel wave -> multiple).
    # On tool-call turns llm_output is empty, so this is where the real output lives.
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    # Per-turn (per-LLM-call) token usage: {prompt_tokens, completion_tokens, cached_tokens}.
    usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        first = self.searches[0] if self.searches else None
        info = None
        if self.searches:
            info = "\n".join(
                f"<information>{s.retrieval_result}</information>"
                for s in self.searches
            )
        d: Dict[str, Any] = {
            "step": self.step,
            "wave_id": self.wave_id,
            "parallel": self.parallel,
            "llm_output": self.llm_output,
            "reasoning": self.reasoning,
            "step_llm_time_ms": round(self.step_llm_time_ms, 3),
            # AGInf back-compat scalars (mirror the first search in the wave)
            "search_query": first.query if first else None,
            "retrieval_result": first.retrieval_result if first else None,
            "information_injected": info,
            # wave-aware extension
            "searches": [asdict(s) for s in self.searches],
            # BFCL-style action record + per-turn usage (a tool call IS output)
            "tool_calls": self.tool_calls,
            "usage": self.usage,
        }
        return d


@dataclass
class TraceRecord:
    question_id: str
    session_id: str
    question: str
    answer: str = ""
    ground_truth: Optional[str] = None
    success: bool = False
    is_replay: bool = False
    num_searches: int = 0
    latency_ms: float = 0.0
    llm_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    llm_usage: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0
    trace_turns: List[TraceTurn] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "session_id": self.session_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "answer": self.answer,
            "success": self.success,
            "is_replay": self.is_replay,
            "num_searches": self.num_searches,
            "latency_ms": round(self.latency_ms, 3),
            "llm_time_ms": round(self.llm_time_ms, 3),
            "retrieval_time_ms": round(self.retrieval_time_ms, 3),
            "llm_usage": self.llm_usage,
            "timestamp": self.timestamp,
            "trace_turns": [t.to_dict() for t in self.trace_turns],
        }

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def session_id_for(question_id: str) -> str:
    """Deterministic AGInf-style session id from a question id."""
    return f"sf_{question_id}"
