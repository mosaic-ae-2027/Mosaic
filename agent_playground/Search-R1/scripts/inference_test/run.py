#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from tqdm.auto import tqdm


STOP_SEQUENCES: Tuple[str, ...] = ("</search>", " </search>", "</search>\n", " </search>\n")
_TAG_NAMES: Tuple[str, ...] = ("think", "search", "information", "answer")
_KNOWN_TAGS: Tuple[str, ...] = tuple(t for name in _TAG_NAMES for t in (f"<{name}>", f"</{name}>"))

# NOTE: Support both <search>...</search> and [search]...[/search] formats
# The trace data may contain [search] format from older recordings
_RE_SEARCH = re.compile(r"<search>(.*?)</search>", re.DOTALL)
_RE_SEARCH_SQUARE = re.compile(r"\[search\](.*?)\[/search\]", re.DOTALL)
_RE_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

SYSTEM_INSTRUCTION_V1 = (
    "Answer the given question.\n"
    "You must conduct reasoning inside <think> and </think> first every time you get new information.\n"
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>.\n"
    "You can search as many times as you want.\n"
    "If you find no further external knowledge needed, provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>."
)

# A stricter instruction that reduces "simulated searching" (hallucinating results without emitting <search>).
SYSTEM_INSTRUCTION_V2 = (
    "You are a retrieval-augmented QA agent.\n"
    "You must conduct reasoning inside <think>...</think> every time you get new information.\n"
    "To search, you MUST output exactly one XML block: <search> your query </search>.\n"
    "Do NOT write things like \"I will search\" / \"Searching...\" unless you actually output <search>...</search>.\n"
    "You will receive real search results in the next user message inside <information>...</information>.\n"
    "NEVER invent or assume any search results.\n"
    "If the question is a real-world fact question (people, places, dates, movies, organizations, etc.), "
    "prefer searching over guessing. For this benchmark, assume most questions require search.\n"
    "When you are ready to answer, output only: <answer> ... </answer>.\n"
)


def _system_instruction(prompt_version: str) -> str:
    v = (prompt_version or "v1").strip().lower()
    if v == "v2":
        return SYSTEM_INSTRUCTION_V2
    return SYSTEM_INSTRUCTION_V1


def _ensure_no_proxy_env() -> None:
    default = "127.0.0.1,localhost,0.0.0.0,::1"
    if not os.getenv("NO_PROXY") and not os.getenv("no_proxy"):
        os.environ["NO_PROXY"] = default
        os.environ["no_proxy"] = default
        return
    if os.getenv("NO_PROXY") and not os.getenv("no_proxy"):
        os.environ["no_proxy"] = os.environ["NO_PROXY"]
    if os.getenv("no_proxy") and not os.getenv("NO_PROXY"):
        os.environ["NO_PROXY"] = os.environ["no_proxy"]


def _ensure_question_mark(question: str) -> str:
    q = (question or "").strip()
    if not q:
        return q
    return q if q.endswith("?") else (q + "?")


def _check_answer_correctness(predicted: str, ground_truth: str) -> bool:
    if not predicted or not ground_truth:
        return False
    pred = predicted.lower().strip()
    gt = ground_truth.lower().strip()
    if pred == gt:
        return True
    if pred in gt or gt in pred:
        return True
    return False


def _fix_unclosed_tag(text: str, *, tag_name: str) -> str:
    t = str(text or "")
    open_tag = f"<{tag_name}>"
    close_tag = f"</{tag_name}>"

    last_open = t.rfind(open_tag)
    if last_open < 0:
        return t

    last_close = t.rfind(close_tag)
    if last_close > last_open:
        return t

    after_open = last_open + len(open_tag)
    insert_pos = len(t)
    for tag in _KNOWN_TAGS + (open_tag,):
        p = t.find(tag, after_open) if tag != open_tag else t.find(tag, after_open)
        if p != -1:
            insert_pos = min(insert_pos, p)
    return t[:insert_pos] + close_tag + t[insert_pos:]


def _fix_unclosed_tags(text: str) -> str:
    t = str(text or "")
    for name in _TAG_NAMES:
        t = _fix_unclosed_tag(t, tag_name=name)
    return t


# NOTE: no-thinking replay: strip <think>...</think> blocks from the
# recorded llm_output so constrained decoding targets the answer/search part only.
# Idempotent; safe on text that contains no <think> tag.
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").lstrip()


def _extract_search_query(text: str) -> Optional[str]:
    # NOTE: Support both <search> and [search] formats
    matches = _RE_SEARCH.findall(text or "")
    if matches:
        return str(matches[-1]).strip()
    # Fallback to [search]...[/search] format for legacy trace data
    matches = _RE_SEARCH_SQUARE.findall(text or "")
    if matches:
        return str(matches[-1]).strip()
    return None


def _extract_answer(text: str) -> Optional[str]:
    matches = _RE_ANSWER.findall(text or "")
    if matches:
        return str(matches[-1]).strip()
    return None


def _extract_func_call_name(text: str) -> Optional[str]:
    """Extract the primary action from model output for continuum tracking."""
    t = str(text or "")
    if "<search>" in t:
        return "search"
    if "<answer>" in t:
        return "answer"
    return None


def _quantile(values_sorted: List[float], q: float) -> Optional[float]:
    if not values_sorted:
        return None
    if len(values_sorted) == 1:
        return float(values_sorted[0])
    q = min(1.0, max(0.0, float(q)))
    pos = (len(values_sorted) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(values_sorted[lo])
    w = pos - lo
    return float(values_sorted[lo] * (1.0 - w) + values_sorted[hi] * w)


def _compute_phase_metrics(
    records: List[Dict[str, Any]],
    start_idx: int,
    end_idx: int,
) -> Dict[str, Any]:
    """Compute throughput, latency, and prefix cache metrics for a slice of records.

    Args:
        records: Sorted by request_index (arrival order).
        start_idx: Inclusive start index into the records list.
        end_idx: Exclusive end index into the records list.

    Returns:
        Dict with count, throughput_rps, latency_ms, and prefix_cache fields.
    """
    if start_idx >= end_idx:
        return {"count": 0}

    phase = records[start_idx:end_idx]
    count = len(phase)

    # Latency
    lats = sorted(
        float(r.get("latency_ms") or 0.0)
        for r in phase
        if r.get("success") or r.get("latency_ms")
    )
    avg_lat = (sum(lats) / len(lats)) if lats else None

    # Throughput: based on arrival time span + avg latency
    first_arrival = float(phase[0].get("arrival_offset_s") or 0.0)
    last_arrival = float(phase[-1].get("arrival_offset_s") or 0.0)
    span_s = (last_arrival - first_arrival) + ((avg_lat / 1000.0) if avg_lat else 0.0)
    throughput_rps = (count / span_s) if span_s > 0 else None

    # Prefix cache hit rate
    pt_total = 0
    cached_total = 0
    for r in phase:
        usage = r.get("llm_usage")
        if not isinstance(usage, dict):
            continue
        _pt = usage.get("prompt_tokens")
        _ct = usage.get("cached_tokens")
        if isinstance(_pt, (int, float)) and not isinstance(_pt, bool):
            pt_total += int(_pt)
        if isinstance(_ct, (int, float)) and not isinstance(_ct, bool):
            cached_total += int(_ct)
    cache_hit_rate = (float(cached_total) / float(pt_total)) if pt_total > 0 else None

    return {
        "count": count,
        "throughput_rps": throughput_rps,
        "latency_ms": {
            "avg": float(avg_lat) if avg_lat is not None else None,
            "p50": _quantile(lats, 0.50),
            "p90": _quantile(lats, 0.90),
            "p99": _quantile(lats, 0.99),
        },
        "prefix_cache": {
            "prompt_tokens_total": pt_total,
            "cached_tokens_total": cached_total,
            "hit_rate": cache_hit_rate,
        },
    }


def _detect_steady_state_auto(
    records: List[Dict[str, Any]],
    window_size: int = 5,
    hit_threshold: float = 0.5,
) -> Optional[int]:
    """Auto-detect the request index where steady-state begins.

    Uses a sliding window over per-request prefix cache hit rates.
    Returns the request_index of the first request in the first window
    whose average hit rate >= hit_threshold, or None if never reached.
    """
    # Build per-request hit rate list (aligned with records order)
    hit_rates: List[float] = []
    for r in records:
        usage = r.get("llm_usage")
        if not isinstance(usage, dict):
            hit_rates.append(0.0)
            continue
        _pt = usage.get("prompt_tokens")
        _ct = usage.get("cached_tokens")
        try:
            pt = int(_pt) if _pt is not None and not isinstance(_pt, bool) else 0
            ct = int(_ct) if _ct is not None and not isinstance(_ct, bool) else 0
        except (ValueError, TypeError):
            pt, ct = 0, 0
        hit_rates.append((ct / pt) if pt > 0 else 0.0)

    n = len(hit_rates)
    if n < window_size:
        return None

    for i in range(n - window_size + 1):
        window = hit_rates[i : i + window_size]
        avg = sum(window) / window_size
        if avg >= hit_threshold:
            return int(records[i].get("request_index", i))

    return None


def _format_tokens(n: int) -> str:
    """Format a token count as a human-readable string (e.g. 9.2K, 1.2M)."""
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if abs(n) >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _sparkline(values: List[float], width: int = 60) -> str:
    """Encode a [0.0, 1.0] value sequence as a Unicode sparkline string."""
    chars = "▁▂▃▄▅▆▇█"
    if not values:
        return ""
    n = len(values)
    # Downsample to `width` points
    if n <= width:
        sampled = values
    else:
        sampled = []
        step = n / width
        for j in range(width):
            lo = int(j * step)
            hi = min(int((j + 1) * step), n)
            chunk = values[lo:hi]
            sampled.append(sum(chunk) / len(chunk) if chunk else 0.0)
    return "".join(chars[min(int(v * len(chars)), len(chars) - 1)] for v in sampled)


def _print_phase_summary(
    summary: Dict[str, Any],
    sorted_records: List[Dict[str, Any]],
    cold_end_idx: int,
    auto_transition_idx: Optional[int],
) -> None:
    """Print ASCII phase analysis summary to stderr."""
    pa = summary.get("phase_analysis")
    if not pa:
        return

    total = len(sorted_records)
    lines: List[str] = []
    lines.append("")
    lines.append("=" * 64)
    lines.append("  Phase Analysis")
    lines.append("=" * 64)

    # --- Throughput ---
    lines.append("")
    lines.append("Throughput (req/s)")
    wb = pa.get("window_based", {})
    ab = pa.get("auto_detected", {})
    for label, bucket in [("window", wb), ("auto", ab)]:
        cold = bucket.get("cold_start") or {}
        steady = bucket.get("steady_state") or {}
        c_thr = cold.get("throughput_rps")
        s_thr = steady.get("throughput_rps")
        c_cnt = cold.get("count", 0)
        s_cnt = steady.get("count", 0)
        c_span = (c_cnt / c_thr) if c_thr and c_thr > 0 else None
        s_span = (s_cnt / s_thr) if s_thr and s_thr > 0 else None
        c_thr_s = f"{c_thr:.2f}" if c_thr is not None else "N/A"
        s_thr_s = f"{s_thr:.2f}" if s_thr is not None else "N/A"
        c_span_s = f"{c_span:.1f}s" if c_span is not None else "N/A"
        s_span_s = f"{s_span:.1f}s" if s_span is not None else "N/A"
        lines.append(f"  Cold-start [{label:6s}]: {c_thr_s:>6s}  ({c_cnt} req / {c_span_s})")
        lines.append(f"  Steady     [{label:6s}]: {s_thr_s:>6s}  ({s_cnt} req / {s_span_s})")

    # --- Latency ---
    lines.append("")
    lines.append("Latency (ms)")
    lines.append(f"  {'':16s} {'Avg':>8s} {'P50':>8s} {'P90':>8s} {'P99':>8s}")
    for label, bucket in [("win", wb), ("auto", ab)]:
        for phase_name, key in [("Cold ", "cold_start"), ("Steady", "steady_state")]:
            m = bucket.get(key) or {}
            lm = m.get("latency_ms") or {}
            avg = lm.get("avg")
            p50 = lm.get("p50")
            p90 = lm.get("p90")
            p99 = lm.get("p99")
            avg_s = f"{avg:.0f}" if avg is not None else "N/A"
            p50_s = f"{p50:.0f}" if p50 is not None else "N/A"
            p90_s = f"{p90:.0f}" if p90 is not None else "N/A"
            p99_s = f"{p99:.0f}" if p99 is not None else "N/A"
            lines.append(f"  {phase_name} [{label:4s}]  {avg_s:>8s} {p50_s:>8s} {p90_s:>8s} {p99_s:>8s}")

    # --- Prefix Cache Hit Rate ---
    lines.append("")
    lines.append("Prefix Cache Hit Rate")
    for label, bucket in [("window", wb), ("auto", ab)]:
        for phase_name, key in [("Cold-start", "cold_start"), ("Steady    ", "steady_state")]:
            m = bucket.get(key) or {}
            pc = m.get("prefix_cache") or {}
            hr = pc.get("hit_rate")
            pt = pc.get("prompt_tokens_total", 0)
            ct = pc.get("cached_tokens_total", 0)
            hr_s = f"{hr:.1%}" if hr is not None else "N/A"
            lines.append(
                f"  {phase_name} [{label:6s}]: {hr_s:>6s}  "
                f"({_format_tokens(ct)} / {_format_tokens(pt)} tokens)"
            )

    # --- Phase Transition ---
    lines.append("")
    lines.append("Phase Transition")
    wb_boundary = wb.get("boundary_request_index")
    if wb_boundary is not None:
        pct = (wb_boundary / total * 100) if total > 0 else 0
        lines.append(f"  Window-based:  request #{wb_boundary} ({pct:.1f}%)")
    auto_idx = ab.get("transition_request_index")
    if auto_idx is not None:
        pct = (auto_idx / total * 100) if total > 0 else 0
        ws = ab.get("detection_window_size", 5)
        th = ab.get("detection_hit_threshold", 0.5)
        lines.append(f"  Auto-detected: request #{auto_idx} ({pct:.1f}%) "
                      f"[{ws} consecutive windows >= {th:.0%} hit rate]")
    else:
        lines.append("  Auto-detected: steady-state not reached "
                      "(prefix cache hit rate never met threshold)")

    # --- Cache Hit Rate Sparkline ---
    per_req_rates: List[float] = []
    for r in sorted_records:
        usage = r.get("llm_usage")
        if not isinstance(usage, dict):
            per_req_rates.append(0.0)
            continue
        _pt = usage.get("prompt_tokens")
        _ct = usage.get("cached_tokens")
        try:
            pt = int(_pt) if _pt is not None and not isinstance(_pt, bool) else 0
            ct = int(_ct) if _ct is not None and not isinstance(_ct, bool) else 0
        except (ValueError, TypeError):
            pt, ct = 0, 0
        per_req_rates.append((ct / pt) if pt > 0 else 0.0)

    if per_req_rates:
        lines.append("")
        lines.append("Cache Hit Rate Sparkline (per request, arrival order)")
        sp = _sparkline(per_req_rates, width=60)
        lines.append(f"  {sp}")
        # Phase boundary markers
        cold_bar = int(60 * cold_end_idx / total) if total > 0 else 0
        marker_line = " " * (cold_bar + 2) + "|" + " " * (60 - cold_bar - 1) + "|"
        lines.append(f"  {marker_line}")
        label_line = "  cold-start" + " " * max(0, cold_bar - 9) + "steady-state"
        lines.append(label_line)

    lines.append("=" * 64)
    lines.append("")

    print("\n".join(lines), file=sys.stderr)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = (line or "").strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _generate_even_arrival_times(*, rps: float, total_requests: int) -> List[float]:
    if rps < 0:
        # Offline mode: fire all requests immediately (no arrival spacing)
        return [0.0] * total_requests
    if rps == 0:
        raise ValueError("rps must be positive, or negative for offline mode")
    # Open-loop fixed-rate mode: request i arrives exactly i / rps seconds
    # after the workload starts. This avoids stochastic bursts between runs.
    return [float(i) / rps for i in range(total_requests)]


def _generate_poisson_arrival_times(
    *, rps: float, total_requests: int, seed: int
) -> List[float]:
    if rps < 0:
        return [0.0] * total_requests
    if rps == 0:
        raise ValueError("rps must be positive, or negative for offline mode")
    rng = random.Random(seed)
    arrivals: List[float] = [0.0]
    for _ in range(1, total_requests):
        arrivals.append(arrivals[-1] + rng.expovariate(rps))
    return arrivals


def _generate_arrival_times(
    *, rps: float, total_requests: int, seed: int, pattern: str
) -> Tuple[List[float], str]:
    if rps < 0:
        return [0.0] * total_requests, "burst"
    normalized = str(pattern or "even").strip().lower().replace("_", "-")
    if normalized in {"even", "fixed", "fixed-rate"}:
        return _generate_even_arrival_times(
            rps=rps, total_requests=total_requests
        ), "even"
    if normalized in {"poisson", "exponential"}:
        return _generate_poisson_arrival_times(
            rps=rps, total_requests=total_requests, seed=seed
        ), "poisson"
    raise ValueError(
        "REPLAY_ARRIVAL_PATTERN must be one of: even, fixed-rate, poisson"
    )


def _short_hash(text: str) -> str:
    h = hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()
    return h[:12]


def _regex_exact_match(text: str) -> str:
    """
    Build a regex that matches the given text exactly.
    Use ^ and $ anchors for compatibility with sglang's regex converter.
    """
    s = str(text or "")
    # Escape only the common regex metacharacters to improve cross-engine compatibility.
    special = set("\\.^$|?*+()[]{}")
    escaped = "".join(("\\" + ch) if ch in special else ch for ch in s)
    return "^" + escaped + "$"


def _get_info_from_injected(info: str) -> str:
    s = str(info or "")
    # expected format: <information> ... </information>\n\n
    if s.startswith("<information>") and "</information>" in s:
        inner = s[len("<information>") : s.rfind("</information>")]
        return inner
    return s


def _ebnf_escape(s: str) -> str:
    """GBNF string-literal escaping."""
    s = str(s or "")
    s = s.replace("\\", "\\\\")
    s = s.replace('"', '\\"')
    s = s.replace("\n", "\\n")
    s = s.replace("\r", "\\r")
    s = s.replace("\t", "\\t")
    return s


def _ebnf_exact_match(text: str) -> str:
    return 'root ::= "' + _ebnf_escape(str(text or "")) + '"'


def _load_dataset_auto(*, dataset_path: str, num_samples: int, seed: int) -> List[Dict[str, str]]:
    data = _load_json(dataset_path)
    items: List[Dict[str, str]] = []

    # TriviaQA-like: {"Data":[{"QuestionId":..,"Question":..,"Answer":{"Value":..}}, ...]}
    if isinstance(data, dict) and isinstance(data.get("Data"), list):
        for raw in data["Data"]:
            if not isinstance(raw, dict):
                continue
            ans = raw.get("Answer", {})
            if isinstance(ans, dict):
                answer_text = ans.get("Value", "") or ans.get("NormalizedValue", "")
            else:
                answer_text = str(ans)
            items.append(
                {
                    "id": str(raw.get("QuestionId", "")),
                    "question": str(raw.get("Question", "")),
                    "answer": str(answer_text or ""),
                }
            )
    # 2Wiki-like: [{"_id":..,"question":..,"answer":..}, ...]
    elif isinstance(data, list):
        for i, raw in enumerate(data):
            if not isinstance(raw, dict):
                continue
            q = raw.get("question") or raw.get("Question") or raw.get("query") or ""
            a = raw.get("answer") or raw.get("Answer") or ""
            _id = raw.get("_id") or raw.get("id") or raw.get("QuestionId") or f"q_{i}"
            items.append({"id": str(_id), "question": str(q), "answer": str(a)})
    else:
        raise ValueError(f"unsupported dataset JSON shape: {type(data).__name__}")

    items = [x for x in items if (x.get("question") or "").strip()]
    if not items:
        raise ValueError("no questions found in dataset")

    n = int(num_samples)
    if n <= 0:
        return []
    if n < len(items):
        rng = random.Random(int(seed))
        return rng.sample(items, n)
    if n == len(items):
        return items
    # If requesting more than available, cycle deterministically.
    out: List[Dict[str, str]] = []
    i = 0
    while len(out) < n:
        out.append(items[i % len(items)])
        i += 1
    return out


async def _post_json_with_retries(
    *,
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_s: float,
    max_retries: int,
    sem: asyncio.Semaphore,
    name: str,
) -> Dict[str, Any]:
    last_err: Optional[BaseException] = None
    for attempt in range(max(1, int(max_retries))):
        try:
            async with sem:
                resp = await client.post(url, json=payload, headers=headers, timeout=httpx.Timeout(float(timeout_s)))
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError(f"{name} returned non-object JSON")
            return data
        except (httpx.TimeoutException, httpx.HTTPError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < max(1, int(max_retries)) - 1:
                await asyncio.sleep(min(2 ** attempt, 8))
                continue
            break
        except BaseException as e:
            last_err = e
            break
    if last_err is None:
        raise RuntimeError(f"{name} request failed: unknown_error")
    if isinstance(last_err, httpx.HTTPStatusError):
        status = getattr(getattr(last_err, "response", None), "status_code", None)
        body = ""
        try:
            body = (last_err.response.text or "").strip()
        except Exception:
            body = ""
        body_snip = body[:500] if body else ""
        raise RuntimeError(f"{name} request failed: HTTP {status} body={body_snip!r}")
    raise RuntimeError(f"{name} request failed: {type(last_err).__name__} {last_err!r}")


def _llm_headers(api_key: str) -> Dict[str, str]:
    h = {"Content-Type": "application/json"}
    if (api_key or "").strip():
        h["Authorization"] = f"Bearer {api_key.strip()}"
    return h


async def _llm_chat_completions(
    *,
    client: httpx.AsyncClient,
    llm_engine: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    stop: Tuple[str, ...],
    timeout_s: float,
    max_retries: int,
    sem: asyncio.Semaphore,
    user: str = "",
    llm_backend_session_id: str = "",
    regex: str = "",
    ebnf: str = "",
    ignore_eos: bool = False,
    continuum_xargs: Optional[Dict[str, Any]] = None,
    program_id: str = "",
    disable_thinking: bool = False,
    ams_call_hooks: Any = None,
    ams_program_hooks: Any = None,
    ams_component_id: str = "",
    ams_root_id: str = "",
    sglang_input_ids: Optional[List[int]] = None,
    sglang_parent_rid: str = "",
) -> Tuple[str, Dict[str, Any], str]:
    engine = _normalize_llm_engine(llm_engine)
    native_session_append = sglang_input_ids is not None
    if native_session_append and (engine != "sglang" or not llm_backend_session_id):
        raise ValueError("native SGLang session append requires a backend session")
    url = (
        _strip_v1_suffix(base_url) + "/generate"
        if native_session_append
        else base_url.rstrip("/") + "/chat/completions"
    )
    # vLLM performs exact string match against registered model name.
    # Keep the caller-provided model identifier unchanged except whitespace trim.
    model_id = str(model).strip()
    if native_session_append:
        sampling_params: Dict[str, Any] = {
            "temperature": float(temperature),
            "max_new_tokens": int(max_tokens),
            "stop": list(stop),
        }
        if (regex or "").strip():
            sampling_params["regex"] = str(regex)
        if (ebnf or "").strip():
            sampling_params["ebnf"] = str(ebnf)
        if ignore_eos:
            sampling_params["ignore_eos"] = True
        payload: Dict[str, Any] = {
            "input_ids": [int(token_id) for token_id in sglang_input_ids or ()],
            "sampling_params": sampling_params,
        }
    else:
        payload = {
            "model": model_id,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stop": list(stop),
            "stream": False,
        }
    if (
        _program_signal_enabled()
        and not native_session_append
        and (user or "").strip()
    ):
        payload["user"] = str(user).strip()
    # vLLM v0.16+: use structured_outputs; v0.10.2 (continuum): use guided_grammar/guided_regex
    if not native_session_append and engine == "vllm":
        so: Dict[str, Any] = {}
        if (regex or "").strip():
            so["regex"] = str(regex)
        if (ebnf or "").strip():
            so["grammar"] = str(ebnf)
        if so:
            payload["structured_outputs"] = so
    elif not native_session_append and engine == "continuum":
        if (regex or "").strip():
            payload["guided_regex"] = str(regex)
        if (ebnf or "").strip():
            payload["guided_grammar"] = str(ebnf)
        # continuum uses vllm_xargs for job/func-call tracking
        if continuum_xargs:
            payload["vllm_xargs"] = continuum_xargs
    elif not native_session_append:
        if (regex or "").strip():
            payload["regex"] = str(regex)
        if (ebnf or "").strip():
            payload["ebnf"] = str(ebnf)
    if ignore_eos and not native_session_append:
        payload["ignore_eos"] = True
    # NOTE: no-thinking replay: disable Qwen3-style auto <think>
    # prefix injection so the grammar/regex constraint (which targets the
    # stripped llm_output) can be satisfied. vLLM (>=0.6) and SGLang both read
    # chat_template_kwargs from the top-level request body and forward it to
    # tokenizer.apply_chat_template — no per-backend branching needed.
    if disable_thinking and not native_session_append:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    # NOTE: ThunderAgent program-aware scheduling: inject program_id
    # so the scheduler can track per-program KV cache and schedule pause/resume.
    if (
        _program_signal_enabled()
        and (program_id or "").strip()
        and not native_session_append
    ):
        payload["extra_body"] = {"program_id": str(program_id).strip()}

    headers = _llm_headers(api_key)
    backend_sid = str(llm_backend_session_id or "").strip()
    if backend_sid and _program_signal_enabled():
        if "session_params" not in payload:
            session_params = {"id": backend_sid}
            parent_rid = str(sglang_parent_rid or "").strip()
            if native_session_append and parent_rid:
                session_params["rid"] = parent_rid
            payload["session_params"] = session_params
        header_name = (os.getenv("SGLANG_SESSION_HEADER", "") or "").strip()
        if header_name:
            headers[header_name] = backend_sid
        body_field = (os.getenv("SGLANG_SESSION_BODY_FIELD", "") or "").strip()
        if body_field:
            payload[body_field] = backend_sid
    call_scope = (
        ams_call_hooks.component_call(
            root_id=ams_root_id,
            call_id=f"llm:{uuid.uuid4().hex}",
            component_ids=(ams_component_id,),
        )
        if ams_call_hooks is not None
        and str(ams_component_id).strip()
        and str(ams_root_id).strip()
        else nullcontext()
    )
    semantic_call_ordinal = None
    if (
        ams_program_hooks is not None
        and backend_sid
        and str(ams_component_id).strip()
        and str(ams_root_id).strip()
    ):
        # The application exposes only its existing call/session boundary.
        # AMS binds the backend scope privately; neither the raw scope nor
        # token geometry is sent to the GMM.
        semantic_call_ordinal = ams_program_hooks.call_enter(
            root_id=ams_root_id,
            continuation_id=ams_root_id,
            component_id=ams_component_id,
        )
        ams_program_hooks.scope_bound(
            root_id=ams_root_id,
            continuation_id=ams_root_id,
            component_id=ams_component_id,
            scope_id=backend_sid,
            call_ordinal=semantic_call_ordinal,
        )
    # Announce before the downstream semaphore.  This is the materialized
    # program frontier; the execution CMM still decides how that anonymous
    # root mass maps to its private capacity and recovery semantics.
    try:
        with call_scope:
            data = await _post_json_with_retries(
                client=client,
                url=url,
                payload=payload,
                headers=headers,
                timeout_s=timeout_s,
                max_retries=max_retries,
                sem=sem,
                name="llm.chat_completions",
            )
    except BaseException:
        if semantic_call_ordinal is not None:
            ams_program_hooks.call_exit(
                root_id=ams_root_id,
                continuation_id=ams_root_id,
                call_ordinal=semantic_call_ordinal,
            )
        raise
    request_rid = ""
    if native_session_append:
        content = str(data.get("text") or "")
        meta = data.get("meta_info") if isinstance(data.get("meta_info"), dict) else {}
        request_rid = str(meta.get("id") or "").strip()
        if not request_rid:
            raise ValueError("SGLang session response missing meta_info.id")
        usage = {
            "prompt_tokens": meta.get("prompt_tokens", 0),
            "completion_tokens": meta.get("completion_tokens", 0),
            "prompt_tokens_details": {"cached_tokens": meta.get("cached_tokens", 0)},
        }
    else:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("llm response missing choices")
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(msg, dict):
            raise ValueError("llm response missing choices[0].message")
        content = str(msg.get("content") or "")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        request_rid = str(data.get("id") or "").strip()
    if semantic_call_ordinal is not None:
        prompt_tokens, _cached_tokens, completion_tokens = _usage_tokens(usage)
        must_resume = any(
            marker in content
            for marker in ("<search>", "</search>", "[search]", "[/search]")
        )
        ams_program_hooks.call_exit(
            root_id=ams_root_id,
            continuation_id=ams_root_id,
            call_ordinal=semantic_call_ordinal,
            completed_context_tokens=max(
                0, int(prompt_tokens) + int(completion_tokens)
            ),
            must_resume=must_resume,
        )
    return content, (usage if isinstance(usage, dict) else {}), request_rid


async def _release_thunderagent_program(
    http: httpx.AsyncClient,
    thunderagent_base_url: str,
    program_id: str,
    timeout_s: float = 30.0,
) -> bool:
    """Release a ThunderAgent program so the scheduler frees its KV cache slot.

    Best-effort: failures are silently ignored because the program will
    eventually expire on its own. Returns True if the release succeeded.
    """
    pid = str(program_id or "").strip()
    if not pid or not (thunderagent_base_url or "").strip():
        return False
    url = thunderagent_base_url.rstrip("/") + "/programs/release"
    try:
        resp = await http.post(url, json={"program_id": pid}, timeout=httpx.Timeout(float(timeout_s)))
        resp.raise_for_status()
        data = resp.json()
        return bool(data.get("released", False))
    except Exception:
        return False


async def _retrieval_search(
    *,
    client: httpx.AsyncClient,
    retrieval_url: str,
    query: str,
    top_k: int,
    timeout_s: float,
    max_retries: int,
    sem: asyncio.Semaphore,
    session_id: str = "",
    ams_call_hooks: Any = None,
    ams_component_ids: Tuple[str, ...] = (),
) -> str:
    if not (retrieval_url or "").strip():
        return ""
    payload = {"queries": [str(query)], "num": int(top_k), "return_score": True}
    if session_id and _program_signal_enabled():
        payload["session_id"] = session_id
    call_id = f"retrieval:{uuid.uuid4().hex}"
    call_scope = (
        ams_call_hooks.component_call(
            root_id=session_id,
            call_id=call_id,
            component_ids=ams_component_ids,
        )
        if ams_call_hooks is not None and session_id
        else nullcontext()
    )
    # Enter AMS before waiting on the retrieval semaphore.  This exposes
    # materialized program demand that is not yet visible in downstream OS
    # queue counters, while the CMM still owns the component-local lowering.
    with call_scope:
        data = await _post_json_with_retries(
            client=client,
            url=str(retrieval_url),
            payload=payload,
            headers={"Content-Type": "application/json"},
            timeout_s=timeout_s,
            max_retries=max_retries,
            sem=sem,
            name="retrieval.search",
        )
    # New Faiss server response: {"results": [[doc_dict, ...]], "scores": [[float, ...]]}
    results = data.get("results")
    if not isinstance(results, list) or not results:
        return ""
    first = results[0]
    if not isinstance(first, list) or not first:
        return ""

    # Extract scores if present
    scores = data.get("scores")
    first_scores = None
    if isinstance(scores, list) and scores:
        first_scores = scores[0]

    out_lines: List[str] = []
    for idx, doc_item in enumerate(first):
        if not isinstance(doc_item, dict):
            continue
        # doc_item may be a corpus document dict with "title" and "text"/"contents"
        title = doc_item.get("title", "")
        text = doc_item.get("text", "")
        contents = doc_item.get("contents", "")
        if not text and contents:
            title = contents.split("\n")[0]
            text = "\n".join(contents.split("\n")[1:])
        score_str = ""
        if first_scores and idx < len(first_scores):
            try:
                score_str = f" (Score: {float(first_scores[idx]):.4f})"
            except (ValueError, TypeError):
                pass
        if title or text:
            out_lines.append(f"Doc {idx+1}(Title: {title}){score_str} {text}".strip())
    return "\n".join([x for x in out_lines if x]).strip()


def _usage_tokens(usage: Dict[str, Any]) -> Tuple[int, int, int]:
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    cached = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
    try:
        prompt_tokens = int(pt) if pt is not None and not isinstance(pt, bool) else 0
    except Exception:
        prompt_tokens = 0
    try:
        completion_tokens = int(ct) if ct is not None and not isinstance(ct, bool) else 0
    except Exception:
        completion_tokens = 0
    try:
        cached_tokens = int(cached) if cached is not None and not isinstance(cached, bool) else 0
    except Exception:
        cached_tokens = 0
    return max(0, prompt_tokens), max(0, cached_tokens), max(0, completion_tokens)


def _strip_v1_suffix(base_url: str) -> str:
    b = (base_url or "").rstrip("/")
    if b.endswith("/v1"):
        return b[: -len("/v1")]
    return b


def _normalize_llm_engine(engine: str) -> str:
    v = str(engine or "auto").strip().lower()
    aliases = {
        "": "auto",
        "generic": "openai",
        "openai-compatible": "openai",
    }
    v = aliases.get(v, v)
    if v not in {"auto", "openai", "sglang", "vllm", "continuum"}:
        raise ValueError(f"unsupported --llm-engine {engine!r}; expected one of: auto, openai, sglang, vllm, continuum")
    return v


def _sglang_session_enabled() -> bool:
    v = str(os.getenv("SGLANG_SESSION_ENABLE", "0") or "0").strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _program_signal_enabled() -> bool:
    """Whether workload-level program/session identifiers reach components."""

    v = str(os.getenv("REPLAY_PROGRAM_SIGNAL_ENABLE", "1") or "0").strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _resolve_llm_engine(engine: str) -> str:
    v = _normalize_llm_engine(engine)
    if v != "auto":
        return v
    if _sglang_session_enabled():
        return "sglang"
    return "openai"


def _llm_supports_backend_session(engine: str) -> bool:
    return _normalize_llm_engine(engine) == "sglang" and _sglang_session_enabled()


def _resolve_replay_constraint(constraint: str, llm_engine: str) -> str:
    v = str(constraint or "auto").strip().lower()
    if v not in {"auto", "regex", "ebnf"}:
        raise ValueError(f"unsupported --replay-constraint {constraint!r}; expected one of: auto, regex, ebnf")
    if v != "auto":
        return v
    if _normalize_llm_engine(llm_engine) in ("vllm", "continuum"):
        return "ebnf"
    return "regex"


async def _sglang_create_backend_session(
    *, http: httpx.AsyncClient, base_url: str, api_key: str, timeout_s: float
) -> str:
    create_url = (os.getenv("SGLANG_SESSION_CREATE_URL", "") or "").strip()
    if not create_url:
        create_url = _strip_v1_suffix(str(base_url)) + "/open_session"

    headers: Dict[str, str] = {}
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    cap = int(os.getenv("SGLANG_SESSION_CAPACITY_STR_LEN", "1048576") or 1048576)
    resp = await http.post(
        create_url,
        headers=headers,
        json={"capacity_of_str_len": cap, "session_id": None},
        timeout=httpx.Timeout(float(timeout_s)),
    )
    resp.raise_for_status()
    try:
        data: Any = resp.json()
    except Exception:
        data = (resp.text or "").strip()

    sid = ""
    if isinstance(data, str) and data.strip():
        sid = data.strip().strip('"')
    elif isinstance(data, dict):
        for k in ("session_id", "sessionId", "id"):
            v = data.get(k)
            if isinstance(v, str) and v.strip():
                sid = v.strip()
                break
    if not sid:
        text = (resp.text or "").strip()
        raise RuntimeError(f"sglang_create_session_failed: missing_session_id body={text[:500]}")
    return sid


async def _sglang_close_backend_session(
    *, http: httpx.AsyncClient, base_url: str, api_key: str, backend_session_id: str, timeout_s: float
) -> None:
    sid = str(backend_session_id or "").strip()
    if not sid:
        return

    tpl = (os.getenv("SGLANG_SESSION_CLOSE_URL_TEMPLATE", "") or "").strip()
    if not tpl:
        tpl = _strip_v1_suffix(str(base_url)) + "/close_session"
    url = tpl.format(session_id=sid)
    method = (os.getenv("SGLANG_SESSION_CLOSE_METHOD", "POST") or "POST").strip().upper()

    headers: Dict[str, str] = {}
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    try:
        if method == "POST":
            resp = await http.post(url, headers=headers, json={"session_id": sid}, timeout=httpx.Timeout(float(timeout_s)))
        else:
            resp = await http.request(method, url, headers=headers, timeout=httpx.Timeout(float(timeout_s)))
        if resp.status_code >= 400:
            return
    except Exception:
        return


async def _create_backend_session(
    *, http: httpx.AsyncClient, llm_engine: str, base_url: str, api_key: str, timeout_s: float
) -> str:
    if not _llm_supports_backend_session(llm_engine):
        return ""
    return await _sglang_create_backend_session(
        http=http,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
    )


async def _close_backend_session(
    *, http: httpx.AsyncClient, llm_engine: str, base_url: str, api_key: str, backend_session_id: str, timeout_s: float
) -> None:
    if not backend_session_id or not _llm_supports_backend_session(llm_engine):
        return
    await _sglang_close_backend_session(
        http=http,
        base_url=base_url,
        api_key=api_key,
        backend_session_id=backend_session_id,
        timeout_s=timeout_s,
    )


@dataclass
class RunConfig:
    max_iterations: int
    temperature: float
    max_tokens: int
    top_k: int
    retrieval_url: str
    include_trace: bool
    prompt_version: str
    replay_use_recorded_information: bool
    replay_stop_on_mismatch: bool
    replay_constraint: str
    replay_no_thinking: bool
    replay_tokenizer: Any

    llm_engine: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_s: float
    llm_max_retries: int
    thunderagent_base_url: str

    retrieval_timeout_s: float
    retrieval_max_retries: int
    ams_call_hooks: Any = None
    ams_program_hooks: Any = None
    ams_route_component_ids: Tuple[str, ...] = ()
    ams_retrieval_component_ids: Tuple[str, ...] = ()
    ams_llm_component_id: str = ""


def _load_replay_records(*, records_jsonl_path: str, max_records: int) -> List[Dict[str, Any]]:
    rows = _load_jsonl(records_jsonl_path)
    items: List[Dict[str, Any]] = []
    for raw in rows:
        q = str(raw.get("question") or "")
        if not q.strip():
            continue
        turns = raw.get("trace_turns")
        if not isinstance(turns, list) or not turns:
            continue
        items.append(
            {
                "id": str(raw.get("question_id") or raw.get("id") or _short_hash(q)),
                "question": q,
                "answer": str(raw.get("ground_truth") or raw.get("answer") or ""),
                "replay_trace_turns": turns,
                "source_record": raw,
            }
        )
    if not items:
        raise ValueError("no replayable records found (need trace_turns + question)")
    n = int(max_records)
    # n <= 0: replay the entire records file (full trajectory set).
    if n <= 0:
        return items
    if n < len(items):
        return items[:n]
    return items


async def _run_search_r1_replay_once(
    *,
    http: httpx.AsyncClient,
    llm_sem: asyncio.Semaphore,
    retrieval_sem: asyncio.Semaphore,
    cfg: RunConfig,
    question: str,
    question_id: str,
    replay_trace_turns: List[Dict[str, Any]],
    session_id: str,
    llm_backend_session_id: str = "",
) -> Dict[str, Any]:
    q = _ensure_question_mark(question)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": _system_instruction(cfg.prompt_version)},
        {"role": "user", "content": q},
    ]

    trace_turns: List[Dict[str, Any]] = []
    trace_text = ""
    num_searches = 0
    last_func_call: Optional[str] = None  # for continuum job tracking
    llm_time_ms = 0.0
    retrieval_time_ms = 0.0
    llm_prompt_tokens_total = 0
    llm_cached_tokens_total = 0
    llm_completion_tokens_total = 0

    mismatch_step: Optional[int] = None
    mismatch_expected: str = ""
    mismatch_actual: str = ""
    sglang_parent_rid = ""
    canonical_parent_ids: Optional[List[int]] = None

    for step_idx, expected_turn in enumerate(replay_trace_turns):
        expected_output = str(expected_turn.get("llm_output") or "")
        # NOTE: no-thinking replay: strip <think>...</think> in-memory
        # so the grammar/regex constraint targets only the search/answer portion.
        # Trace file is NOT modified; this is purely a replay-side transform.
        if cfg.replay_no_thinking:
            expected_output = _strip_think(expected_output)
        if not expected_output:
            continue

        # Build the constrained decoding kwargs for this step.
        constraint = str(cfg.replay_constraint or "regex").strip().lower()
        # With the vLLM grammar-stop patch (start_vllm_patched.py), vLLM stops
        # immediately when grammar.is_terminated() fires.  ignore_eos=True prevents
        # EOS from firing before the grammar fully constrains the last characters
        # (xgrammar may allow EOS prematurely near the end of the string).
        is_vllm_engine = _normalize_llm_engine(cfg.llm_engine) in ("vllm", "continuum")
        constraint_kwargs: Dict[str, Any] = {"ignore_eos": True}
        if constraint == "ebnf":
            constraint_kwargs["ebnf"] = _ebnf_exact_match(expected_output)
        else:
            constraint_kwargs["regex"] = _regex_exact_match(expected_output)

        # With the grammar-stop patch (vllm_grammar_stop_patch), vLLM stops
        # automatically when the grammar is fully satisfied (~1 extra token).
        # We set max_tokens generously and let the grammar-stop handle termination.
        # Without the patch, max_tokens acts as the safety cap.
        if is_vllm_engine:
            # Heuristic: 1 token ≈ 3 chars; generous ceiling avoids length-capped stops.
            replay_max_tokens = max(cfg.max_tokens, len(expected_output) // 3 + 64)
        else:
            replay_max_tokens = max(cfg.max_tokens, len(expected_output))

        # continuum: pass job/func-call metadata via vllm_xargs
        # vllm_xargs values must be str | int | float (no None or bool)
        # Omit keys with no value — continuum expects None (absent) for first step
        this_func_call = _extract_func_call_name(expected_output)
        is_last_step = (step_idx == len(replay_trace_turns) - 1)
        cxargs: Optional[Dict[str, Any]] = None
        if _normalize_llm_engine(cfg.llm_engine) == "continuum":
            cxargs = {"job_id": str(question_id)}
            if last_func_call:
                cxargs["last_func_call"] = str(last_func_call)
            if is_last_step:
                cxargs["is_last_step"] = 1
            if this_func_call:
                cxargs["this_func_call"] = str(this_func_call)

        sglang_input_ids: Optional[List[int]] = None
        full_prompt_ids: Optional[List[int]] = None
        # Qwen3 chat_template with enable_thinking=False injects <think>\n\n</think>\n\n
        # only at the generation prompt and strips it from earlier turns, so --no-thinking
        # is not an append-only token continuation; use full-prompt /v1/chat/completions
        # with session_params={"id": backend_sid} instead.
        if (
            cfg.replay_tokenizer is not None
            and llm_backend_session_id
            and not cfg.replay_no_thinking
        ):
            encoded = cfg.replay_tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            if hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            if encoded and isinstance(encoded[0], list):
                encoded = encoded[0]
            full_prompt_ids = [int(token_id) for token_id in encoded]
            if canonical_parent_ids is None:
                sglang_input_ids = full_prompt_ids
            else:
                parent_len = len(canonical_parent_ids)
                if full_prompt_ids[:parent_len] != canonical_parent_ids:
                    raise RuntimeError(
                        "replay chat template is not an append-only continuation"
                    )
                sglang_input_ids = full_prompt_ids[parent_len:]

        t0 = time.monotonic()
        actual_output, usage, request_rid = await _llm_chat_completions(
            client=http,
            llm_engine=cfg.llm_engine,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model or "default",
            messages=messages,
            temperature=0.0,
            max_tokens=replay_max_tokens,
            stop=(),
            timeout_s=cfg.llm_timeout_s,
            max_retries=cfg.llm_max_retries,
            sem=llm_sem,
            user=session_id,
            llm_backend_session_id=llm_backend_session_id,
            continuum_xargs=cxargs,
            program_id=question_id,
            disable_thinking=cfg.replay_no_thinking,
            ams_call_hooks=cfg.ams_call_hooks,
            ams_program_hooks=cfg.ams_program_hooks,
            ams_component_id=cfg.ams_llm_component_id,
            ams_root_id=session_id,
            sglang_input_ids=sglang_input_ids,
            sglang_parent_rid=sglang_parent_rid,
            **constraint_kwargs,
        )
        step_llm_time_ms = (time.monotonic() - t0) * 1000.0
        llm_time_ms += step_llm_time_ms
        pt, cached, ct = _usage_tokens(usage if isinstance(usage, dict) else {})
        llm_prompt_tokens_total += pt
        llm_cached_tokens_total += cached
        llm_completion_tokens_total += ct
        step_pt, step_cached, step_ct = pt, cached, ct

        # Update continuum func_call tracking for next step
        last_func_call = this_func_call

        actual_output = _fix_unclosed_tags(actual_output)
        # vLLM with ignore_eos: after grammar completion the model generates hidden
        # special tokens that are filtered from content by skip_special_tokens.
        # Truncate to expected length when the prefix matches.
        if is_vllm_engine and actual_output != expected_output:
            exp_len = len(expected_output)
            if len(actual_output) >= exp_len and actual_output[:exp_len] == expected_output:
                actual_output = expected_output
        if actual_output != expected_output and mismatch_step is None:
            mismatch_step = int(step_idx)
            mismatch_expected = expected_output
            mismatch_actual = actual_output
            if cfg.replay_stop_on_mismatch:
                break

        if full_prompt_ids is not None:
            output_ids = cfg.replay_tokenizer.encode(
                actual_output,
                add_special_tokens=False,
            )
            if hasattr(output_ids, "input_ids"):
                output_ids = output_ids.input_ids
            canonical_parent_ids = full_prompt_ids + [
                int(token_id) for token_id in output_ids
            ]
            sglang_parent_rid = request_rid

        messages.append({"role": "assistant", "content": actual_output})
        if cfg.include_trace:
            trace_turns.append(
                {
                    "step": int(step_idx),
                    "llm_output": actual_output,
                    "replay_expected_hash": _short_hash(expected_output),
                    "replay_matched": bool(actual_output == expected_output),
                    "step_llm_time_ms": float(step_llm_time_ms),
                    "step_prompt_tokens": int(step_pt),
                    "step_cached_tokens": int(step_cached),
                    "step_completion_tokens": int(step_ct),
                }
            )
            trace_text += actual_output

        # If the expected trajectory has a search here, perform retrieval as normal, but optionally inject recorded info.
        # NOTE: Support both <search> and [search] formats
        has_search = (
            "</search>" in actual_output or "<search>" in actual_output or
            "[/search]" in actual_output or "[search]" in actual_output
        )
        if has_search:
            query = _extract_search_query(actual_output)
            if query:
                num_searches += 1
                rt0 = time.monotonic()
                live_docs = await _retrieval_search(
                    client=http,
                    retrieval_url=cfg.retrieval_url,
                    query=query,
                    top_k=cfg.top_k,
                    timeout_s=cfg.retrieval_timeout_s,
                    max_retries=cfg.retrieval_max_retries,
                    sem=retrieval_sem,
                    session_id=session_id,
                    ams_call_hooks=cfg.ams_call_hooks,
                    ams_component_ids=cfg.ams_retrieval_component_ids,
                )
                retrieval_time_ms += (time.monotonic() - rt0) * 1000.0

                injected_docs = live_docs
                if cfg.replay_use_recorded_information:
                    if isinstance(expected_turn.get("information_injected"), str) and expected_turn.get("information_injected"):
                        injected_docs = _get_info_from_injected(str(expected_turn.get("information_injected") or ""))
                    elif isinstance(expected_turn.get("retrieval_result"), str) and expected_turn.get("retrieval_result"):
                        injected_docs = str(expected_turn.get("retrieval_result") or "")

                info = f"<information>{injected_docs}</information>\n\n"
                messages.append({"role": "user", "content": info})
                step_retrieval_time_ms = (time.monotonic() - rt0) * 1000.0
                if cfg.include_trace and trace_turns:
                    trace_turns[-1].update(
                        {
                            "search_query": str(query),
                            "retrieval_result_live": str(live_docs),
                            "information_injected": info,
                            "replay_injected_source": ("recorded" if injected_docs != live_docs else "live"),
                            "step_retrieval_time_ms": float(step_retrieval_time_ms),
                        }
                    )
                    trace_text += info

        # Stop early on answer — but only if a valid <answer>...</answer> pair exists.
        # The source trace may contain intermediate steps with a stray </answer> (no <answer>).
        # Breaking on those would truncate the replay before reaching the real answer step.
        if "</answer>" in actual_output or "<answer>" in actual_output:
            if _extract_answer(actual_output):
                break

    answer = _extract_answer(trace_text) if cfg.include_trace else None
    if not answer:
        # Try last assistant message quickly.
        for m in reversed(messages):
            if m.get("role") == "assistant":
                answer = _extract_answer(str(m.get("content") or ""))
                if answer:
                    break
    answer = str(answer or "").strip()

    prefix_cache_hit_rate = (
        (float(llm_cached_tokens_total) / float(llm_prompt_tokens_total)) if llm_prompt_tokens_total > 0 else None
    )
    return {
        "success": bool(answer) and (mismatch_step is None),
        "answer": answer,
        "num_searches": int(num_searches),
        "llm_time_ms": float(llm_time_ms),
        "retrieval_time_ms": float(retrieval_time_ms),
        "llm_usage": {
            "prompt_tokens": int(llm_prompt_tokens_total),
            "cached_tokens": int(llm_cached_tokens_total),
            "completion_tokens": int(llm_completion_tokens_total),
            "prefix_cache_hit_rate": prefix_cache_hit_rate,
        },
        "failure_reason": (
            ("replay_output_mismatch" if mismatch_step is not None else ("missing_answer_tag" if not answer else None))
        ),
        "trace_turns": trace_turns if cfg.include_trace else [],
        "reasoning_trace": ("Question: " + q + "\n\n" + trace_text) if cfg.include_trace else "",
        "replay_mismatch_step": mismatch_step,
        "replay_mismatch_expected": mismatch_expected[:500],
        "replay_mismatch_actual": mismatch_actual[:500],
    }


async def _run_search_r1_once(
    *,
    http: httpx.AsyncClient,
    llm_sem: asyncio.Semaphore,
    retrieval_sem: asyncio.Semaphore,
    cfg: RunConfig,
    question: str,
    session_id: str,
    llm_backend_session_id: str = "",
    question_id: str = "",
) -> Dict[str, Any]:
    q = _ensure_question_mark(question)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": _system_instruction(cfg.prompt_version)},
        {"role": "user", "content": q},
    ]

    trace_turns: List[Dict[str, Any]] = []
    trace_text = ""
    num_searches = 0
    llm_time_ms = 0.0
    retrieval_time_ms = 0.0
    llm_prompt_tokens_total = 0
    llm_cached_tokens_total = 0
    llm_completion_tokens_total = 0

    for _step in range(int(cfg.max_iterations)):
        llm_t0 = time.monotonic()
        content, usage, _request_rid = await _llm_chat_completions(
            client=http,
            llm_engine=cfg.llm_engine,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            stop=STOP_SEQUENCES,
            timeout_s=cfg.llm_timeout_s,
            max_retries=cfg.llm_max_retries,
            sem=llm_sem,
            user=session_id,
            llm_backend_session_id=llm_backend_session_id,
            program_id=question_id,
            ams_call_hooks=cfg.ams_call_hooks,
            ams_program_hooks=cfg.ams_program_hooks,
            ams_component_id=cfg.ams_llm_component_id,
            ams_root_id=session_id,
        )
        step_llm_time_ms = (time.monotonic() - llm_t0) * 1000.0
        llm_time_ms += step_llm_time_ms
        pt, cached, ct = _usage_tokens(usage if isinstance(usage, dict) else {})
        llm_prompt_tokens_total += pt
        llm_cached_tokens_total += cached
        llm_completion_tokens_total += ct

        content = _fix_unclosed_tags(content)
        messages.append({"role": "assistant", "content": content})
        if cfg.include_trace:
            trace_turns.append({
                "step": int(_step),
                "llm_output": content,
                "step_llm_time_ms": float(step_llm_time_ms),
                "step_prompt_tokens": int(pt),
                "step_cached_tokens": int(cached),
                "step_completion_tokens": int(ct),
            })
            trace_text += content

        # Terminal: <answer>
        if "</answer>" in content or "<answer>" in content:
            answer = _extract_answer(content)
            if not answer and cfg.include_trace:
                answer = _extract_answer(trace_text)
            answer = str(answer or "").strip()
            if answer:
                prefix_cache_hit_rate = (
                    (float(llm_cached_tokens_total) / float(llm_prompt_tokens_total))
                    if llm_prompt_tokens_total > 0
                    else None
                )
                return {
                    "success": True,
                    "answer": answer,
                    "num_searches": int(num_searches),
                    "llm_time_ms": float(llm_time_ms),
                    "retrieval_time_ms": float(retrieval_time_ms),
                    "llm_usage": {
                        "prompt_tokens": int(llm_prompt_tokens_total),
                        "cached_tokens": int(llm_cached_tokens_total),
                        "completion_tokens": int(llm_completion_tokens_total),
                        "prefix_cache_hit_rate": prefix_cache_hit_rate,
                    },
                    "failure_reason": None,
                    "trace_turns": trace_turns if cfg.include_trace else [],
                    "reasoning_trace": ("Question: " + q + "\n\n" + trace_text) if cfg.include_trace else "",
                }

        # Non-terminal: <search>
        # NOTE: Support both <search> and [search] formats
        has_search = (
            "</search>" in content or "<search>" in content or
            "[/search]" in content or "[search]" in content
        )
        if has_search:
            query = _extract_search_query(content)
            if not query and cfg.include_trace:
                query = _extract_search_query(trace_text)
            if query:
                num_searches += 1
                rt0 = time.monotonic()
                docs = await _retrieval_search(
                    client=http,
                    retrieval_url=cfg.retrieval_url,
                    query=query,
                    top_k=cfg.top_k,
                    timeout_s=cfg.retrieval_timeout_s,
                    max_retries=cfg.retrieval_max_retries,
                    sem=retrieval_sem,
                    session_id=session_id,
                    ams_call_hooks=cfg.ams_call_hooks,
                    ams_component_ids=cfg.ams_retrieval_component_ids,
                )
                step_retrieval_time_ms = (time.monotonic() - rt0) * 1000.0
                retrieval_time_ms += step_retrieval_time_ms
                info = f"<information>{docs}</information>\n\n"
                messages.append({"role": "user", "content": info})
                if cfg.include_trace:
                    if trace_turns:
                        trace_turns[-1].update(
                            {
                                "search_query": str(query),
                                "retrieval_result": str(docs),
                                "information_injected": info,
                                "step_retrieval_time_ms": float(step_retrieval_time_ms),
                            }
                        )
                    else:
                        trace_turns.append(
                            {
                                "step": int(_step),
                                "llm_output": content,
                                "search_query": str(query),
                                "retrieval_result": str(docs),
                                "information_injected": info,
                            }
                        )
                    trace_text += info
                continue

    prefix_cache_hit_rate = (
        (float(llm_cached_tokens_total) / float(llm_prompt_tokens_total)) if llm_prompt_tokens_total > 0 else None
    )
    return {
        "success": False,
        "answer": "",
        "num_searches": int(num_searches),
        "llm_time_ms": float(llm_time_ms),
        "retrieval_time_ms": float(retrieval_time_ms),
        "llm_usage": {
            "prompt_tokens": int(llm_prompt_tokens_total),
            "cached_tokens": int(llm_cached_tokens_total),
            "completion_tokens": int(llm_completion_tokens_total),
            "prefix_cache_hit_rate": prefix_cache_hit_rate,
        },
        "failure_reason": "max_iterations_exhausted",
        "trace_turns": trace_turns if cfg.include_trace else [],
        "reasoning_trace": ("Question: " + q + "\n\n" + trace_text) if cfg.include_trace else "",
    }


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Search-R1 concurrent benchmark runner.")
    p.add_argument("--dataset", default=None, help="Dataset JSON path (ignored when --replay-records is set).")
    p.add_argument(
        "--replay-records",
        default="/share_data/mosaic-ae/projects/AGInf-Mem/data/Agent_test_trajectory/Search-R1/records-1.jsonl",
        help="Path to an existing records.jsonl to replay with constrained decoding via chat completions.",
    )
    p.add_argument(
        "--replay-use-recorded-information",
        action="store_true",
        help="When replaying, inject recorded <information> into the prompt (still calls retrieval live).",
    )
    p.add_argument(
        "--replay-stop-on-mismatch",
        action="store_true",
        help="Stop replay for a request at first output mismatch.",
    )
    p.add_argument(
        "--replay-constraint",
        default=os.getenv("REPLAY_CONSTRAINT", "auto"),
        choices=["auto", "regex", "ebnf"],
        help="Constraint type for replay: auto, regex, or ebnf. vLLM defaults to ebnf; other engines default to regex.",
    )
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help=(
            "No-thinking replay: strip <think>...</think> from the constraint target "
            "and pass chat_template_kwargs.enable_thinking=False to the LLM server. "
            "Works for sglang and vllm (top-level chat_template_kwargs). Trace file is "
            "NOT modified; output path gets a _no_thinking suffix."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-requests",
        type=int,
        default=500,
        help="Dataset sample count, or with --replay-records: max replay rows (<=0 means entire file).",
    )
    p.add_argument(
        "--rps",
        type=float,
        required=True,
        help=(
            "Requests per second. REPLAY_ARRIVAL_PATTERN selects even (default) "
            "or poisson arrivals. Use -1 for offline burst mode."
        ),
    )
    p.add_argument("--concurrency", type=int, default=256)
    p.add_argument("--llm-concurrency", type=int, default=0, help="Optional extra limit for downstream LLM calls.")
    p.add_argument(
        "--retrieval-concurrency", type=int, default=16,
        help="Maximum in-flight downstream retrieval calls (default: 16).",
    )

    p.add_argument("--max-iterations", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--prompt-version", default=os.getenv("PROMPT_VERSION", "v2"), choices=["v1", "v2"])

    p.add_argument(
        "--llm-engine",
        default=os.getenv("LLM_ENGINE", "auto"),
        help="Serving engine type: auto, openai, sglang, vllm, or continuum.",
    )
    p.add_argument("--llm-base-url", default=os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", "")))
    p.add_argument("--llm-model", default=os.getenv("LLM_MODEL", ""))
    p.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    p.add_argument("--llm-timeout-s", type=float, default=float(os.getenv("LLM_TIMEOUT_S", "6000") or 6000))  # 100 minutes
    p.add_argument("--llm-max-retries", type=int, default=int(os.getenv("LLM_MAX_RETRIES", "5") or 5))
    p.add_argument(
        "--thunderagent-base-url",
        default=os.getenv("THUNDERAGENT_BASE_URL", ""),
        help="If set, release per-question programs via POST {url}/programs/release after each trajectory.",
    )

    p.add_argument("--retrieval-url", default=os.getenv("RETRIEVAL_URL", ""))
    p.add_argument("--retrieval-timeout-s", type=float, default=float(os.getenv("RETRIEVAL_TIMEOUT_S", "6000") or 6000))  # 100 minutes
    p.add_argument("--retrieval-max-retries", type=int, default=int(os.getenv("RETRIEVAL_MAX_RETRIES", "3") or 3))

    p.add_argument("--out-dir", default="./results")
    p.add_argument("--include-trace", action="store_true", help="Include full reasoning trace (large output).")
    p.add_argument("--cold-start-ratio", type=float,
                    default=float(os.getenv("COLD_START_RATIO", "0.2")),
                    help="Fraction of requests considered cold-start for window-based phase analysis (default: 0.2).")
    p.add_argument("--steady-window-size", type=int,
                    default=int(os.getenv("STEADY_WINDOW_SIZE", "5")),
                    help="Sliding window size for auto steady-state detection (default: 5).")
    p.add_argument("--steady-hit-threshold", type=float,
                    default=float(os.getenv("STEADY_HIT_THRESHOLD", "0.5")),
                    help="Prefix cache hit rate threshold for auto steady-state detection (default: 0.5).")
    p.add_argument("--flush-cache-url", default="", help="Optional POST URL to flush LLM cache once before run.")
    return p.parse_args(argv)


async def _maybe_flush_cache(http: httpx.AsyncClient, url: str) -> None:
    u = (url or "").strip()
    if not u:
        return
    resp = await http.post(u, timeout=httpx.Timeout(60.0))
    resp.raise_for_status()


async def _main_async(ns: argparse.Namespace) -> int:
    _ensure_no_proxy_env()

    if not str(ns.llm_base_url or "").strip():
        print("error: missing --llm-base-url (or LLM_BASE_URL)", file=sys.stderr)
        return 2
    if not str(ns.llm_model or "").strip():
        print("error: missing --llm-model (or LLM_MODEL)", file=sys.stderr)
        return 2
    if not str(ns.replay_records or "").strip() and not str(ns.dataset or "").strip():
        print("error: missing --dataset (or set --replay-records)", file=sys.stderr)
        return 2
    if str(ns.replay_records or "").strip() and not str(ns.retrieval_url or "").strip():
        print("error: --replay-records needs --retrieval-url (or RETRIEVAL_URL)", file=sys.stderr)
        return 2
    try:
        ns.llm_engine = _resolve_llm_engine(str(ns.llm_engine or "auto"))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        ns.replay_constraint = _resolve_replay_constraint(str(ns.replay_constraint or "auto"), str(ns.llm_engine))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    out_dir = Path(str(ns.out_dir))
    # NOTE: no-thinking replay: append "_no_thinking" suffix to the
    # output directory (mirrors FlashRAG's run_flashrag_replay.py log-name
    # convention). Trace file itself is NOT modified.
    if bool(getattr(ns, "no_thinking", False)):
        out_dir = out_dir.with_name(out_dir.name + "_no_thinking")
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    summary_path = out_dir / "summary.json"

    if str(ns.replay_records or "").strip():
        questions = _load_replay_records(
            records_jsonl_path=str(ns.replay_records),
            max_records=int(ns.num_requests),
        )
    else:
        questions = _load_dataset_auto(
            dataset_path=str(ns.dataset),
            num_samples=int(ns.num_requests),
            seed=int(ns.seed),
        )
    from orchestration.hybrid_arrivals import EventWriter, load_schedule, wait_for_origin

    hybrid_schedule = load_schedule("search-r1", (str(q.get("id") or q.get("question_id")) for q in questions))
    hybrid_events = EventWriter("search-r1")
    if hybrid_schedule is not None:
        by_id = {str(q.get("id") or q.get("question_id")): q for q in questions}
        questions = [by_id[row["trace_id"]] for row in hybrid_schedule]
    arrivals, arrival_pattern = _generate_arrival_times(
        rps=float(ns.rps),
        total_requests=len(questions),
        seed=int(ns.seed),
        pattern=os.getenv("REPLAY_ARRIVAL_PATTERN", "even"),
    )

    if hybrid_schedule is not None:
        arrivals = [float(row["arrival_offset_s"]) for row in hybrid_schedule]
        arrival_pattern = "hybrid_frozen_manifest"

    req_sem = asyncio.Semaphore(max(1, int(ns.concurrency)))
    llm_sem = asyncio.Semaphore(max(1, int(ns.llm_concurrency) or int(ns.concurrency)))
    retrieval_sem = asyncio.Semaphore(max(1, int(ns.retrieval_concurrency) or int(ns.concurrency)))
    ams_call_hooks = None
    ams_program_hooks = None
    ams_route_component_ids: Tuple[str, ...] = ()
    ams_retrieval_component_ids: Tuple[str, ...] = ()
    ams_llm_component_id = ""
    if os.getenv("AMS_COMPONENT_DEMAND_PATH", "").strip():
        from ams import AMSCallHooks

        ams_call_hooks = AMSCallHooks.from_env()
        if ams_call_hooks is not None:
            ams_call_hooks.flush()
            ams_route_component_ids = ams_call_hooks.declared_component_ids
            requested_retrieval = {
                value.strip()
                for value in os.getenv(
                    "AMS_RETRIEVAL_COMPONENT_IDS", "embedder,vector-index"
                ).split(",")
                if value.strip()
            }
            ams_retrieval_component_ids = tuple(
                component
                for component in ams_route_component_ids
                if component in requested_retrieval
            )
            requested_llm = os.getenv("AMS_LLM_COMPONENT_ID", "").strip()
            if requested_llm:
                if requested_llm not in ams_route_component_ids:
                    raise ValueError(
                        "AMS LLM component is outside the declared route"
                    )
                ams_llm_component_id = requested_llm
    semantic_publisher_config = os.getenv(
        "AMS_SEMANTIC_PUBLISHER_CONFIG", ""
    ).strip()
    if semantic_publisher_config:
        from ams import AMSProgramHooks

        ams_program_hooks = AMSProgramHooks.from_config(
            enabled=True,
            publisher_config_path=semantic_publisher_config,
        )

    replay_tokenizer = None
    if str(ns.replay_records or "").strip() and str(ns.llm_engine) == "sglang":
        try:
            from transformers import AutoTokenizer

            replay_tokenizer = AutoTokenizer.from_pretrained(
                str(ns.llm_model),
                trust_remote_code=True,
                local_files_only=Path(str(ns.llm_model)).exists(),
            )
        except Exception as exc:
            raise RuntimeError(
                "SGLang replay needs the model tokenizer for native session append"
            ) from exc

    if replay_tokenizer is not None and os.getenv("HYBRID_SEARCH_CHAT_TEMPLATE"):
        replay_tokenizer.chat_template = Path(os.environ["HYBRID_SEARCH_CHAT_TEMPLATE"]).read_text()

    cfg = RunConfig(
        max_iterations=int(ns.max_iterations),
        temperature=float(ns.temperature),
        max_tokens=int(ns.max_tokens),
        top_k=int(ns.top_k),
        retrieval_url=str(ns.retrieval_url or ""),
        include_trace=bool(ns.include_trace),
        prompt_version=str(ns.prompt_version),
        replay_use_recorded_information=bool(ns.replay_use_recorded_information),
        replay_stop_on_mismatch=bool(ns.replay_stop_on_mismatch),
        replay_constraint=str(ns.replay_constraint),
        replay_no_thinking=bool(getattr(ns, "no_thinking", False)),
        replay_tokenizer=replay_tokenizer,
        llm_engine=str(ns.llm_engine),
        llm_base_url=str(ns.llm_base_url),
        llm_model=str(ns.llm_model),
        llm_api_key=str(ns.llm_api_key or ""),
        llm_timeout_s=float(ns.llm_timeout_s),
        llm_max_retries=int(ns.llm_max_retries),
        thunderagent_base_url=str(ns.thunderagent_base_url or ""),
        retrieval_timeout_s=float(ns.retrieval_timeout_s),
        retrieval_max_retries=int(ns.retrieval_max_retries),
        ams_call_hooks=ams_call_hooks,
        ams_program_hooks=ams_program_hooks,
        ams_route_component_ids=ams_route_component_ids,
        ams_retrieval_component_ids=ams_retrieval_component_ids,
        ams_llm_component_id=ams_llm_component_id,
    )

    t0 = time.monotonic()
    completed = 0
    success = 0
    acc_count = 0
    acc_correct = 0
    latencies_ms: List[float] = []
    llm_prompt_tokens_total = 0
    llm_cached_tokens_total = 0
    completed_records: List[Dict[str, Any]] = []

    # One shared client to reuse connection pools for both LLM and retrieval.
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=1024), trust_env=True) as http:
        await _maybe_flush_cache(http, str(ns.flush_cache_url or ""))
        if hybrid_schedule is not None:
            t0 = await asyncio.to_thread(wait_for_origin, "search-r1")

        async def _one(i: int, item: Dict[str, Any]) -> Dict[str, Any]:
            delay_s = float(arrivals[i]) if i < len(arrivals) else 0.0
            sleep_s = (t0 + delay_s) - time.monotonic()
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)
            event_fields = {"trace_id": str(item.get("id") or item.get("question_id") or i)}
            if hybrid_schedule is not None:
                event_fields["program_id"] = hybrid_schedule[i]["program_id"]
                event_fields["scheduled_monotonic_ns"] = round((t0 + delay_s) * 1e9)
            hybrid_events.write("program_submit", **event_fields)
            async with req_sem:
                start = time.monotonic()
                hybrid_events.write("worker_start", **event_fields)
                session_id = "sf_" + uuid.uuid4().hex[:16]
                llm_backend_session_id = ""
                is_replay_item = isinstance(item.get("replay_trace_turns"), list) and bool(item.get("replay_trace_turns"))
                if is_replay_item:
                    program_id = str(item.get("question_id") or session_id)
                else:
                    program_id = str(item.get("id") or item.get("question_id") or session_id)
                route_entered = False
                try:
                    if cfg.ams_call_hooks is not None:
                        cfg.ams_call_hooks.enter_route(
                            root_id=session_id,
                            reachable_component_ids=cfg.ams_route_component_ids,
                        )
                        route_entered = True
                    llm_backend_session_id = await _create_backend_session(
                        http=http,
                        llm_engine=cfg.llm_engine,
                        base_url=cfg.llm_base_url,
                        api_key=cfg.llm_api_key,
                        timeout_s=cfg.llm_timeout_s,
                    )
                    if isinstance(item.get("replay_trace_turns"), list) and item.get("replay_trace_turns"):
                        out = await _run_search_r1_replay_once(
                            http=http,
                            llm_sem=llm_sem,
                            retrieval_sem=retrieval_sem,
                            cfg=cfg,
                            question=str(item.get("question") or ""),
                            question_id=str(item.get("question_id") or session_id),
                            replay_trace_turns=list(item.get("replay_trace_turns") or []),
                            session_id=session_id,
                            llm_backend_session_id=llm_backend_session_id,
                        )
                    else:
                        out = await _run_search_r1_once(
                            http=http,
                            llm_sem=llm_sem,
                            retrieval_sem=retrieval_sem,
                            cfg=cfg,
                            question=str(item.get("question") or ""),
                            session_id=session_id,
                            llm_backend_session_id=llm_backend_session_id,
                            question_id=program_id,
                        )
                    err = None
                except BaseException as e:
                    out = {
                        "success": False,
                        "answer": "",
                        "num_searches": 0,
                        "llm_time_ms": 0.0,
                        "retrieval_time_ms": 0.0,
                        "llm_usage": {},
                        "failure_reason": "exception",
                        "trace_turns": [],
                        "reasoning_trace": "",
                    }
                    err = e
                finally:
                    try:
                        await _close_backend_session(
                            http=http,
                            llm_engine=cfg.llm_engine,
                            base_url=cfg.llm_base_url,
                            api_key=cfg.llm_api_key,
                            backend_session_id=llm_backend_session_id,
                            timeout_s=cfg.llm_timeout_s,
                        )
                        if (
                            cfg.ams_program_hooks is not None
                            and llm_backend_session_id
                        ):
                            cfg.ams_program_hooks.continuation_closed(
                                root_id=session_id,
                                continuation_id=session_id,
                            )
                            cfg.ams_program_hooks.root_closed(session_id)
                        if cfg.thunderagent_base_url:
                            await _release_thunderagent_program(
                                http=http,
                                thunderagent_base_url=cfg.thunderagent_base_url,
                                program_id=program_id,
                            )
                    finally:
                        if route_entered:
                            cfg.ams_call_hooks.exit_route(root_id=session_id)
                lat_ms = (time.monotonic() - start) * 1000.0

            record: Dict[str, Any] = {
                "question_id": str(item.get("id") or f"q_{i}"),
                "question": str(item.get("question") or ""),
                "ground_truth": str(item.get("answer") or ""),
                "is_replay": bool(isinstance(item.get("replay_trace_turns"), list) and item.get("replay_trace_turns")),
                "request_index": int(i),
                "arrival_offset_s": float(arrivals[i]) if i < len(arrivals) else 0.0,
                "timestamp": float(time.time()),
                "llm_engine": str(cfg.llm_engine),
                "session_id": session_id,
                "llm_backend_session_id": llm_backend_session_id,
                "latency_ms": float(lat_ms),
                "success": bool(out.get("success", False)) and (err is None),
                "answer": str(out.get("answer") or ""),
                "error": (str(err) if err is not None else ""),
                "num_searches": int(out.get("num_searches", 0) or 0),
                "llm_time_ms": float(out.get("llm_time_ms", 0.0) or 0.0),
                "retrieval_time_ms": float(out.get("retrieval_time_ms", 0.0) or 0.0),
                "llm_usage": out.get("llm_usage") if isinstance(out.get("llm_usage"), dict) else {},
                "failure_reason": out.get("failure_reason"),
            }
            if "replay_mismatch_step" in out:
                record["replay_mismatch_step"] = out.get("replay_mismatch_step")
                record["replay_mismatch_expected"] = out.get("replay_mismatch_expected")
                record["replay_mismatch_actual"] = out.get("replay_mismatch_actual")
            gt = str(record.get("ground_truth") or "").strip()
            if gt:
                pred = str(record.get("answer") or "")
                record["is_correct"] = _check_answer_correctness(pred, gt)
            else:
                record["is_correct"] = None
            if cfg.include_trace:
                tt = out.get("trace_turns")
                record["trace_turns"] = tt if isinstance(tt, list) else []
                record["reasoning_trace"] = str(out.get("reasoning_trace") or "")
            hybrid_events.write("program_terminal", success=record["success"], error=record["error"], **event_fields)
            if hybrid_schedule is not None:
                record["hybrid_program_id"] = hybrid_schedule[i]["program_id"]
                record["scheduled_monotonic_ns"] = round((t0 + delay_s) * 1e9)
            return record

        futs = [asyncio.create_task(_one(i, q)) for i, q in enumerate(questions)]

        flush_every = 20
        with open(records_path, "w", encoding="utf-8", buffering=1) as f:
            pbar = tqdm(total=len(futs), desc="requests", unit="req")
            try:
                for fut in asyncio.as_completed(futs):
                    rec = await fut
                    completed_records.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed += 1
                    if rec.get("success"):
                        success += 1
                    is_correct = rec.get("is_correct")
                    if isinstance(is_correct, bool):
                        acc_count += 1
                        if is_correct:
                            acc_correct += 1
                    try:
                        latencies_ms.append(float(rec.get("latency_ms") or 0.0))
                    except Exception:
                        pass

                    llm_usage = rec.get("llm_usage") if isinstance(rec.get("llm_usage"), dict) else {}
                    if isinstance(llm_usage, dict):
                        pt = llm_usage.get("prompt_tokens")
                        ct = llm_usage.get("cached_tokens")
                        if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                            llm_prompt_tokens_total += int(pt)
                        if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                            llm_cached_tokens_total += int(ct)

                    elapsed = time.monotonic() - t0
                    thr = (completed / elapsed) if elapsed > 0 else 0.0
                    pbar.update(1)
                    if completed % 10 == 0 or completed == len(futs):
                        acc = (float(acc_correct) / float(acc_count)) if acc_count > 0 else None
                        if acc is None:
                            pbar.set_postfix(success=success, throughput=f"{thr:.2f} req/s")
                        else:
                            pbar.set_postfix(success=success, accuracy=f"{acc:.3f}", throughput=f"{thr:.2f} req/s")
                    if completed % flush_every == 0:
                        f.flush()
            finally:
                pbar.close()

    elapsed_s = time.monotonic() - t0
    lat_sorted = sorted(latencies_ms)
    avg_ms = (sum(lat_sorted) / len(lat_sorted)) if lat_sorted else None
    accuracy = (float(acc_correct) / float(acc_count)) if acc_count > 0 else None

    # --- Phase analysis ---
    sorted_records = sorted(completed_records, key=lambda r: r.get("request_index", 0))
    cold_ratio = float(ns.cold_start_ratio)
    total_records = len(sorted_records)
    cold_end_idx = max(1, int(total_records * cold_ratio)) if total_records > 1 else 0

    cold_metrics = _compute_phase_metrics(sorted_records, 0, cold_end_idx) if cold_end_idx > 0 else None
    steady_metrics = _compute_phase_metrics(sorted_records, cold_end_idx, total_records) if cold_end_idx < total_records else None

    auto_transition = _detect_steady_state_auto(
        sorted_records,
        window_size=int(ns.steady_window_size),
        hit_threshold=float(ns.steady_hit_threshold),
    )
    auto_steady_idx = auto_transition if auto_transition is not None else total_records
    auto_cold_metrics = _compute_phase_metrics(sorted_records, 0, auto_steady_idx) if auto_steady_idx > 0 else None
    auto_steady_metrics = _compute_phase_metrics(sorted_records, auto_steady_idx, total_records) if auto_steady_idx < total_records else None

    summary: Dict[str, Any] = {
        "count": int(len(latencies_ms)),
        "success": int(success),
        "success_rate": (float(success) / float(len(latencies_ms))) if latencies_ms else None,
        "accuracy": accuracy,
        "correct_answers": int(acc_correct),
        "accuracy_count": int(acc_count),
        "elapsed_s": float(elapsed_s),
        "throughput_rps": (float(len(latencies_ms)) / float(elapsed_s)) if elapsed_s > 0 else None,
        "latency_ms": {
            "avg": float(avg_ms) if avg_ms is not None else None,
            "p50": _quantile(lat_sorted, 0.50),
            "p90": _quantile(lat_sorted, 0.90),
            "p99": _quantile(lat_sorted, 0.99),
            "min": float(lat_sorted[0]) if lat_sorted else None,
            "max": float(lat_sorted[-1]) if lat_sorted else None,
        },
        "llm_usage": {
            "prompt_tokens_total": int(llm_prompt_tokens_total),
            "cached_tokens_total": int(llm_cached_tokens_total),
            "global_prefix_cache_hit_rate": (
                (float(llm_cached_tokens_total) / float(llm_prompt_tokens_total)) if llm_prompt_tokens_total > 0 else None
            ),
        },
        "phase_analysis": {
            "cold_start_ratio": cold_ratio,
            "window_based": {
                "cold_start": cold_metrics,
                "steady_state": steady_metrics,
                "boundary_request_index": cold_end_idx,
            },
            "auto_detected": {
                "cold_start": auto_cold_metrics,
                "steady_state": auto_steady_metrics,
                "transition_request_index": auto_transition,
                "detection_window_size": int(ns.steady_window_size),
                "detection_hit_threshold": float(ns.steady_hit_threshold),
            },
        },
        "config": {
            "dataset": str(ns.dataset or ""),
            "replay_records": str(ns.replay_records or ""),
            "replay_use_recorded_information": bool(ns.replay_use_recorded_information),
            "replay_stop_on_mismatch": bool(ns.replay_stop_on_mismatch),
            "replay_constraint": str(ns.replay_constraint),
            "no_thinking": bool(getattr(ns, "no_thinking", False)),
            "seed": int(ns.seed),
            "num_requests": int(ns.num_requests),
            "rps": float(ns.rps),
            "arrival_pattern": arrival_pattern,
            "concurrency": int(ns.concurrency),
            "llm_concurrency": int(ns.llm_concurrency) or int(ns.concurrency),
            "retrieval_concurrency": int(ns.retrieval_concurrency) or int(ns.concurrency),
            "max_iterations": int(ns.max_iterations),
            "top_k": int(ns.top_k),
            "temperature": float(ns.temperature),
            "max_tokens": int(ns.max_tokens),
            "prompt_version": str(ns.prompt_version),
            "llm_engine": str(ns.llm_engine),
            "llm_base_url": str(ns.llm_base_url),
            "llm_model": str(ns.llm_model),
            "thunderagent_base_url": str(ns.thunderagent_base_url or ""),
            "retrieval_url": str(ns.retrieval_url or ""),
            "ams_component_demand_path": os.getenv(
                "AMS_COMPONENT_DEMAND_PATH", ""
            ),
            "ams_semantic_publisher_config": semantic_publisher_config,
            "ams_retrieval_component_ids": list(ams_retrieval_component_ids),
            "sglang_session_enabled": _sglang_session_enabled(),
            "program_signal_enabled": _program_signal_enabled(),
            "include_trace": bool(ns.include_trace),
        },
        "artifacts": {
            "records_jsonl": str(records_path),
            "summary_json": str(summary_path),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    if ams_call_hooks is not None:
        ams_call_hooks.close()
    if ams_program_hooks is not None:
        ams_program_hooks.close()

    _print_phase_summary(summary, sorted_records, cold_end_idx, auto_transition)

    print(f"wrote: {records_path}", file=sys.stderr)
    print(f"wrote: {summary_path}", file=sys.stderr)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parse_args(sys.argv[1:] if argv is None else argv)
    return asyncio.run(_main_async(ns))


if __name__ == "__main__":
    raise SystemExit(main())
