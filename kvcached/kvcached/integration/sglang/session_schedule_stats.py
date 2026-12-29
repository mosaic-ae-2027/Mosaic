# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Per-session scheduling statistics for session-aware scheduling policies."""

from __future__ import annotations

import collections
import dataclasses
import math
import os
import time
from typing import Any

_STATS_ATTR = "_kvcached_session_schedule_stats"
_GLOBAL_EMA_SESSION_LEN_ATTR = "_kvcached_ema_session_length"
_GAP_SAMPLES_ATTR = "_kvcached_gap_samples"
_PROTECTION_WINDOW_CACHE_ATTR = "_kvcached_protection_window_cache"

_EMA_ALPHA_ENV = "KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA"
_EMA_ALPHA_INTERVAL_ENV = "KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA_INTERVAL"
_REMAINING_DECAY_ENV = "KVCACHED_SGLANG_SCHEDULE_REMAINING_DECAY"
_FUTURE_DISCOUNT_ENV = "KVCACHED_SGLANG_SCHEDULE_FUTURE_DISCOUNT"
_RESERVE_QUANTILE_ENV = "KVCACHED_SGLANG_SCHEDULE_RESERVE_QUANTILE"
_PROTECTION_PERCENTILE_ENV = "KVCACHED_SGLANG_PROTECTION_PERCENTILE"
_PROTECTION_FRACTION_ENV = "KVCACHED_SGLANG_PROTECTION_FRACTION"
_DEFAULT_EMA_ALPHA = 0.3
_DEFAULT_EMA_ALPHA_INTERVAL = 0.3
_DEFAULT_REMAINING_DECAY = 0.14
_DEFAULT_FUTURE_DISCOUNT = 0.5
_DEFAULT_RESERVE_QUANTILE = 0.95
_DEFAULT_PROTECTION_PERCENTILE = 0.75
_DEFAULT_PROTECTION_FRACTION = 0.0
_OUTPUT_HISTORY_MAXLEN = 32
_RESERVE_HISTORY_N_MIN = 4
_GAP_SAMPLES_MAXLEN = 256
_PROTECTION_N_MIN = 8
_PROTECTION_RECOMPUTE_EVERY = 16
_GAP_SAMPLE_MAX_S = 120.0


@dataclasses.dataclass
class SessionScheduleStats:
    """EMA statistics tracked per session for scheduling decisions."""

    ema_output_len: float = 0.0
    last_output_len: int = 0
    last_request_time: float = 0.0
    avg_inter_request_interval: float = 0.0
    request_count: int = 0
    first_request_time: float = 0.0  # session decision-clock time
    # Distribution + multi-turn signals for tail-aware reservation (1A/1B).
    output_history: collections.deque = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=_OUTPUT_HISTORY_MAXLEN)
    )
    ema_tool_output_len: float = 0.0
    last_input_len: int = 0
    # Clean completion-time signal for hard protection (decoupled from
    # request-processing time that contaminates ``last_request_time``).
    last_completion_time: float = 0.0
    # Scalar snapshot for full-prompt ownership sessions, which do not have
    # native Session.req_nodes/rid chains. Consumed once on the next arrival.
    pending_completion_lengths: tuple[int, int] | None = None


def _ema_alpha() -> float:
    try:
        return float(os.getenv(_EMA_ALPHA_ENV, str(_DEFAULT_EMA_ALPHA)))
    except (ValueError, TypeError):
        return _DEFAULT_EMA_ALPHA


def _ema_alpha_interval() -> float:
    try:
        return float(os.getenv(_EMA_ALPHA_INTERVAL_ENV, str(_DEFAULT_EMA_ALPHA_INTERVAL)))
    except (ValueError, TypeError):
        return _DEFAULT_EMA_ALPHA_INTERVAL


def _reserve_quantile() -> float:
    try:
        q = float(os.getenv(_RESERVE_QUANTILE_ENV, str(_DEFAULT_RESERVE_QUANTILE)))
    except (ValueError, TypeError):
        return _DEFAULT_RESERVE_QUANTILE
    if q < 0.0:
        return 0.0
    if q > 1.0:
        return 1.0
    return q


def _protection_percentile() -> float:
    try:
        q = float(os.getenv(_PROTECTION_PERCENTILE_ENV, str(_DEFAULT_PROTECTION_PERCENTILE)))
    except (ValueError, TypeError):
        return _DEFAULT_PROTECTION_PERCENTILE
    if q < 0.0:
        return 0.0
    if q > 1.0:
        return 1.0
    return q


def _protection_fraction() -> float:
    try:
        f = float(os.getenv(_PROTECTION_FRACTION_ENV, str(_DEFAULT_PROTECTION_FRACTION)))
    except (ValueError, TypeError):
        return _DEFAULT_PROTECTION_FRACTION
    if f < 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


def _quantile(samples: Any, q: float) -> float:
    """Return the q-quantile of *samples* (sequence of numbers).

    Simple nearest-rank method; samples is small (<= deque maxlen).
    """
    if not samples:
        return 0.0
    sorted_samples = sorted(samples)
    n = len(sorted_samples)
    if q <= 0.0:
        return float(sorted_samples[0])
    if q >= 1.0:
        return float(sorted_samples[-1])
    idx = int(math.ceil(q * n)) - 1
    if idx < 0:
        idx = 0
    if idx >= n:
        idx = n - 1
    return float(sorted_samples[idx])


def get_session_stats_registry(tree_cache: Any) -> dict[str, SessionScheduleStats]:
    """Lazy-init and return the stats dict on *tree_cache*."""
    registry = getattr(tree_cache, _STATS_ATTR, None)
    if registry is None:
        registry: dict[str, SessionScheduleStats] = {}
        setattr(tree_cache, _STATS_ATTR, registry)
    return registry


def get_session_stats(tree_cache: Any, session_id: str) -> SessionScheduleStats:
    """Get-or-create stats for *session_id*."""
    registry = get_session_stats_registry(tree_cache)
    stats = registry.get(session_id)
    if stats is None:
        stats = SessionScheduleStats()
        registry[session_id] = stats
    return stats


def _cur_input_len(cur_req: Any) -> int:
    """Best-effort full input token length of the current arriving request."""
    if cur_req is None:
        return 0
    for attr in ("input_ids", "origin_input_ids", "input_token_ids"):
        ids = getattr(cur_req, attr, None)
        if ids:
            try:
                return len(ids)
            except TypeError:
                continue
    # Some request shapes carry an explicit length.
    for attr in ("input_token_len", "input_len", "prompt_tokens"):
        val = getattr(cur_req, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return 0


def update_session_stats_on_arrival(
    tree_cache: Any,
    session_id: str,
    prev_req: Any = None,
    cur_req: Any = None,
    now: float | None = None,
) -> None:
    """Update EMA fields from the previous request's output.

    Called on every arrival. A legacy session can supply ``prev_req``;
    full-prompt sessions consume the scalar snapshot recorded at completion.
    First and pipelined arrivals without a completed turn only update timing
    and input length, never fabricate an output sample.

    When ``cur_req`` is provided, also back-computes the tool output length
    contributed between turns (``cur_input_len - last_input_len - prev_output_len``)
    and updates ``ema_tool_output_len`` so 1B can account for input-side growth.
    """
    if now is None:
        from kvcached.integration.sglang.session_admission_controller import _decision_time

        now = _decision_time(tree_cache)

    stats = get_session_stats(tree_cache, session_id)
    previous_input_len = stats.last_input_len
    output_len = None
    if prev_req is not None:
        output_len = len(getattr(prev_req, "output_ids", None) or [])
        previous_input_len = _cur_input_len(prev_req) or previous_input_len
    elif stats.pending_completion_lengths is not None:
        previous_input_len, output_len = stats.pending_completion_lengths
    stats.pending_completion_lengths = None
    alpha = _ema_alpha()
    alpha_iv = _ema_alpha_interval()

    if output_len is not None:
        if not stats.output_history:
            stats.ema_output_len = float(output_len)
        else:
            stats.ema_output_len = (1.0 - alpha) * stats.ema_output_len + alpha * output_len
        stats.last_output_len = output_len

    if stats.last_request_time > 0.0:
        interval = now - stats.last_request_time
        if stats.request_count <= 1:
            stats.avg_inter_request_interval = interval
        else:
            stats.avg_inter_request_interval = (
                (1.0 - alpha_iv) * stats.avg_inter_request_interval
                + alpha_iv * interval
            )

    # Observed tool-gap sample (clean: from completion to this arrival).
    if output_len is not None and stats.last_completion_time > 0.0:
        gap = now - stats.last_completion_time
        record_session_gap(tree_cache, gap)

    # Per-session output distribution for tail-aware reservation (1A).
    if output_len is not None and output_len > 0:
        stats.output_history.append(int(output_len))

    # Tool-side growth back-computed from current arrival vs previous turn.
    cur_input_len = _cur_input_len(cur_req)
    if output_len is not None and cur_input_len > 0 and previous_input_len > 0:
        tool_output = cur_input_len - previous_input_len - output_len
        if tool_output > 0:
            if stats.ema_tool_output_len <= 0.0:
                stats.ema_tool_output_len = float(tool_output)
            else:
                stats.ema_tool_output_len = (
                    (1.0 - alpha) * stats.ema_tool_output_len + alpha * tool_output
                )
    if cur_input_len > 0:
        stats.last_input_len = cur_input_len

    stats.last_request_time = now
    stats.request_count += 1


def ensure_session_first_request_time(
    tree_cache: Any,
    session_id: str,
    now: float | None = None,
) -> None:
    """Record the decision-clock time of the session's first request if unset.

    Idempotent: subsequent calls for the same session are no-ops.
    """
    stats = get_session_stats(tree_cache, session_id)
    if stats.first_request_time == 0.0:
        if now is None:
            from kvcached.integration.sglang.session_admission_controller import _decision_time

            now = _decision_time(tree_cache)
        stats.first_request_time = now


def clear_session_stats(tree_cache: Any, session_id: str) -> None:
    """Remove stats for *session_id* (called on session close)."""
    registry = getattr(tree_cache, _STATS_ATTR, None)
    if registry is not None:
        registry.pop(session_id, None)


# ---------------------------------------------------------------------------
# Completion time + gap distribution (used by hard protection)
# ---------------------------------------------------------------------------


def update_session_stats_on_completion(
    tree_cache: Any, session_id: str, completion_ts: float, req: Any = None
) -> None:
    """Record the time at which a session's current request completed.

    Retain scalar turn lengths, never the request or its token/KV buffers.
    """
    stats = get_session_stats(tree_cache, session_id)
    stats.last_completion_time = completion_ts
    if req is not None:
        stats.pending_completion_lengths = (
            _cur_input_len(req), len(getattr(req, "output_ids", None) or [])
        )


def _get_gap_samples(tree_cache: Any) -> collections.deque:
    samples = getattr(tree_cache, _GAP_SAMPLES_ATTR, None)
    if samples is None:
        samples = collections.deque(maxlen=_GAP_SAMPLES_MAXLEN)
        setattr(tree_cache, _GAP_SAMPLES_ATTR, samples)
    return samples


def record_session_gap(tree_cache: Any, gap_seconds: float) -> None:
    """Append an observed completion-to-arrival gap to the sliding window.

    Rejects non-positive values and obvious outliers above ``_GAP_SAMPLE_MAX_S``
    to avoid a single stuck session dominating the buffer.  Invalidates the
    cached protection window lazily by resetting the compute counter when the
    buffer grows by ``_PROTECTION_RECOMPUTE_EVERY`` samples.
    """
    if gap_seconds <= 0.0 or gap_seconds >= _GAP_SAMPLE_MAX_S:
        return
    samples = _get_gap_samples(tree_cache)
    samples.append(float(gap_seconds))
    cache = getattr(tree_cache, _PROTECTION_WINDOW_CACHE_ATTR, None)
    if cache is None:
        return
    since_compute, _value = cache
    since_compute += 1
    if since_compute >= _PROTECTION_RECOMPUTE_EVERY:
        # Mark cache stale; next ``get_protection_window`` will recompute.
        setattr(tree_cache, _PROTECTION_WINDOW_CACHE_ATTR, (since_compute, None))
    else:
        setattr(tree_cache, _PROTECTION_WINDOW_CACHE_ATTR, (since_compute, _value))


def get_protection_window(tree_cache: Any) -> Any:
    """Return the current ``T_protect`` in seconds, or ``None`` if unset.

    Caches the quantile value on ``tree_cache`` and recomputes only when the
    sample buffer has grown by ``_PROTECTION_RECOMPUTE_EVERY`` since the last
    computation.  Returns ``None`` when fewer than ``_PROTECTION_N_MIN`` samples
    are available (cold start) — callers treat this as "protection disabled".
    """
    samples = getattr(tree_cache, _GAP_SAMPLES_ATTR, None)
    if samples is None or len(samples) < _PROTECTION_N_MIN:
        return None
    cache = getattr(tree_cache, _PROTECTION_WINDOW_CACHE_ATTR, None)
    if cache is not None:
        _since_compute, value = cache
        if value is not None:
            return value
    value = _quantile(samples, _protection_percentile())
    setattr(tree_cache, _PROTECTION_WINDOW_CACHE_ATTR, (0, value))
    return value


# ---------------------------------------------------------------------------
# 1A: Predicted Output Reservation
# ---------------------------------------------------------------------------

def session_aware_max_new_tokens(req: Any, tree_cache: Any, clip: int) -> int:
    """Predict output tokens for budget reservation.

    Returns a session-aware estimate of ``max_new_tokens`` to replace the
    worst-case ``CLIP_MAX_NEW_TOKENS``.

    Prediction strategy (in priority order):
      1. If the session has >= _RESERVE_HISTORY_N_MIN recent samples, return
         the configured quantile (default P95) of ``output_history``.  This is
         tail-aware and directly controls retract probability.
      2. Otherwise fall back to ``clip`` to stay conservative on cold start.
    """
    session_id = getattr(req, "session_id", None)
    if not session_id:
        return clip

    registry = getattr(tree_cache, _STATS_ATTR, None)
    stats = registry.get(session_id) if registry else None
    if stats is None:
        return clip

    history = stats.output_history
    if history and len(history) >= _RESERVE_HISTORY_N_MIN:
        q = _reserve_quantile()
        reserve = int(math.ceil(_quantile(history, q)))
        if reserve <= 0:
            return clip
        return min(reserve, clip)

    return clip


# ---------------------------------------------------------------------------
# 1B: Future-Turn KV Reservation
# ---------------------------------------------------------------------------

def update_ema_session_length(tree_cache: Any, completed_turn_count: int) -> None:
    """Update the global EMA of session lengths.  Called on session close."""
    if completed_turn_count <= 0:
        return
    alpha = 0.1
    current = float(getattr(tree_cache, _GLOBAL_EMA_SESSION_LEN_ATTR, 0.0) or 0.0)
    if current <= 0:
        new_val = float(completed_turn_count)
    else:
        new_val = (1.0 - alpha) * current + alpha * completed_turn_count
    setattr(tree_cache, _GLOBAL_EMA_SESSION_LEN_ATTR, new_val)


def estimate_remaining_turns(tree_cache: Any, current_request_count: int) -> float:
    """Exponential-decay model for remaining turns.

    ``remaining(k) = L * exp(-λ * k)`` where *L* is the EMA session length
    and *k* is the current request count.
    """
    ema_len = float(getattr(tree_cache, _GLOBAL_EMA_SESSION_LEN_ATTR, 0.0) or 0.0)
    if ema_len <= 0:
        return 50.0  # fallback: no completed sessions yet
    try:
        decay = float(os.getenv(_REMAINING_DECAY_ENV, str(_DEFAULT_REMAINING_DECAY)))
    except (ValueError, TypeError):
        decay = _DEFAULT_REMAINING_DECAY
    return max(ema_len * math.exp(-decay * current_request_count), 1.0)


def session_future_reservation(
    tree_cache: Any, stats: SessionScheduleStats, ema_output: float
) -> int:
    """Estimate KV growth from future turns for budget reservation.

    Per-turn growth = output tokens + tool-output tokens that get appended to
    the next turn's input (back-computed in ``update_session_stats_on_arrival``).
    Falls back to output-only when no tool-output history yet.
    """
    if stats is None or stats.request_count < 2 or ema_output <= 0:
        return 0

    remaining = estimate_remaining_turns(tree_cache, stats.request_count)
    tool_growth = float(stats.ema_tool_output_len) if stats.ema_tool_output_len > 0 else 0.0
    per_turn_growth = float(ema_output) + tool_growth
    future_kv_growth = per_turn_growth * remaining

    try:
        discount = float(os.getenv(_FUTURE_DISCOUNT_ENV, str(_DEFAULT_FUTURE_DISCOUNT)))
    except (ValueError, TypeError):
        discount = _DEFAULT_FUTURE_DISCOUNT

    return int(future_kv_growth * discount)
