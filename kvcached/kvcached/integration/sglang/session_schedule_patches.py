"""Session-aware scheduling patches for SGLang's ``schedule_policy`` module.

Introduces the ``session`` schedule policy (``--schedule-policy session``) with
independently toggleable sub-features:

* **1A — Predicted Output Reservation** (``KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT``):
  Replaces the worst-case ``CLIP_MAX_NEW_TOKENS`` decode reservation with
  session-level EMA output prediction, freeing ~94% of wasted budget.
* **1B — Future-Turn KV Reservation** (``KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE``):
  Reserves additional budget for the session's future turns using an exponential
  decay model of remaining turns, preventing cache thrashing from over-admission.

Scheduling order: LPM with optional aging (``KVCACHED_SGLANG_SCHEDULE_AGING``).

* **2 — Aging** (``KVCACHED_SGLANG_SCHEDULE_AGING``):
  Adds an exponential-approach time bonus to LPM sort keys, preventing
  starvation of requests with low prefix match.  The time constant is
  session-aware: established sessions age slower (they benefit more from LPM).

All patches are registered only under ``FEATURE_SESSION_SCHEDULING``.  The
legacy ``session`` umbrella flag expands to that feature for compatibility.
"""

from __future__ import annotations

import math
import os
import time
import types
from typing import Any

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.sglang.session_admission_controller import (
    _decision_time,
    _admission_enabled,
    _device_capacity_tokens,
    _gpu_capacity_tokens,
    defer_admission_for_capacity,
    is_session_paused,
    notify_session_admitted,
)
from kvcached.integration.sglang.session_kvcache_helpers import (
    release_session_protection,
)
from kvcached.integration.sglang.ame_semantic_retention import (
    release_semantic_session_protection,
)
from kvcached.integration.sglang.session_schedule_stats import (
    get_session_stats_registry,
    session_aware_max_new_tokens,
    session_future_reservation,
)
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

_POLICY_NAME = "session"

_PREDICTED_OUTPUT_ENV = "KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT"
_FUTURE_RESERVE_ENV = "KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE"
_AGING_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING"
_AGING_TAU_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_TAU"
_AGING_GAMMA_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_GAMMA"
_AGING_BETA_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_BETA"
_DEFAULT_AGING_TAU = 30.0
_DEFAULT_AGING_GAMMA = 0.8
_DEFAULT_AGING_BETA = 0.5

_SEMANTIC_PRIORITY_ENV = "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY"
_SEMANTIC_FUTURE_RESERVE_ENV = "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE"
_SEMANTIC_FUTURE_DISCOUNT_ENV = "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_DISCOUNT"


def _bool_env(name: str) -> bool:
    return os.getenv(name, "false").lower() in ("true", "1")


def _predicted_output_enabled() -> bool:
    return _bool_env(_PREDICTED_OUTPUT_ENV)


def _future_reserve_enabled() -> bool:
    return _bool_env(_FUTURE_RESERVE_ENV)


def _aging_enabled() -> bool:
    return _bool_env(_AGING_ENV)


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


def _aging_tau() -> float:
    return _float_env(_AGING_TAU_ENV, _DEFAULT_AGING_TAU)


def _aging_gamma() -> float:
    return _float_env(_AGING_GAMMA_ENV, _DEFAULT_AGING_GAMMA)


def _aging_beta() -> float:
    return _float_env(_AGING_BETA_ENV, _DEFAULT_AGING_BETA)


def _semantic_priority_enabled() -> bool:
    """Enable the private PL-to-CMM continuation locality hint.

    The GMM never sees this state.  The CMM only uses its local protection
    registries to keep an already materialized continuation ahead of unrelated
    first-turn work while it is waiting for admission.
    """

    return _bool_env(_SEMANTIC_PRIORITY_ENV)


def _semantic_future_reserve_enabled() -> bool:
    """Enable a small future-turn reserve only for PL-owned sessions."""

    return _bool_env(_SEMANTIC_FUTURE_RESERVE_ENV)


def _semantic_future_discount() -> float:
    try:
        return max(
            0.0,
            min(1.0, float(os.getenv(_SEMANTIC_FUTURE_DISCOUNT_ENV, "0.25"))),
        )
    except (TypeError, ValueError):
        return 0.25


def _semantic_session_rank(tree_cache: Any, session_id: Any) -> int:
    """Return a component-private continuation rank (lower is better).

    Exact PL retention is the safety tier, completion-event PL leases are the
    bounded provisional tier, and the native completion-gap hold is a final
    locality hint.  Unknown sessions retain ordinary LPM ordering.
    """

    if tree_cache is None or not session_id:
        return 3
    sid = str(session_id)
    if sid in (getattr(tree_cache, "_kvcached_ame_semantic_protection_set", None) or {}):
        return 0
    if sid in (getattr(tree_cache, "_kvcached_ame_semantic_provisional_set", None) or {}):
        return 1
    if sid in (getattr(tree_cache, "_kvcached_session_protection_set", None) or {}):
        return 2
    return 3


def _semantic_lpm_sort(waiting_queue: list, tree_cache: Any) -> None:
    """Stablely refine LPM order with CMM-private continuation locality."""

    if not _semantic_priority_enabled() or tree_cache is None:
        return
    # The original session admission gate remains the outer authority.  PL
    # may refine order only *within* its admitted/paused partitions; otherwise
    # an exact-continuation hint could pull a PAUSED request back ahead of the
    # runnable prefix and invalidate the controller's commit protocol.
    waiting_queue.sort(
        key=lambda req: (
            int(
                _admission_enabled()
                and is_session_paused(
                    tree_cache, getattr(req, "session_id", None)
                )
            ),
            _semantic_session_rank(
                tree_cache, getattr(req, "session_id", None)
            ),
        )
    )


def _native_admission_demand(req: Any, clip: int) -> int:
    """Return the private bound used by native PrefillAdder for one request."""

    extend = max(0, int(getattr(req, "extend_input_len", 0) or 0))
    sampling = getattr(req, "sampling_params", None)
    generation = max(0, int(getattr(sampling, "max_new_tokens", 0) or 0))
    return extend + min(generation, max(0, int(clip)))


def _is_true_component_capacity_stall(
    adder: Any, tree_cache: Any, req: Any, clip: int
) -> bool:
    """Distinguish true component-budget shortfall from transient batch saturation.

    ``PrefillAdder.add_one_req`` returns ``NO_TOKEN`` on ordinary continuous-
    batching ticks whenever already-running decode requests or earlier admitted
    prefill requests temporarily exhaust ``rem_total_tokens``.  Flipping an
    admitted ``ACTIVE`` session to ``PAUSED`` in that transient case removes its
    footprint from ``_compute_required`` and pumps unrelated paused sessions
    into a round-robin churn loop.

    A genuine component-capacity stall occurs only when either:
      1. no work is running and nothing could be admitted in this pass
         (empty-engine head-of-line stall), or
      2. the single request's native demand reaches or exceeds the component's
         current total KV capacity (e.g. after a dynamic GMM shrink).
    """
    demand = _native_admission_demand(req, clip)
    cap = _device_capacity_tokens(tree_cache) if tree_cache is not None else 0
    if cap > 0 and demand >= cap:
        return True
    if getattr(adder, "can_run_list", None):
        return False
    running_batch = getattr(adder, "running_batch", None)
    running_reqs = (
        getattr(running_batch, "reqs", None)
        if running_batch is not None
        else None
    )
    if running_reqs:
        return False
    return True


# ---------------------------------------------------------------------------
# ServerArgsPatch — inject "session" into --schedule-policy CLI choices
# ---------------------------------------------------------------------------

class SessionServerArgsPatch(VersionAwarePatch, BasePatch):
    """Add ``session`` to the ``--schedule-policy`` argparse choices."""

    library = "sglang"
    target_module = "sglang.srt.server_args"
    target_class = "ServerArgs"
    patch_name = "session_server_args"

    def apply(self, args_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self._do_patch(args_mod)

    @version_range(SGLANG_ALL_RANGE)
    def _do_patch(self, args_mod: types.ModuleType) -> bool:
        ServerArgs = self._get_target_class(args_mod)
        if ServerArgs is None:
            return False

        marker = "__kvcached_session_server_args__"
        if getattr(ServerArgs, marker, False):
            return True

        original_add_cli = getattr(ServerArgs, "add_cli_args", None)
        if original_add_cli is None:
            return False

        @staticmethod
        def _wrapped_add_cli_args(parser, *args, **kwargs):
            original_add_cli(parser, *args, **kwargs)
            for action in parser._actions:
                if any(
                    opt in ("--schedule-policy", "--schedule_policy")
                    for opt in action.option_strings
                ):
                    if action.choices is not None and _POLICY_NAME not in action.choices:
                        if isinstance(action.choices, list):
                            action.choices.append(_POLICY_NAME)
                        else:
                            action.choices = list(action.choices) + [_POLICY_NAME]
                    break

        ServerArgs.add_cli_args = _wrapped_add_cli_args
        setattr(ServerArgs, marker, True)
        logger.debug("session_server_args patched: --schedule-policy choices")
        return True


# ---------------------------------------------------------------------------
# SessionSchedulePolicyPatch — scheduling + batching budget patches
# ---------------------------------------------------------------------------

class SessionSchedulePolicyPatch(VersionAwarePatch, BasePatch):
    """Inject ``--schedule-policy session`` and session-aware batching budget.

    Patches:
    * ``SchedulePolicy.calc_priority`` — LPM sort
    * ``PrefillAdder`` — predicted output reservation (1A), future-turn
      reservation (1B)
    """

    library = "sglang"
    target_module = "sglang.srt.managers.schedule_policy"
    target_class = None
    patch_name = "session_schedule_policy"

    def apply(self, policy_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self._do_patch(policy_mod)

    def can_apply(self, target_module: types.ModuleType) -> bool:
        return hasattr(target_module, "SchedulePolicy") and hasattr(
            target_module, "CacheAwarePolicy"
        )

    @version_range(SGLANG_ALL_RANGE)
    def _do_patch(self, policy_mod: types.ModuleType) -> bool:
        SchedulePolicy = getattr(policy_mod, "SchedulePolicy", None)
        CacheAwarePolicy = getattr(policy_mod, "CacheAwarePolicy", None)
        PrefillAdder = getattr(policy_mod, "PrefillAdder", None)
        CLIP = getattr(policy_mod, "CLIP_MAX_NEW_TOKENS", 4096)
        if SchedulePolicy is None or CacheAwarePolicy is None:
            return False

        marker = "__kvcached_session_schedule_policy__"
        if getattr(SchedulePolicy, marker, False):
            return True

        patched_any = False

        # --- 1. Patch _validate_and_adjust_policy to accept "session" ---
        original_validate = getattr(SchedulePolicy, "_validate_and_adjust_policy", None)
        if original_validate is not None and not getattr(
            original_validate, "__kvcached_session_validate__", False
        ):

            def _patched_validate(self, policy, tree_cache):
                if policy == _POLICY_NAME:
                    if getattr(tree_cache, "disable", True):
                        return original_validate(self, "fcfs", tree_cache)
                    return _POLICY_NAME
                return original_validate(self, policy, tree_cache)

            _patched_validate.__kvcached_session_validate__ = True
            SchedulePolicy._validate_and_adjust_policy = _patched_validate
            patched_any = True

        # --- 2. Wrap calc_priority: LPM sort ---
        original_calc = getattr(SchedulePolicy, "calc_priority", None)
        original_compute = getattr(SchedulePolicy, "_compute_prefix_matches", None)
        if original_calc is not None:

            def _wrapped_calc_priority(self, waiting_queue, running_batch=None):
                if self.policy != _POLICY_NAME:
                    return original_calc(self, waiting_queue, running_batch)

                # Large-queue fallback
                if len(waiting_queue) > 512:
                    return False

                # Stamp enqueue time on new arrivals. TP ranks use the same
                # logical scheduler clock so aging cannot reorder one rank's
                # batch differently from its peers.
                tree_cache_attr = getattr(self, "tree_cache", None)
                now = (
                    _decision_time(tree_cache_attr)
                    if tree_cache_attr is not None
                    else time.monotonic()
                )
                for req in waiting_queue:
                    if not hasattr(req, '_kvcached_enqueue_time'):
                        req._kvcached_enqueue_time = now

                # Admission controller: partition paused sessions out BEFORE
                # ``original_compute`` so paused requests (which cannot be
                # admitted on this tick and often have their prefixes evicted
                # to host HiCache) do not trigger O(tokens) Radix prefix
                # scans and dummy ``waiting_queue_radix_tree`` allocations on
                # every single decode step.
                paused_reqs = []
                runnable_reqs = waiting_queue
                if tree_cache_attr is not None and _admission_enabled():
                    runnable_reqs = []
                    for req in waiting_queue:
                        sid = getattr(req, "session_id", None)
                        if sid and is_session_paused(tree_cache_attr, sid):
                            paused_reqs.append(req)
                        else:
                            runnable_reqs.append(req)
                    if not runnable_reqs:
                        return True

                # LPM sort (reuse existing prefix match + sort on runnable subset)
                temporary_deprioritized = original_compute(
                    self, runnable_reqs, CacheAwarePolicy.LPM
                )

                if _aging_enabled():
                    _aging_aware_sort(
                        runnable_reqs, temporary_deprioritized,
                        tree_cache_attr,
                        _aging_tau(), _aging_gamma(), _aging_beta(),
                        now=now,
                    )
                else:
                    SchedulePolicy._sort_by_longest_prefix(
                        runnable_reqs, temporary_deprioritized
                    )

                # Preserve LPM order within each semantic tier while putting
                # a program-confirmed continuation before cold work.
                _semantic_lpm_sort(runnable_reqs, tree_cache_attr)

                if runnable_reqs is not waiting_queue:
                    waiting_queue[:] = runnable_reqs + paused_reqs

                return True

            SchedulePolicy.calc_priority = _wrapped_calc_priority
            patched_any = True

        # --- 3. PrefillAdder: session-aware budget (1A + 1B) + admission gate ---
        if PrefillAdder is not None and (
            _predicted_output_enabled()
            or _future_reserve_enabled()
            or _semantic_future_reserve_enabled()
            or _admission_enabled()
        ):
            if not getattr(PrefillAdder, "__kvcached_session_budget__", False):
                original_add_one = PrefillAdder.add_one_req

                def _patched_add_one_req(self_adder, req, has_chunked_req, truncation_align_size=None):
                    # Admission controller gate: paused sessions are pushed to
                    # the end of waiting_queue by ``_wrapped_calc_priority``;
                    # when the loop reaches one, return OTHER to break out (the
                    # remaining queue is all paused sessions so we lose no
                    # admissions).
                    sid = getattr(req, "session_id", None)
                    tree_cache_attr = getattr(self_adder, "tree_cache", None)
                    if _admission_enabled() and sid and tree_cache_attr is not None:
                        if is_session_paused(tree_cache_attr, sid):
                            from sglang.srt.managers.schedule_policy import (
                                AddReqResult,
                            )
                            return AddReqResult.OTHER
                        sampling = getattr(req, "sampling_params", None)
                        if bool(getattr(sampling, "ignore_eos", False)):
                            prefix_indices = getattr(req, "prefix_indices", None)
                            prefix_len = 0 if prefix_indices is None else len(prefix_indices)
                            extend_len = max(0, int(getattr(req, "extend_input_len", 0) or 0))
                            gen_len = max(0, int(getattr(sampling, "max_new_tokens", 0) or 0))
                            output_ids = getattr(req, "output_ids", None)
                            out_so_far = 0 if output_ids is None else len(output_ids)
                            page_sz = max(1, int(getattr(self_adder, "page_size", 1) or 1))
                            guaranteed_peak = (
                                prefix_len
                                + extend_len
                                + max(0, gen_len - out_so_far)
                                + page_sz
                            )
                            gpu_cap = _gpu_capacity_tokens(tree_cache_attr)
                            if gpu_cap > 0 and guaranteed_peak >= gpu_cap:
                                defer_admission_for_capacity(
                                    tree_cache_attr,
                                    sid,
                                    guaranteed_peak,
                                )
                                from sglang.srt.managers.schedule_policy import (
                                    AddReqResult,
                                )
                                return AddReqResult.NO_TOKEN

                    result = original_add_one(
                        self_adder,
                        req,
                        has_chunked_req,
                        truncation_align_size,
                    )

                    if req in self_adder.can_run_list:
                        if sid and tree_cache_attr is not None:
                            # Capture the PL tier before admission releases
                            # its local exact/provisional hold.
                            req._kvcached_ame_semantic_rank = _semantic_session_rank(
                                tree_cache_attr, sid
                            )
                        # A queued request now owns native scheduler capacity;
                        # only at this point may its prior soft completion/PL
                        # hold yield.  Releasing on arrival lets a long queue
                        # evict exactly the prefix the semantic hint intended
                        # to preserve.
                        if sid and tree_cache_attr is not None:
                            release_session_protection(tree_cache_attr, sid)
                            release_semantic_session_protection(tree_cache_attr, sid)
                        # Real admission happened — retire any native-capacity
                        # rejection and make the existing admission state agree
                        # with the commit.  Arrival accounting already owns the
                        # inflight increment and must not be repeated here.
                        if _admission_enabled() and sid and tree_cache_attr is not None:
                            notify_session_admitted(tree_cache_attr, sid)
                        _adjust_budget_for_session(self_adder, req, CLIP)
                    elif (
                        _admission_enabled()
                        and sid
                        and tree_cache_attr is not None
                        and str(getattr(result, "name", result)) == "NO_TOKEN"
                        and _is_true_component_capacity_stall(
                            self_adder, tree_cache_attr, req, CLIP
                        )
                    ):
                        # Dynamic GMM budgets are enforced at the native CMM
                        # commit point.  Feed a genuine component-capacity
                        # shortfall (empty-engine stall or post-shrink demand
                        # exceeding component capacity) back into PAUSED; do
                        # not demote active sessions on normal continuous-
                        # batching saturation while other requests are running.
                        defer_admission_for_capacity(
                            tree_cache_attr,
                            sid,
                            _native_admission_demand(req, CLIP),
                        )

                    return result

                PrefillAdder.add_one_req = _patched_add_one_req

                # Also adjust running batch reservation
                original_running_offset = PrefillAdder._get_running_request_total_token_offset

                def _patched_running_offset(self_adder, req):
                    original = original_running_offset(self_adder, req)
                    if not _predicted_output_enabled():
                        return original
                    tree_cache = self_adder.tree_cache
                    predicted = session_aware_max_new_tokens(req, tree_cache, CLIP)
                    remaining = max(predicted - len(getattr(req, "output_ids", [])), 0)
                    return remaining * self_adder.new_token_ratio

                PrefillAdder._get_running_request_total_token_offset = _patched_running_offset

                PrefillAdder.__kvcached_session_budget__ = True
                patched_any = True

        # --- 4. Req.init_next_round_input: skip prefix scan on paused head ---
        Req = getattr(policy_mod, "Req", None)
        if Req is not None:
            orig_init_next = getattr(Req, "init_next_round_input", None)
            if orig_init_next is not None and not getattr(
                Req, "__kvcached_paused_skip_init__", False
            ):

                def _patched_init_next_round_input(
                    self_req, tree_cache=None, *args, **kwargs
                ):
                    if (
                        tree_cache is not None
                        and _admission_enabled()
                        and getattr(self_req, "session_id", None)
                        and is_session_paused(tree_cache, self_req.session_id)
                    ):
                        return None
                    return orig_init_next(self_req, tree_cache, *args, **kwargs)

                Req.init_next_round_input = _patched_init_next_round_input
                Req.__kvcached_paused_skip_init__ = True
                patched_any = True

        if patched_any:
            setattr(SchedulePolicy, marker, True)
            logger.debug("session_schedule_policy patched")
        return patched_any

def _adjust_budget_for_session(adder: Any, req: Any, clip: int) -> None:
    """Reduce the overly-conservative CLIP reservation to session-predicted value.

    Called AFTER original add_one_req has added ``extend + CLIP`` to the offset.
    We subtract the difference between CLIP and our prediction.
    """
    tree_cache = adder.tree_cache
    original_reserve = min(
        getattr(req, "sampling_params", None) and req.sampling_params.max_new_tokens or clip,
        clip,
    )

    # 1A: predicted output for this request
    predicted = original_reserve  # default: no change
    if _predicted_output_enabled():
        predicted = session_aware_max_new_tokens(req, tree_cache, clip)

    # 1B: future-turn reservation
    future = 0
    if _future_reserve_enabled():
        session_id = getattr(req, "session_id", None)
        if session_id:
            stats = get_session_stats_registry(tree_cache).get(session_id)
            if stats is not None:
                ema = stats.ema_output_len if stats.ema_output_len > 0 else 0.0
                future = session_future_reservation(tree_cache, stats, ema)

    # PL-aware refinement: the ordinary future-turn heuristic remains
    # disabled in the main configuration because reserving every session can
    # starve unrelated cold work.  A semantic exact/provisional session has an
    # explicit lifecycle obligation, so it may use a small discounted reserve.
    # The rank is captured before admission releases the local PL hold; no
    # session identity or KV detail crosses the GMM boundary.
    if future == 0 and _semantic_future_reserve_enabled():
        session_id = getattr(req, "session_id", None)
        semantic_rank = int(getattr(req, "_kvcached_ame_semantic_rank", 3) or 3)
        if session_id and semantic_rank <= 1:
            stats = get_session_stats_registry(tree_cache).get(session_id)
            if stats is not None:
                ema = stats.ema_output_len if stats.ema_output_len > 0 else 0.0
                future = int(
                    session_future_reservation(tree_cache, stats, ema)
                    * _semantic_future_discount()
                )

    # Total session-aware reserve
    session_reserve = min(predicted + future, clip)

    # Adjust offset: subtract the savings
    savings = original_reserve - session_reserve
    if savings > 0:
        adder.rem_total_token_offset -= savings


# ---------------------------------------------------------------------------
# 2: Aging-aware sort
# ---------------------------------------------------------------------------

def _aging_aware_sort(
    waiting_queue: list,
    deprioritized: set,
    tree_cache: Any,
    tau: float,
    gamma: float,
    beta: float,
    now: float | None = None,
) -> None:
    """Sort *waiting_queue* by LPM + exponential-approach aging bonus.

    ``effective_prefix = len(prefix_indices) + A * (1 - exp(-wait / tau_eff))``

    where ``A = gamma * max_prefix`` (auto-calibrated amplitude) and
    ``tau_eff = tau * (1 + beta * ln(1 + request_count))`` (session-aware).
    """
    if now is None:
        now = time.monotonic()
    max_prefix = max(
        (len(getattr(r, "prefix_indices", ())) for r in waiting_queue),
        default=0,
    )
    amplitude = gamma * max_prefix
    has_aging = amplitude > 0 and tau > 0

    stats_registry = get_session_stats_registry(tree_cache) if tree_cache is not None else {}

    def sort_key(req: Any) -> tuple:
        if getattr(req, "rid", None) in deprioritized:
            return (1, 0.0)

        prefix_len = len(getattr(req, "prefix_indices", ()))

        if not has_aging:
            return (0, -float(prefix_len))

        wait = now - getattr(req, "_kvcached_enqueue_time", now)
        tau_eff = tau
        session_id = getattr(req, "session_id", None)
        if session_id:
            stats = stats_registry.get(session_id)
            if stats is not None and stats.request_count > 0:
                tau_eff = tau * (1.0 + beta * math.log(1.0 + stats.request_count))

        bonus = amplitude * (1.0 - math.exp(-wait / tau_eff))
        return (0, -(prefix_len + bonus))

    waiting_queue.sort(key=sort_key)
