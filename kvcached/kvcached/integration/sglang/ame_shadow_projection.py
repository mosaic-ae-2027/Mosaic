"""Pure, read-only LLM candidate projection for the AME shadow path.

The program request carries causal identity only.  A separately frozen OS-side
plan supplies candidate-vector identities and local LLM budgets.  Projection
uses dispatch-known request fields and an observed KVCached state stamp; it
never reserves KV, changes admission, or resizes an allocator.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    AMEContextError,
    ame_context_digest,
    normalize_ame_context,
)
from kvcached.integration.sglang.ame_budget_terminal import (
    AMEBudgetTerminalError,
    read_budget_terminal,
)
from kvcached.cli.utils import get_kv_cache_limit


AME_SHADOW_PLAN_SCHEMA = "ame.llm-shadow-plan.v1"
AME_SHADOW_RECORD_ATTR = "_kvcached_ame_shadow_records"
AME_SHADOW_SINK_ATTR = "_kvcached_ame_shadow_sink"
_TRACKER_ATTR = "_kvcached_ame_observed_state_tracker"

_PLAN_FIELDS = {
    "schema_version",
    "component_instance_id",
    "catalog_binding_digest",
    "candidates",
}
_CANDIDATE_FIELDS = {
    "candidate_id",
    "candidate_vector_digest",
    "candidate_budget_bytes",
}


class AMEShadowProjectionError(AMEContextError):
    """Raised when a shadow plan, demand, or physical snapshot is invalid."""


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AMEShadowProjectionError(
            "AME shadow payload must be finite canonical JSON"
        ) from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AMEShadowProjectionError(f"{name} must be a nonempty string")
    return value


def _require_sha256(name: str, value: Any) -> str:
    value = _require_text(name, value).lower()
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise AMEShadowProjectionError(f"{name} must be a lowercase SHA-256")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AMEShadowProjectionError(
            f"{name} must be a nonnegative integer"
        )
    return value


def _positive_int(name: str, value: Any) -> int:
    value = _nonnegative_int(name, value)
    if value == 0:
        raise AMEShadowProjectionError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class LLMShadowCandidate:
    candidate_id: str
    candidate_vector_digest: str
    candidate_budget_bytes: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LLMShadowCandidate":
        if not isinstance(value, Mapping) or set(value) != _CANDIDATE_FIELDS:
            raise AMEShadowProjectionError(
                "shadow candidate fields must exactly match the schema"
            )
        return cls(
            candidate_id=_require_text("candidate_id", value["candidate_id"]),
            candidate_vector_digest=_require_sha256(
                "candidate_vector_digest", value["candidate_vector_digest"]
            ),
            candidate_budget_bytes=_positive_int(
                "candidate_budget_bytes", value["candidate_budget_bytes"]
            ),
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_vector_digest": self.candidate_vector_digest,
            "candidate_budget_bytes": self.candidate_budget_bytes,
        }


@dataclass(frozen=True)
class LLMShadowPlan:
    component_instance_id: str
    catalog_binding_digest: str
    candidates: tuple[LLMShadowCandidate, ...]
    plan_digest: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LLMShadowPlan":
        if not isinstance(value, Mapping) or set(value) != _PLAN_FIELDS:
            raise AMEShadowProjectionError(
                "LLM shadow plan fields must exactly match the schema"
            )
        if value["schema_version"] != AME_SHADOW_PLAN_SCHEMA:
            raise AMEShadowProjectionError("unexpected LLM shadow plan schema")
        raw_candidates = value["candidates"]
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise AMEShadowProjectionError(
                "LLM shadow plan requires a nonempty candidate list"
            )
        candidates = tuple(
            LLMShadowCandidate.from_mapping(item) for item in raw_candidates
        )
        candidate_ids = [item.candidate_id for item in candidates]
        vector_digests = [item.candidate_vector_digest for item in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise AMEShadowProjectionError("duplicate shadow candidate_id")
        if len(vector_digests) != len(set(vector_digests)):
            raise AMEShadowProjectionError(
                "duplicate candidate_vector_digest in shadow plan"
            )
        normalized = {
            "schema_version": AME_SHADOW_PLAN_SCHEMA,
            "component_instance_id": _require_text(
                "component_instance_id", value["component_instance_id"]
            ),
            "catalog_binding_digest": _require_sha256(
                "catalog_binding_digest", value["catalog_binding_digest"]
            ),
            "candidates": [item.to_mapping() for item in candidates],
        }
        return cls(
            component_instance_id=normalized["component_instance_id"],
            catalog_binding_digest=normalized["catalog_binding_digest"],
            candidates=candidates,
            plan_digest=_digest(normalized),
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": AME_SHADOW_PLAN_SCHEMA,
            "component_instance_id": self.component_instance_id,
            "catalog_binding_digest": self.catalog_binding_digest,
            "candidates": [item.to_mapping() for item in self.candidates],
            "plan_digest": self.plan_digest,
        }


@functools.lru_cache(maxsize=8)
def load_ame_shadow_plan(path: str) -> LLMShadowPlan:
    """Load one immutable plan; mutation requires a process restart."""

    plan_path = Path(path).expanduser().resolve()
    if not plan_path.is_file():
        raise AMEShadowProjectionError(f"AME shadow plan does not exist: {path}")
    try:
        value = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AMEShadowProjectionError("cannot read AME shadow plan") from exc
    return LLMShadowPlan.from_mapping(value)


def configured_ame_shadow_plan() -> LLMShadowPlan | None:
    path = os.getenv("KVCACHED_AME_SHADOW_PLAN", "").strip()
    return None if not path else load_ame_shadow_plan(path)


def ame_shadow_plan_required() -> bool:
    return os.getenv("KVCACHED_AME_SHADOW_PLAN_REQUIRED", "false").lower() in (
        "true",
        "1",
    )


def ame_shadow_log_enabled() -> bool:
    return os.getenv("KVCACHED_AME_SHADOW_LOG", "false").lower() in (
        "true",
        "1",
    )


def _token_digest(tokens: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    digest.update(b"ame.llm-token-sequence.v1\0")
    for raw in tokens:
        value = int(raw)
        try:
            digest.update(value.to_bytes(8, byteorder="big", signed=True))
        except OverflowError as exc:
            raise AMEShadowProjectionError("token id is outside int64") from exc
    return digest.hexdigest()


def materialize_llm_demand(req: Any) -> Mapping[str, Any]:
    context = getattr(req, AME_CONTEXT_ATTR, None)
    if context is None:
        raise AMEShadowProjectionError("LLM demand requires AME request context")
    context = normalize_ame_context(context)
    fill_ids = getattr(req, "fill_ids", None)
    if fill_ids is None:
        raise AMEShadowProjectionError("Req.fill_ids is unavailable at projection")
    try:
        tokens = list(fill_ids)
    except TypeError as exc:
        raise AMEShadowProjectionError("Req.fill_ids must be iterable") from exc
    sampling = getattr(req, "sampling_params", None)
    bound = getattr(sampling, "max_new_tokens", None)
    bound = _nonnegative_int("max_new_tokens", bound)
    rid = _require_text("rid", str(getattr(req, "rid", "")))
    body = {
        "schema_version": "ame.llm-projection-demand.v1",
        "context_digest": ame_context_digest(context),
        "problem_id": context["problem_id"],
        "root_id": context["root_id"],
        "continuation_id": context["continuation_id"],
        "semantic_epoch": context["semantic_epoch"],
        "rid": rid,
        "exact_prompt_tokens": len(tokens),
        "prompt_token_digest": _token_digest(tokens),
        "requested_generation_bound_tokens": bound,
    }
    return {**body, "demand_digest": _digest(body)}


def _safe_int_call(value: Any, method: str) -> int | None:
    fn = getattr(value, method, None)
    if not callable(fn):
        return None
    try:
        result = fn()
        return None if result is None else int(result)
    except Exception:
        return None


def _rids(value: Any) -> list[str]:
    reqs = list(getattr(value, "reqs", []) or []) if value is not None else []
    return sorted(str(getattr(req, "rid", "")) for req in reqs)


def _raw_state(adder: Any) -> Mapping[str, Any]:
    tree_cache = getattr(adder, "tree_cache", None)
    token_allocator = getattr(adder, "token_to_kv_pool_allocator", None)
    kvcached_allocator = getattr(token_allocator, "kvcached_allocator", None)
    if tree_cache is None or kvcached_allocator is None:
        raise AMEShadowProjectionError(
            "KVCached allocator is unavailable at PrefillAdder projection"
        )
    page_allocator = getattr(kvcached_allocator, "page_allocator", None)
    if page_allocator is None:
        raise AMEShadowProjectionError("KVCached page allocator is unavailable")
    mem_tracker = getattr(page_allocator, "mem_info_tracker", None)
    ipc_name = str(getattr(mem_tracker, "ipc_name", ""))
    mem_info = get_kv_cache_limit(ipc_name) if ipc_name else None

    block_mem_size = _positive_int(
        "block_mem_size", int(getattr(kvcached_allocator, "block_mem_size", 0))
    )
    page_size = _positive_int(
        "page_size", int(getattr(page_allocator, "page_size", 0))
    )
    if page_size % block_mem_size:
        raise AMEShadowProjectionError(
            "physical page is not an integral number of token blocks"
        )
    layers = _positive_int(
        "num_layers", int(getattr(kvcached_allocator, "num_layers", 0))
    )
    buffers = _positive_int(
        "num_kv_buffers",
        int(getattr(kvcached_allocator, "num_kv_buffers", 0)),
    )
    actual_per_layer_buffer = _positive_int(
        "mem_size", int(getattr(kvcached_allocator, "mem_size", 0))
    )
    target_blocks = getattr(kvcached_allocator, "target_num_blocks", None)
    target_bytes = (
        None
        if target_blocks is None
        else int(target_blocks) * block_mem_size * layers * buffers
    )
    full_pages = sorted(
        int(value) for value in getattr(kvcached_allocator, "full_pages", {})
    )
    avail_pages = sorted(
        int(value) for value in getattr(kvcached_allocator, "avail_pages", {})
    )
    null_block = list(getattr(kvcached_allocator, "null_block", []) or [])
    running_rids = _rids(getattr(adder, "running_batch", None))
    selected_rids = sorted(
        str(getattr(req, "rid", ""))
        for req in list(getattr(adder, "can_run_list", []) or [])
    )
    raw = {
        "schema_version": "ame.llm-observed-physical-state.v1",
        "ipc_name": ipc_name or None,
        "desired_budget_bytes": (
            None if mem_info is None else int(mem_info.total_size)
        ),
        "actual_budget_bytes": actual_per_layer_buffer * layers * buffers,
        "target_budget_bytes": target_bytes,
        "mapped_resident_bytes": _safe_int_call(
            kvcached_allocator, "get_mapped_memory_size"
        ),
        "allocated_token_blocks": _safe_int_call(
            kvcached_allocator, "_get_num_alloced_blocks"
        ),
        "available_token_blocks": _safe_int_call(
            kvcached_allocator, "available_size"
        ),
        "evictable_token_blocks": _safe_int_call(tree_cache, "evictable_size"),
        "protected_token_blocks": _safe_int_call(tree_cache, "protected_size"),
        "in_shrink": bool(getattr(kvcached_allocator, "in_shrink", False)),
        "full_page_ids": full_pages,
        "available_page_ids": avail_pages,
        "fixed_reserved_token_blocks": len(null_block),
        "running_rids": running_rids,
        "selected_prefill_rids": selected_rids,
        "geometry": {
            "num_layers": layers,
            "num_kv_buffers": buffers,
            "tensor_page_bytes": page_size,
            "token_block_bytes": block_mem_size,
            "tokens_per_page_group": page_size // block_mem_size,
            "page_group_bytes": page_size * layers * buffers,
        },
    }
    return raw


def _matching_strong_budget_terminal(
    raw: Mapping[str, Any], component_instance_id: str
) -> Mapping[str, Any] | None:
    """Return a terminal only when it still names the observed live budget."""

    ipc_name = raw.get("ipc_name")
    if not ipc_name:
        return None
    try:
        terminal = read_budget_terminal(str(ipc_name))
    except (AMEBudgetTerminalError, OSError):
        return None
    if terminal is None:
        return None
    if not (
        terminal.get("terminal_status") == "CONVERGED"
        and terminal.get("strong_terminal") is True
        and terminal.get("component_instance_id") == component_instance_id
        and terminal.get("applied_budget_generation")
        == terminal.get("budget_generation")
        and terminal.get("requested_total_bytes") == raw["actual_budget_bytes"]
        and terminal.get("requested_total_bytes") == raw["desired_budget_bytes"]
    ):
        return None
    return terminal


class LLMObservedStateTracker:
    """Monotone scoring state, optionally bound to a component terminal."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._budget_digest: str | None = None
        self._memory_digest: str | None = None
        self._reservation_digest: str | None = None
        self._state_digest: str | None = None
        self._budget_epoch = 0
        self._memory_epoch = 0
        self._reservation_generation = 0
        self._state_sequence = 0

    def observe(self, adder: Any, component_instance_id: str) -> Mapping[str, Any]:
        raw = _raw_state(adder)
        strong_terminal = _matching_strong_budget_terminal(
            raw, component_instance_id
        )
        budget_body = {
            key: raw[key]
            for key in ("actual_budget_bytes", "target_budget_bytes", "in_shrink")
        }
        memory_body = {
            key: raw[key]
            for key in (
                "mapped_resident_bytes",
                "allocated_token_blocks",
                "full_page_ids",
                "available_page_ids",
                "fixed_reserved_token_blocks",
            )
        }
        reservation_body = {
            key: raw[key]
            for key in ("running_rids", "selected_prefill_rids")
        }
        budget_digest = _digest(budget_body)
        memory_digest = _digest(memory_body)
        reservation_digest = _digest(reservation_body)
        state_digest = _digest(raw)
        with self._lock:
            if budget_digest != self._budget_digest:
                self._budget_epoch += 1
                self._budget_digest = budget_digest
            if memory_digest != self._memory_digest:
                self._memory_epoch += 1
                self._memory_digest = memory_digest
            if reservation_digest != self._reservation_digest:
                self._reservation_generation += 1
                self._reservation_digest = reservation_digest
            if state_digest != self._state_digest:
                self._state_sequence += 1
                self._state_digest = state_digest
            stamp = {
                "schema_version": "ame.llm-observed-state-stamp.v1",
                "component_instance_id": _require_text(
                    "component_instance_id", component_instance_id
                ),
                "actual_budget_bytes": raw["actual_budget_bytes"],
                "applied_budget_generation": (
                    self._budget_epoch
                    if strong_terminal is None
                    else int(strong_terminal["applied_budget_generation"])
                ),
                "budget_generation_source": (
                    "OBSERVED_LOCAL_NOT_COMMAND_TERMINAL"
                    if strong_terminal is None
                    else "COMPONENT_OWNED_BUDGET_TERMINAL"
                ),
                "strong_budget_terminal": strong_terminal is not None,
                "budget_terminal_digest": (
                    None
                    if strong_terminal is None
                    else strong_terminal["terminal_digest"]
                ),
                "component_boot_id": (
                    None
                    if strong_terminal is None
                    else strong_terminal["component_boot_id"]
                ),
                "memory_epoch": self._memory_epoch,
                "memory_epoch_source": "OBSERVED_PAGE_TOPOLOGY",
                "reservation_generation": self._reservation_generation,
                "state_sequence": self._state_sequence,
                "transition_active": bool(raw["in_shrink"]),
                "interference_envelope_id": reservation_digest,
                "foreign_reservation_count": len(raw["running_rids"])
                + len(raw["selected_prefill_rids"]),
                "physical_state_digest": state_digest,
                "physical_state": raw,
            }
            return {**stamp, "state_stamp_digest": _digest(stamp)}


def observe_llm_state(adder: Any, component_instance_id: str) -> Mapping[str, Any]:
    allocator = getattr(
        getattr(adder, "token_to_kv_pool_allocator", None),
        "kvcached_allocator",
        None,
    )
    if allocator is None:
        raise AMEShadowProjectionError("KVCached allocator is unavailable")
    tracker = getattr(allocator, _TRACKER_ATTR, None)
    if tracker is None:
        tracker = LLMObservedStateTracker()
        setattr(allocator, _TRACKER_ATTR, tracker)
    return tracker.observe(adder, component_instance_id)


def project_candidate_feasibility(
    *,
    demand: Mapping[str, Any],
    candidate: LLMShadowCandidate,
    plan: LLMShadowPlan,
    state_stamp: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Classify one candidate in the narrow sound M1a proof domain."""

    physical = state_stamp["physical_state"]
    geometry = physical["geometry"]
    page_group_bytes = _positive_int(
        "page_group_bytes", geometry["page_group_bytes"]
    )
    tokens_per_page = _positive_int(
        "tokens_per_page_group", geometry["tokens_per_page_group"]
    )
    candidate_pages = candidate.candidate_budget_bytes // page_group_bytes
    fixed_reserved = _nonnegative_int(
        "fixed_reserved_token_blocks", physical["fixed_reserved_token_blocks"]
    )
    prompt_tokens = _nonnegative_int(
        "exact_prompt_tokens", demand["exact_prompt_tokens"]
    )
    requested_bound = _nonnegative_int(
        "requested_generation_bound_tokens",
        demand["requested_generation_bound_tokens"],
    )
    minimum_tokens = prompt_tokens + fixed_reserved
    projected_tokens = minimum_tokens + requested_bound
    minimum_pages = math.ceil(minimum_tokens / tokens_per_page)
    projected_pages = math.ceil(projected_tokens / tokens_per_page)

    if minimum_pages > candidate_pages:
        feasibility = "INFEASIBLE"
        proof_class = "HARD_INPUT_FLOOR"
        reason = "PAGE_ROUNDED_INPUT_AND_FIXED_RESERVATION_EXCEED_CANDIDATE"
    elif bool(state_stamp["transition_active"]):
        feasibility = "UNKNOWN"
        proof_class = "UNKNOWN"
        reason = "PHYSICAL_TRANSITION_ACTIVE"
    elif int(state_stamp["foreign_reservation_count"]) > 0:
        feasibility = "UNKNOWN"
        proof_class = "UNKNOWN"
        reason = "CONCURRENT_INTERFERENCE_ENVELOPE_UNAVAILABLE"
    elif projected_pages <= candidate_pages:
        feasibility = "FEASIBLE"
        proof_class = "BOUND_GUARANTEE"
        reason = "ISOLATED_PAGE_ROUNDED_REQUESTED_BOUND_FITS_CANDIDATE"
    else:
        feasibility = "UNKNOWN"
        proof_class = "UNKNOWN"
        reason = "INPUT_FITS_BUT_REQUESTED_BOUND_DOES_NOT"

    body = {
        "schema_version": "ame.llm-candidate-projection.v1",
        "projection_scope": "SCORING_ONLY",
        "component_instance_id": plan.component_instance_id,
        "catalog_binding_digest": plan.catalog_binding_digest,
        "shadow_plan_digest": plan.plan_digest,
        "demand_digest": demand["demand_digest"],
        "problem_id": demand["problem_id"],
        "root_id": demand["root_id"],
        "continuation_id": demand["continuation_id"],
        "semantic_epoch": demand["semantic_epoch"],
        "rid": demand["rid"],
        "exact_prompt_tokens": demand["exact_prompt_tokens"],
        "requested_generation_bound_tokens": demand[
            "requested_generation_bound_tokens"
        ],
        "candidate_id": candidate.candidate_id,
        "candidate_vector_digest": candidate.candidate_vector_digest,
        "candidate_budget_bytes": candidate.candidate_budget_bytes,
        "actual_budget_bytes": state_stamp["actual_budget_bytes"],
        "state_stamp_digest": state_stamp["state_stamp_digest"],
        "applied_budget_generation": state_stamp["applied_budget_generation"],
        "budget_generation_source": state_stamp["budget_generation_source"],
        "budget_terminal_digest": state_stamp["budget_terminal_digest"],
        "component_boot_id": state_stamp["component_boot_id"],
        "memory_epoch": state_stamp["memory_epoch"],
        "reservation_generation": state_stamp["reservation_generation"],
        "state_sequence": state_stamp["state_sequence"],
        "strong_budget_terminal": state_stamp["strong_budget_terminal"],
        "interference_envelope_id": state_stamp["interference_envelope_id"],
        "candidate_page_groups": candidate_pages,
        "candidate_token_capacity": candidate_pages * tokens_per_page,
        "tokens_per_page_group": tokens_per_page,
        "fixed_reserved_token_blocks": fixed_reserved,
        "minimum_required_token_blocks": minimum_tokens,
        "projected_required_token_blocks": projected_tokens,
        "minimum_required_page_groups": minimum_pages,
        "projected_required_page_groups": projected_pages,
        "feasibility": feasibility,
        "proof_class": proof_class,
        "reason": reason,
        "actuation": None,
        "side_effects": False,
        "paper_performance_evidence": False,
    }
    return {**body, "projection_digest": _digest(body)}
