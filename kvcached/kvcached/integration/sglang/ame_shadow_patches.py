"""Opt-in AME context transport patches for SGLang 0.5.9.

This module validates causal context, transports it to ``Req``, and optionally
runs the M1a scoring-only projector at ``PrefillAdder.add_one_req``.  It never
alters prefill admission or mutates a memory budget.
"""

from __future__ import annotations

import json
import types
from typing import Any

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    AME_CONTEXT_DIGEST_ATTR,
    AMEContextError,
    ame_context_digest,
    ame_context_required,
    context_from_request,
    normalize_ame_context,
)
from kvcached.integration.sglang.ame_group_projection import (
    AME_GROUP_RECORD_ATTR,
    AME_GROUP_SINK_ATTR,
    AMEGroupProjectionError,
    ame_group_log_enabled,
    ame_group_plan_required,
    configured_ame_group_plan,
    observe_sibling_group,
)
from kvcached.integration.sglang.ame_shadow_projection import (
    AME_SHADOW_RECORD_ATTR,
    AME_SHADOW_SINK_ATTR,
    AMEShadowProjectionError,
    ame_shadow_log_enabled,
    ame_shadow_plan_required,
    configured_ame_shadow_plan,
    materialize_llm_demand,
    observe_llm_state,
    project_candidate_feasibility,
)
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger


_TOKENIZER_MARKER = "__kvcached_ame_context_tokenizer__"
_SCHEDULER_MARKER = "__kvcached_ame_context_scheduler__"
_PREFILL_MARKER = "__kvcached_ame_prefill_projector__"
logger = get_kvcached_logger()


def _bound_context(value: Any) -> tuple[dict[str, Any], str] | None:
    context = getattr(value, AME_CONTEXT_ATTR, None)
    digest = getattr(value, AME_CONTEXT_DIGEST_ATTR, None)
    if context is None and digest is None:
        return None
    if context is None or digest is None:
        raise AMEContextError("AME context and digest must travel together")
    normalized = normalize_ame_context(context)
    expected = ame_context_digest(normalized)
    if digest != expected:
        raise AMEContextError("AME context digest mismatch")
    return normalized, expected


class AMEContextTokenizerPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.tokenizer_manager"
    target_class = "TokenizerManager"
    patch_name = "ame_context_tokenizer"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_tokenizer(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_tokenizer(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False
        if getattr(cls, _TOKENIZER_MARKER, False):
            return True
        original_generate = getattr(cls, "generate_request", None)
        original_send = getattr(cls, "_send_one_request", None)
        if original_generate is None or original_send is None:
            return False

        def _active(manager) -> dict[int, dict[str, Any]]:
            registry = getattr(manager, "_kvcached_ame_tokenizer_active", None)
            if registry is None:
                registry = {}
                setattr(manager, "_kvcached_ame_tokenizer_active", registry)
            return registry

        async def _wrapped_generate(manager, obj, request=None):
            header_context = context_from_request(request)
            existing = _bound_context(obj)
            if header_context is not None and existing is not None:
                if ame_context_digest(header_context) != existing[1]:
                    raise AMEContextError("header and object AME contexts disagree")
            context = header_context if header_context is not None else (
                None if existing is None else existing[0]
            )
            if context is None and ame_context_required(request):
                raise AMEContextError("X-AME-Context is required in measurement mode")
            if context is not None:
                setattr(obj, AME_CONTEXT_ATTR, context)
                setattr(obj, AME_CONTEXT_DIGEST_ATTR, ame_context_digest(context))
            active = _active(manager)
            if context is not None:
                prior = active.get(id(obj))
                if prior is not None and ame_context_digest(prior) != (
                    ame_context_digest(context)
                ):
                    raise AMEContextError(
                        "conflicting active AME context for tokenizer object"
                    )
                active[id(obj)] = context
            try:
                async for response in original_generate(manager, obj, request):
                    yield response
            finally:
                if context is not None and active.get(id(obj)) == context:
                    active.pop(id(obj), None)

        def _wrapped_send(manager, obj, tokenized_obj, created_time=None):
            active = _active(manager)
            active_context = active.get(id(obj))
            if active_context is None and active and _bound_context(obj) is None:
                raise AMEContextError(
                    "batch or parallel sampling cannot share one AME context"
                )
            bound = _bound_context(obj)
            if bound is None and active_context is not None:
                context = normalize_ame_context(active_context)
                bound = (context, ame_context_digest(context))
            if bound is None and ame_context_required():
                raise AMEContextError("tokenized request lacks required AME context")
            if bound is not None:
                setattr(tokenized_obj, AME_CONTEXT_ATTR, bound[0])
                setattr(tokenized_obj, AME_CONTEXT_DIGEST_ATTR, bound[1])
            return original_send(manager, obj, tokenized_obj, created_time)

        self._mark_as_patched(_wrapped_generate)
        self._mark_as_patched(_wrapped_send)
        setattr(cls, "generate_request", _wrapped_generate)
        setattr(cls, "_send_one_request", _wrapped_send)
        setattr(cls, _TOKENIZER_MARKER, True)
        return True


class AMEContextSchedulerPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "ame_context_scheduler"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_scheduler(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_scheduler(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False
        if getattr(cls, _SCHEDULER_MARKER, False):
            return True
        original_handle = getattr(cls, "handle_generate_request", None)
        original_add = getattr(cls, "_add_request_to_queue", None)
        if original_handle is None or original_add is None:
            return False

        def _pending(scheduler) -> dict[str, tuple[dict[str, Any], str]]:
            value = getattr(scheduler, "_kvcached_ame_pending_by_rid", None)
            if value is None:
                value = {}
                setattr(scheduler, "_kvcached_ame_pending_by_rid", value)
            return value

        def _wrapped_add(scheduler, req, *args, **kwargs):
            pending = _pending(scheduler)
            receipt = pending.pop(str(getattr(req, "rid", "")), None)
            if receipt is not None:
                setattr(req, AME_CONTEXT_ATTR, receipt[0])
                setattr(req, AME_CONTEXT_DIGEST_ATTR, receipt[1])
            elif _bound_context(req) is None and ame_context_required():
                raise AMEContextError("scheduler Req lacks required AME context")
            return original_add(scheduler, req, *args, **kwargs)

        def _wrapped_handle(scheduler, recv_req):
            bound = _bound_context(recv_req)
            if bound is None:
                if ame_context_required():
                    raise AMEContextError(
                        "scheduler tokenized request lacks required AME context"
                    )
                return original_handle(scheduler, recv_req)
            rid = str(getattr(recv_req, "rid", ""))
            if not rid:
                raise AMEContextError("tokenized request requires a nonempty rid")
            pending = _pending(scheduler)
            prior = pending.get(rid)
            if prior is not None and prior != bound:
                raise AMEContextError("conflicting pending AME context for rid")
            pending[rid] = bound
            try:
                result = original_handle(scheduler, recv_req)
            except Exception:
                pending.pop(rid, None)
                raise
            if rid in pending:
                grammar = getattr(
                    getattr(scheduler, "grammar_manager", None),
                    "grammar_queue",
                    (),
                )
                if not any(str(getattr(req, "rid", "")) == rid for req in grammar):
                    pending.pop(rid, None)
            return result

        self._mark_as_patched(_wrapped_add)
        self._mark_as_patched(_wrapped_handle)
        setattr(cls, "_add_request_to_queue", _wrapped_add)
        setattr(cls, "handle_generate_request", _wrapped_handle)
        setattr(cls, _SCHEDULER_MARKER, True)
        return True


class AMEShadowPrefillPatch(VersionAwarePatch, BasePatch):
    """Run pure LOW/HIGH candidate projections around upstream admission."""

    library = "sglang"
    target_module = "sglang.srt.managers.schedule_policy"
    target_class = "PrefillAdder"
    patch_name = "ame_shadow_prefill"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_prefill(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_prefill(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False
        if getattr(cls, _PREFILL_MARKER, False):
            return True
        original_add = getattr(cls, "add_one_req", None)
        if original_add is None:
            return False

        def _wrapped_add(
            adder,
            req,
            has_chunked_req,
            truncation_align_size=None,
        ):
            bound = _bound_context(req)
            plan = configured_ame_shadow_plan() if bound is not None else None
            group_plan = (
                configured_ame_group_plan() if bound is not None else None
            )
            if bound is not None and plan is None and ame_shadow_plan_required():
                raise AMEShadowProjectionError(
                    "AME context reached prefill without a frozen shadow plan"
                )
            if bound is not None and group_plan is None and ame_group_plan_required():
                raise AMEGroupProjectionError(
                    "AME context reached prefill without a frozen sibling plan"
                )
            if group_plan is not None and plan is None:
                raise AMEGroupProjectionError(
                    "AME sibling plan requires an active LLM shadow plan"
                )

            records = []
            group_records = []
            if bound is not None and plan is not None:
                demand = materialize_llm_demand(req)
                before = observe_llm_state(adder, plan.component_instance_id)
                records = [
                    dict(
                        project_candidate_feasibility(
                            demand=demand,
                            candidate=candidate,
                            plan=plan,
                            state_stamp=before,
                        )
                    )
                    for candidate in plan.candidates
                ]
                if group_plan is not None:
                    group_records = [
                        dict(record)
                        for record in observe_sibling_group(
                            adder=adder,
                            req=req,
                            demand=demand,
                            shadow_plan=plan,
                            group_plan=group_plan,
                            state_stamp=before,
                        )
                    ]

            result = original_add(
                adder,
                req,
                has_chunked_req,
                truncation_align_size,
            )

            if records or group_records:
                after = observe_llm_state(adder, plan.component_instance_id)
                admitted = req in list(getattr(adder, "can_run_list", []) or [])
                for record in records + group_records:
                    record["upstream_result"] = str(
                        getattr(result, "name", result)
                    )
                    record["upstream_admitted"] = admitted
                    record["post_upstream_state_stamp_digest"] = after[
                        "state_stamp_digest"
                    ]
                    record["upstream_state_changed"] = (
                        record["state_stamp_digest"]
                        != after["state_stamp_digest"]
                    )

            if records:
                immutable_records = tuple(records)
                setattr(req, AME_SHADOW_RECORD_ATTR, immutable_records)
                sink = getattr(
                    getattr(adder, "tree_cache", None),
                    AME_SHADOW_SINK_ATTR,
                    None,
                )
                if callable(sink):
                    for record in immutable_records:
                        sink(dict(record))
                if ame_shadow_log_enabled():
                    for record in immutable_records:
                        logger.info(
                            "[ame-shadow] %s",
                            json.dumps(
                                record,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        )
            if group_records:
                immutable_group_records = tuple(group_records)
                setattr(req, AME_GROUP_RECORD_ATTR, immutable_group_records)
                group_sink = getattr(
                    getattr(adder, "tree_cache", None),
                    AME_GROUP_SINK_ATTR,
                    None,
                )
                if callable(group_sink):
                    for record in immutable_group_records:
                        group_sink(dict(record))
                if ame_group_log_enabled():
                    for record in immutable_group_records:
                        logger.info(
                            "[ame-group-shadow] %s",
                            json.dumps(
                                record,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        )
            return result

        self._mark_as_patched(_wrapped_add)
        setattr(cls, "add_one_req", _wrapped_add)
        setattr(cls, _PREFILL_MARKER, True)
        return True
