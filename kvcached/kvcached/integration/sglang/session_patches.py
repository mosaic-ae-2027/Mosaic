"""Session-oriented SGLang patches.

These patches extend SGLang sessions so they can also act as KV ownership
scopes for radix-tree / hi-radix-tree nodes.
"""

from __future__ import annotations

import types
from typing import Any

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.sglang.session_kvcache_helpers import session_debug_enabled
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

_SCHEDULE_POLICY_PATCH_MARKER = "__kvcached_patched_schedule_policy_session_ownership__"


def _extract_session_id(session_params: Any) -> Any:
    if isinstance(session_params, dict):
        return session_params.get("id")
    return getattr(session_params, "id", None)


def _patch_lock_ref_method(cls: type[Any], method_name: str) -> tuple[str, str]:
    original = getattr(cls, method_name, None)
    if original is None:
        return "missing_method", f"{cls.__module__}.{cls.__name__} has no {method_name}"
    if getattr(original, _SCHEDULE_POLICY_PATCH_MARKER, False) is True:
        return "already_patched", f"{cls.__module__}.{cls.__name__}.{method_name}"

    def _wrapped(self, req: Any):
        result = original(self, req)
        # Prefer replace_session_path (removes stale nodes) over register_session_on_path (add-only).
        replace_fn = getattr(self.tree_cache, "_kvcached_replace_session_path", None)
        if callable(replace_fn):
            replace_fn(getattr(req, "last_node", None), getattr(req, "session_id", None))
        else:
            register_fn = getattr(self.tree_cache, "_kvcached_register_session_on_path", None)
            if callable(register_fn):
                register_fn(getattr(req, "last_node", None), getattr(req, "session_id", None))
        return result

    setattr(_wrapped, _SCHEDULE_POLICY_PATCH_MARKER, True)
    setattr(cls, method_name, _wrapped)
    return "patched", f"{cls.__module__}.{cls.__name__}.{method_name}"


def _candidate_lock_ref_methods(cls: type[Any]) -> list[str]:
    candidate_names: list[str] = []
    for name in dir(cls):
        if name.startswith("__"):
            continue
        original = getattr(cls, name, None)
        code = getattr(original, "__code__", None)
        if code is None:
            continue

        code_names = set(code.co_names)
        if "inc_lock_ref" in code_names and "last_node" in code_names:
            candidate_names.append(name)
    return candidate_names


def _patch_schedule_policy_lock_ref(target_module: types.ModuleType) -> tuple[str, str]:
    classes_to_try: list[type[Any]] = []
    prefill_adder_cls = getattr(target_module, "PrefillAdder", None)
    schedule_policy_cls = getattr(target_module, "SchedulePolicy", None)

    if prefill_adder_cls is not None:
        classes_to_try.append(prefill_adder_cls)
    if schedule_policy_cls is not None and schedule_policy_cls not in classes_to_try:
        classes_to_try.append(schedule_policy_cls)

    if not classes_to_try:
        return "missing_class", f"{target_module.__name__} has no PrefillAdder or SchedulePolicy"

    for cls in classes_to_try:
        state, detail = _patch_lock_ref_method(cls, "_req_inc_lock_ref")
        if state != "missing_method":
            return state, detail

    for cls in classes_to_try:
        candidate_names = _candidate_lock_ref_methods(cls)
        for name in candidate_names:
            state, detail = _patch_lock_ref_method(cls, name)
            if state != "missing_method":
                return state, detail

    details = [
        f"{cls.__module__}.{cls.__name__}: {_candidate_lock_ref_methods(cls) or ['<none>']}"
        for cls in classes_to_try
    ]
    return (
        "missing_method",
        "no supported lock-ref helper found; candidates=" + ", ".join(details),
    )

class ChatSessionPropagationPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.entrypoints.openai.serving_chat"
    target_class = "OpenAIServingChat"
    patch_name = "chat_session_propagation"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_chat(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_chat(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_convert_to_internal_request", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        def _wrapped(self, request: Any, raw_request: Any = None):
            adapted_request, processed_request = original(self, request, raw_request)
            if getattr(request, "session_params", None) is not None:
                adapted_request.session_params = request.session_params
                if session_debug_enabled():
                    logger.debug(
                        "chat_session_propagated session_id=%s",
                        _extract_session_id(request.session_params),
                    )
            return adapted_request, processed_request

        self._mark_as_patched(_wrapped)
        setattr(cls, "_convert_to_internal_request", _wrapped)
        return True


class CompletionSessionPropagationPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.entrypoints.openai.serving_completions"
    target_class = "OpenAIServingCompletion"
    patch_name = "completion_session_propagation"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_completion(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_completion(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_convert_to_internal_request", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        def _wrapped(self, request: Any, raw_request: Any = None):
            adapted_request, processed_request = original(self, request, raw_request)
            if getattr(request, "session_params", None) is not None:
                adapted_request.session_params = request.session_params
                if session_debug_enabled():
                    logger.debug(
                        "completion_session_propagated session_id=%s",
                        _extract_session_id(request.session_params),
                    )
            return adapted_request, processed_request

        self._mark_as_patched(_wrapped)
        setattr(cls, "_convert_to_internal_request", _wrapped)
        return True


class SchedulePolicySessionOwnershipPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.schedule_policy"
    target_class = None
    patch_name = "schedule_policy_session_ownership"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_schedule_policy(target_module)

    def can_apply(self, target_module: types.ModuleType) -> bool:
        return hasattr(target_module, "PrefillAdder") or hasattr(target_module, "SchedulePolicy")

    @version_range(SGLANG_ALL_RANGE)
    def patch_schedule_policy(self, target_module: types.ModuleType) -> bool:
        state, detail = _patch_schedule_policy_lock_ref(target_module)
        if state == "patched":
            logger.debug("schedule_policy_session_ownership patched: %s", detail)
            return True
        if state == "already_patched":
            logger.debug("schedule_policy_session_ownership already patched: %s", detail)
            return True
        logger.warning(
            "Failed to patch schedule_policy_session_ownership: %s (%s)",
            state,
            detail,
        )
        return False
