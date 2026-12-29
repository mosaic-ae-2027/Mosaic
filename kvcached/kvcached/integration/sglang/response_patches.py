"""Response-oriented SGLang patches.

These patches augment OpenAI-compatible responses without modifying the
underlying SGLang source tree.
"""

from __future__ import annotations

import types
from typing import Any

try:
    import orjson
except ModuleNotFoundError:  # pragma: no cover - exercised in lightweight test envs
    orjson = None
import json

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.version_utils import VersionAwarePatch, version_range


def _compute_prefix_cache_hit_rate(
    usage_payload: dict[str, Any], enable_cache_report: bool = False
) -> float | None:
    prompt_tokens = usage_payload.get("prompt_tokens")
    prompt_details = usage_payload.get("prompt_tokens_details")
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        return None
    if not isinstance(prompt_details, dict):
        if not enable_cache_report:
            return None
        prompt_details = {"cached_tokens": 0}
        usage_payload["prompt_tokens_details"] = prompt_details

    if not isinstance(prompt_details, dict):
        return None

    cached_tokens = prompt_details.get("cached_tokens")
    if not isinstance(cached_tokens, int) or cached_tokens < 0:
        return None

    return cached_tokens / prompt_tokens


def _inject_prefix_cache_hit_rate(
    usage_payload: dict[str, Any], enable_cache_report: bool = False
) -> bool:
    prompt_details = usage_payload.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict) and not enable_cache_report:
        return False

    hit_rate = _compute_prefix_cache_hit_rate(
        usage_payload, enable_cache_report=enable_cache_report
    )
    if hit_rate is None:
        return False

    prompt_details = usage_payload.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        return False

    prompt_details["prefix_cache_hit_rate"] = hit_rate
    return True


def _patch_sse_chunk(chunk: str, enable_cache_report: bool = False) -> str:
    prefix = "data: "
    suffix = "\n\n"
    if not chunk.startswith(prefix):
        return chunk

    payload = chunk[len(prefix) :].strip()
    if payload == "[DONE]":
        return chunk

    try:
        data = _loads_json(payload)
    except ValueError:
        return chunk

    if not isinstance(data, dict):
        return chunk

    usage = data.get("usage")
    if not isinstance(usage, dict):
        return chunk
    if not _inject_prefix_cache_hit_rate(
        usage,
        enable_cache_report=(
            enable_cache_report and isinstance(data.get("choices"), list) and not data["choices"]
        ),
    ):
        return chunk

    return f"{prefix}{_dumps_json(data)}{suffix}"


def _loads_json(payload: str) -> Any:
    if orjson is not None:
        return orjson.loads(payload)
    return json.loads(payload)


def _dumps_json(payload: dict[str, Any]) -> str:
    if orjson is not None:
        return orjson.dumps(payload).decode()
    return json.dumps(payload, separators=(",", ":"))


def _get_json_payload(response: Any) -> dict[str, Any] | None:
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        payload = model_dump(mode="json", exclude_none=True)
        return payload if isinstance(payload, dict) else None

    body = getattr(response, "body", None)
    if body is None:
        return None

    try:
        payload = _loads_json(body)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _build_json_response(target_module: types.ModuleType, payload: dict[str, Any]) -> Any:
    return target_module.ORJSONResponse(content=payload)


def _extract_request_timing(meta_info: dict[str, Any]) -> dict[str, float] | None:
    queue_time = meta_info.get("queue_time")
    prefill_launch_delay = meta_info.get("prefill_launch_delay")
    prefill_launch_latency = meta_info.get("prefill_launch_latency")
    inference_time = meta_info.get("inference_time")

    raw_values = (
        queue_time,
        prefill_launch_delay,
        prefill_launch_latency,
        inference_time,
    )
    if not all(isinstance(value, (int, float)) for value in raw_values):
        return None

    waiting_time = float(queue_time) + float(prefill_launch_delay)
    prefill_time = float(prefill_launch_latency)
    decode_time = max(
        float(inference_time) - float(prefill_launch_delay) - float(prefill_launch_latency),
        0.0,
    )
    return {
        "waiting_time": waiting_time,
        "prefill_time": prefill_time,
        "decode_time": decode_time,
    }


def _inject_request_timing(payload: dict[str, Any], meta_info: dict[str, Any]) -> bool:
    timing = _extract_request_timing(meta_info)
    if timing is None:
        return False

    sglext = payload.get("sglext")
    if not isinstance(sglext, dict):
        sglext = {}
        payload["sglext"] = sglext

    sglext["timing"] = timing
    return True


def _complete_aborted_usage_metadata(ret: list[dict[str, Any]]) -> None:
    """Make upstream SGLang abort outputs consumable by its usage builder.

    SGLang's normal batch-output path includes prompt and cache token counts,
    while ``TokenizerManager._handle_abort_req`` omits both.  The OpenAI chat
    response builder nevertheless indexes ``prompt_tokens`` unconditionally.
    Closing a timed-out session can therefore turn an intentional abort into a
    secondary ``KeyError``.  Aborted requests are not successful measurements;
    zero-valued usage is preferable to masking the abort with an internal 500.
    """
    for item in ret:
        if not isinstance(item, dict):
            continue
        meta_info = item.get("meta_info")
        if not isinstance(meta_info, dict):
            continue
        finish_reason = meta_info.get("finish_reason")
        if not (
            isinstance(finish_reason, dict)
            and finish_reason.get("type") == "abort"
        ):
            continue
        meta_info.setdefault("prompt_tokens", 0)
        meta_info.setdefault("cached_tokens", 0)


class ChatCompletionPrefixCacheHitRatePatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.entrypoints.openai.serving_chat"
    target_class = "OpenAIServingChat"
    patch_name = "chat_completion_prefix_cache_hit_rate"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        success = self.patch_non_streaming_response(target_module)
        success &= self.patch_streaming_response(target_module)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def patch_non_streaming_response(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_handle_non_streaming_request", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        async def _wrapped(self, adapted_request: Any, request: Any, raw_request: Any):
            response = await original(self, adapted_request, request, raw_request)
            payload = _get_json_payload(response)
            if not isinstance(payload, dict):
                return response

            enable_cache_report = bool(
                getattr(
                    getattr(self, "tokenizer_manager", None), "server_args", None
                )
                and getattr(self.tokenizer_manager.server_args, "enable_cache_report", False)
            )
            usage = payload.get("usage")
            if not isinstance(usage, dict):
                return response
            if not _inject_prefix_cache_hit_rate(
                usage, enable_cache_report=enable_cache_report
            ):
                return response

            return _build_json_response(target_module, payload)

        self._mark_as_patched(_wrapped)
        setattr(cls, "_handle_non_streaming_request", _wrapped)
        return True

    @version_range(SGLANG_ALL_RANGE)
    def patch_streaming_response(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_generate_chat_stream", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        async def _wrapped(self, adapted_request: Any, request: Any, raw_request: Any):
            enable_cache_report = bool(
                getattr(
                    getattr(self, "tokenizer_manager", None), "server_args", None
                )
                and getattr(self.tokenizer_manager.server_args, "enable_cache_report", False)
            )
            async for chunk in original(self, adapted_request, request, raw_request):
                yield _patch_sse_chunk(chunk, enable_cache_report=enable_cache_report)

        self._mark_as_patched(_wrapped)
        setattr(cls, "_generate_chat_stream", _wrapped)
        return True


class ChatCompletionTimingPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.entrypoints.openai.serving_chat"
    target_class = "OpenAIServingChat"
    patch_name = "chat_completion_timing"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_non_streaming_response(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_non_streaming_response(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_build_chat_response", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        def _wrapped(self, request: Any, ret: list[dict[str, Any]], created: int):
            _complete_aborted_usage_metadata(ret)
            response = original(self, request, ret, created)
            if not ret:
                return response

            payload = _get_json_payload(response)
            if not isinstance(payload, dict):
                return response

            first_meta = ret[0].get("meta_info") if isinstance(ret[0], dict) else None
            if not isinstance(first_meta, dict):
                return response
            if not _inject_request_timing(payload, first_meta):
                return response

            return _build_json_response(target_module, payload)

        self._mark_as_patched(_wrapped)
        setattr(cls, "_build_chat_response", _wrapped)
        return True


class CompletionTimingPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.entrypoints.openai.serving_completions"
    target_class = "OpenAIServingCompletion"
    patch_name = "completion_timing"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_non_streaming_response(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_non_streaming_response(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_build_completion_response", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        def _wrapped(self, request: Any, ret: list[dict[str, Any]], created: int):
            response = original(self, request, ret, created)
            if not ret:
                return response

            payload = _get_json_payload(response)
            if not isinstance(payload, dict):
                return response

            first_meta = ret[0].get("meta_info") if isinstance(ret[0], dict) else None
            if not isinstance(first_meta, dict):
                return response
            if not _inject_request_timing(payload, first_meta):
                return response

            return _build_json_response(target_module, payload)

        self._mark_as_patched(_wrapped)
        setattr(cls, "_build_completion_response", _wrapped)
        return True
