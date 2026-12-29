"""Canonical AME request-context wire format for the SGLang boundary."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
from typing import Any, Mapping


AME_CONTEXT_HEADER = "X-AME-Context"
AME_CONTEXT_ATTR = "_kvcached_ame_context"
AME_CONTEXT_DIGEST_ATTR = "_kvcached_ame_context_digest"
AME_CONTEXT_SCHEMA = "ame.request-context.v1"
AME_CONTEXT_MAX_DECODED_BYTES = 4096
AME_CONTEXT_MAX_ENCODED_BYTES = (AME_CONTEXT_MAX_DECODED_BYTES * 4 + 2) // 3

_REQUIRED_FIELDS = {
    "schema_version",
    "problem_id",
    "root_id",
    "continuation_id",
    "semantic_epoch",
}
_OPTIONAL_FIELDS = {
    "parent_continuation_id",
    "join_path",
    "root_weight",
    "trace_id",
}


class AMEContextError(ValueError):
    """Raised when AME context is missing, ambiguous, or non-canonical."""


def ame_context_required(request: Any = None) -> bool:
    globally_required = os.getenv(
        "KVCACHED_AME_CONTEXT_REQUIRED", "false"
    ).lower() in (
        "true",
        "1",
    )
    if globally_required:
        return True
    required_paths = {
        value.strip()
        for value in os.getenv(
            "KVCACHED_AME_CONTEXT_REQUIRED_PATHS", ""
        ).split(",")
        if value.strip()
    }
    if request is None or not required_paths:
        return False
    path = getattr(getattr(request, "url", None), "path", None)
    return path in required_paths


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AMEContextError("AME context must be finite canonical JSON") from exc


def _require_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AMEContextError(f"{name} must be a nonempty string")
    return value


def normalize_ame_context(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the public context without adding physical state."""

    if not isinstance(value, Mapping):
        raise AMEContextError("AME context must be a mapping")
    fields = set(value)
    missing = _REQUIRED_FIELDS - fields
    extra = fields - (_REQUIRED_FIELDS | _OPTIONAL_FIELDS)
    if missing:
        raise AMEContextError(f"AME context fields missing: {sorted(missing)}")
    if extra:
        raise AMEContextError(f"AME context fields unsupported: {sorted(extra)}")
    if value["schema_version"] != AME_CONTEXT_SCHEMA:
        raise AMEContextError("unexpected AME context schema")
    epoch = value["semantic_epoch"]
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise AMEContextError("semantic_epoch must be a nonnegative integer")
    parent = value.get("parent_continuation_id")
    if parent is not None:
        parent = _require_id("parent_continuation_id", parent)
    trace_id = value.get("trace_id")
    if trace_id is not None:
        trace_id = _require_id("trace_id", trace_id)
    join_path = value.get("join_path", [])
    if not isinstance(join_path, list):
        raise AMEContextError("join_path must be a list")
    join_path = [_require_id("join_path member", member) for member in join_path]
    weight = float(value.get("root_weight", 1.0))
    if not math.isfinite(weight) or weight <= 0.0:
        raise AMEContextError("root_weight must be finite and positive")
    return {
        "schema_version": AME_CONTEXT_SCHEMA,
        "problem_id": _require_id("problem_id", value["problem_id"]),
        "root_id": _require_id("root_id", value["root_id"]),
        "continuation_id": _require_id(
            "continuation_id", value["continuation_id"]
        ),
        "semantic_epoch": epoch,
        "parent_continuation_id": parent,
        "join_path": join_path,
        "root_weight": weight,
        "trace_id": trace_id,
    }


def ame_context_digest(value: Mapping[str, Any]) -> str:
    normalized = normalize_ame_context(value)
    return hashlib.sha256(_canonical_json(normalized)).hexdigest()


def encode_ame_context(value: Mapping[str, Any]) -> str:
    normalized = normalize_ame_context(value)
    encoded = base64.urlsafe_b64encode(_canonical_json(normalized)).decode("ascii")
    return encoded.rstrip("=")


def decode_ame_context(header_value: str) -> dict[str, Any]:
    if not isinstance(header_value, str) or not header_value:
        raise AMEContextError("AME context header must be a nonempty string")
    if len(header_value) > AME_CONTEXT_MAX_ENCODED_BYTES:
        raise AMEContextError("AME context exceeds encoded size limit")
    if "=" in header_value:
        raise AMEContextError("AME context header must use unpadded base64url")
    try:
        raw = base64.b64decode(
            header_value + ("=" * (-len(header_value) % 4)),
            altchars=b"-_",
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise AMEContextError("AME context header is not valid base64url") from exc
    if len(raw) > AME_CONTEXT_MAX_DECODED_BYTES:
        raise AMEContextError("AME context exceeds decoded size limit")
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AMEContextError("AME context header is not valid JSON") from exc
    normalized = normalize_ame_context(decoded)
    if raw != _canonical_json(normalized):
        raise AMEContextError("AME context JSON is not canonical")
    if encode_ame_context(normalized) != header_value:
        raise AMEContextError("AME context base64url is not canonical")
    return normalized


def context_from_request(request: Any) -> dict[str, Any] | None:
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    getlist = getattr(headers, "getlist", None)
    if callable(getlist):
        values = list(getlist(AME_CONTEXT_HEADER))
        if len(values) > 1:
            raise AMEContextError("duplicate X-AME-Context headers are ambiguous")
        value = values[0] if values else None
    else:
        value = headers.get(AME_CONTEXT_HEADER)
    return None if value is None else decode_ame_context(value)
