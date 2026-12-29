from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping


class SemanticIntentError(ValueError):
    pass


_LIFECYCLES = {"LIVE", "SUSPENDED", "COMPLETED"}
_RETURN_CLASSES = {"MUST", "MAY", "NEVER"}
_FRONTIER_RELATIONS = {"ON_FRONTIER", "BLOCKS_FRONTIER", "OFF_FRONTIER"}


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticIntentError(f"{name} must be a nonempty string")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SemanticIntentError(f"{name} must be a nonnegative integer")
    return value


def _unit_interval(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticIntentError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise SemanticIntentError(f"{name} must lie in [0, 1]")
    return result


def make_opaque_scope_digest(
    component_instance_id: str, resource_scope_id: str
) -> str:
    """Return the private AMS/CMM join key for one resource scope."""

    body = {
        "schema_version": "ame.opaque-resource-scope.v1",
        "component_instance_id": _text(
            "component_instance_id", component_instance_id
        ),
        "resource_scope_id": _text("resource_scope_id", resource_scope_id),
    }
    encoded = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SemanticResidencyIntent:
    """Semantic fact consumed privately by one component's CMM adapter."""

    component_instance_id: str
    opaque_scope_digest: str
    lifecycle: str
    return_class: str
    frontier_relation: str
    root_weight: float
    semantic_epoch: int
    confidence: float
    attained_progress_ordinal: int = 0

    def __post_init__(self) -> None:
        _text("component_instance_id", self.component_instance_id)
        digest = _text("opaque_scope_digest", self.opaque_scope_digest)
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise SemanticIntentError(
                "opaque_scope_digest must be a lowercase SHA-256 digest"
            )
        if self.lifecycle not in _LIFECYCLES:
            raise SemanticIntentError("unsupported lifecycle")
        if self.return_class not in _RETURN_CLASSES:
            raise SemanticIntentError("unsupported return class")
        if self.frontier_relation not in _FRONTIER_RELATIONS:
            raise SemanticIntentError("unsupported frontier relation")
        try:
            root_weight = float(self.root_weight)
        except (TypeError, ValueError) as exc:
            raise SemanticIntentError("root_weight must be numeric") from exc
        if not math.isfinite(root_weight) or root_weight < 0.0:
            raise SemanticIntentError("root_weight must be finite and nonnegative")
        _nonnegative_int("semantic_epoch", self.semantic_epoch)
        _unit_interval("confidence", self.confidence)
        _nonnegative_int(
            "attained_progress_ordinal", self.attained_progress_ordinal
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-residency-intent.v1",
            "component_instance_id": self.component_instance_id,
            "opaque_scope_digest": self.opaque_scope_digest,
            "lifecycle": self.lifecycle,
            "return_class": self.return_class,
            "frontier_relation": self.frontier_relation,
            "root_weight": float(self.root_weight),
            "semantic_epoch": self.semantic_epoch,
            "confidence": float(self.confidence),
            "attained_progress_ordinal": self.attained_progress_ordinal,
        }
