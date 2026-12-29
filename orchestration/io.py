"""Small file and wire helpers shared by online controllers."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping


class PublicQuoteError(ValueError):
    pass


def canonical_digest(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be finite JSON") from exc
    return hashlib.sha256(payload.encode()).hexdigest()


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json_object(path: Path) -> Mapping[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def semantic_identity(row: Mapping[str, Any], run_id: str) -> Mapping[str, Any]:
    epoch = row.get("semantic_epoch") or {}
    return {
        "run_id": run_id,
        "sequence": epoch.get("sequence"),
        "generation": epoch.get("generation"),
        "entry_digest": epoch.get("entry_digest"),
    }


def target_from_public_quote(
    row: Mapping[str, Any], *, arm: str, candidate_id: str
) -> tuple[dict[str, int], dict[str, int]]:
    quotes = (
        ((row.get("expected_cost_shadow") or {}).get("component_quotes") or {})
        .get(arm, {})
        .get(candidate_id, {})
    )
    if not isinstance(quotes, Mapping) or not quotes:
        raise PublicQuoteError("selected candidate quote is unavailable")
    current: dict[str, int] = {}
    target: dict[str, int] = {}
    for component, quote in quotes.items():
        if not isinstance(quote, Mapping) or quote.get("feasible") is not True:
            raise PublicQuoteError("selected candidate lacks a feasible public quote")
        current[str(component)] = int(quote["source_budget_bytes"])
        target[str(component)] = int(quote["target_budget_bytes"])
    if current == target:
        raise PublicQuoteError("selected candidate is a no-op")
    return current, target
