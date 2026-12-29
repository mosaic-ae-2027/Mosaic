"""Freshness checks for optimistic AMS authorizations."""

from __future__ import annotations

from typing import Any, Mapping


def semantic_authorization_is_current(
    identity: Mapping[str, Any],
    latest_epoch: Any | None,
    generation_beacon: int | None,
) -> bool:
    def value(name: str) -> Any:
        if isinstance(latest_epoch, Mapping):
            return latest_epoch.get(name)
        return getattr(latest_epoch, name, None)

    return bool(
        latest_epoch is not None
        and generation_beacon == identity.get("generation")
        and value("run_id") == identity.get("run_id")
        and value("sequence") == identity.get("sequence")
        and value("semantic_generation") == identity.get("generation")
        and value("entry_digest") == identity.get("entry_digest")
    )
