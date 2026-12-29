# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
Feature flags for selective SGLang patch loading.

Control which patch categories are enabled via the ``KVCACHED_PATCH_FEATURES``
environment variable (comma-separated).  When the variable is absent or empty,
all stable features are enabled (backward-compatible default). Experimental
features such as ``ame_shadow`` require explicit opt-in through
``KVCACHED_PATCH_FEATURES_EXTRA``.

Example::

    # Track continuation ownership without changing local eviction/scheduling:
    export KVCACHED_PATCH_FEATURES=elastic_memory,session_ownership

Dependencies:
    - ``shrink`` requires ``elastic_memory``.
    - ``session_eviction`` and ``session_scheduling`` require
      ``session_ownership``.
    - legacy ``session`` expands to all three session feature categories.
"""

from __future__ import annotations

import functools
import os
from typing import FrozenSet

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

# ── Canonical feature names ──────────────────────────────────────────────────

FEATURE_ELASTIC_MEMORY = "elastic_memory"
FEATURE_SHRINK = "shrink"
# Backward-compatible umbrella alias.  New experiments should name the three
# categories explicitly so ownership observability is not confounded with a
# local CMM policy.
FEATURE_SESSION = "session"
FEATURE_SESSION_OWNERSHIP = "session_ownership"
FEATURE_SESSION_EVICTION = "session_eviction"
FEATURE_SESSION_SCHEDULING = "session_scheduling"
FEATURE_OBSERVABILITY = "observability"
FEATURE_AME_SHADOW = "ame_shadow"
FEATURE_AME_BUDGET_TERMINAL = "ame_budget_terminal"
FEATURE_AME_STATE_STAMP = "ame_state_stamp"
FEATURE_AME_SEMANTIC_RETENTION = "ame_semantic_retention"

DEFAULT_FEATURES: frozenset[str] = frozenset(
    {FEATURE_ELASTIC_MEMORY, FEATURE_SHRINK, FEATURE_SESSION, FEATURE_OBSERVABILITY}
)
ALL_FEATURES: frozenset[str] = DEFAULT_FEATURES | {
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_AME_SHADOW,
    FEATURE_AME_BUDGET_TERMINAL,
    FEATURE_AME_STATE_STAMP,
    FEATURE_AME_SEMANTIC_RETENTION,
}

# ── Dependency rules ─────────────────────────────────────────────────────────
# Mapping: feature -> set of features it implicitly requires.
_FEATURE_DEPENDENCIES: dict[str, set[str]] = {
    FEATURE_SHRINK: {FEATURE_ELASTIC_MEMORY},
    FEATURE_SESSION: {
        FEATURE_SESSION_OWNERSHIP,
        FEATURE_SESSION_EVICTION,
        FEATURE_SESSION_SCHEDULING,
    },
    FEATURE_SESSION_EVICTION: {FEATURE_SESSION_OWNERSHIP},
    FEATURE_SESSION_SCHEDULING: {FEATURE_SESSION_OWNERSHIP},
    FEATURE_AME_BUDGET_TERMINAL: {FEATURE_SHRINK, FEATURE_ELASTIC_MEMORY},
    FEATURE_AME_STATE_STAMP: {FEATURE_ELASTIC_MEMORY},
    FEATURE_AME_SEMANTIC_RETENTION: {FEATURE_SESSION_OWNERSHIP},
}

# ── Public API ───────────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=1)
def get_enabled_features() -> FrozenSet[str]:
    """Return the set of enabled patch features.

    Reads ``KVCACHED_PATCH_FEATURES`` once and caches the result.
    """
    raw = os.getenv("KVCACHED_PATCH_FEATURES", "").strip()
    extra = os.getenv("KVCACHED_PATCH_FEATURES_EXTRA", "").strip()

    requested: set[str] = set(DEFAULT_FEATURES) if not raw else set()
    for token in ",".join(value for value in (raw, extra) if value).split(","):
        name = token.strip().lower()
        if not name:
            continue
        if name not in ALL_FEATURES:
            logger.warning(
                "Unknown patch feature '%s' in KVCACHED_PATCH_FEATURES "
                "(valid: %s) — ignored",
                name,
                ", ".join(sorted(ALL_FEATURES)),
            )
            continue
        requested.add(name)

    if not requested:
        logger.warning(
            "KVCACHED_PATCH_FEATURES set but contains no valid features — "
            "falling back to all features"
        )
        requested = set(DEFAULT_FEATURES)

    # Dependency resolution.  Use a fixed point because an umbrella alias can
    # add a feature that itself has dependencies.
    resolved = set(requested)
    pending = list(requested)
    while pending:
        feature = pending.pop()
        missing = _FEATURE_DEPENDENCIES.get(feature, set()) - resolved
        if not missing:
            continue
        logger.info(
            "Feature '%s' requires %s — auto-enabling",
            feature,
            ", ".join(sorted(missing)),
        )
        resolved.update(missing)
        pending.extend(sorted(missing))

    return frozenset(resolved)


def is_feature_enabled(feature: str) -> bool:
    """Check whether a specific patch feature is enabled."""
    return feature in get_enabled_features()


def reset_feature_cache() -> None:
    """Clear the cached feature set.  Intended for tests only."""
    get_enabled_features.cache_clear()
