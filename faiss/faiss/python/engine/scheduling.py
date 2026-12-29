"""
NOTE: Unified scheduling strategy registry and factory.

Defines which scheduling adapter to use for IVF search. This follows the
same registry pattern as placement.py for consistency.

Supported strategies:
  - "naive":   Standard IVF search, no staging/reorder.
  - "heterag": Staged nprobe + history reorder + speculation (HedraRAG).
  - "literag": Shard routing + hotlist + CPU offload (VectorLiteRAG).
  - "ours":    InfUMA-integrated staged search + SHM IPC coordination.

Usage in FaissEnginConfig:
    config.scheduling_strategy = "heterag"  # use HedraRAG adapter
    config.scheduling_strategy = "ours"     # use InfUMA-integrated adapter
"""

from __future__ import annotations

from typing import Any, Dict

# NOTE: Strategy registry: maps lowercase name → adapter identifier.
# The actual adapter construction happens in engine._build_scheduling_adapter().
SCHEDULING_STRATEGY_REGISTRY: Dict[str, str] = {
    "naive": "naive",      # No adapter (default Faiss behavior)
    "heterag": "heterag",  # HeteragSearchAdapter
    "literag": "literag",  # LiteragSearchAdapter
    "ours": "ours",        # OursSearchAdapter (InfUMA-integrated)
}


def validate_scheduling_strategy(strategy: str) -> str:
    """Validate and normalize scheduling strategy name.

    Args:
        strategy: Strategy name string (e.g., "naive", "heterag", "literag", "ours").

    Returns:
        Normalized strategy name (lowercase, stripped).

    Raises:
        ValueError: If strategy is not in SCHEDULING_STRATEGY_REGISTRY.
    """
    normalized = str(strategy or "naive").strip().lower()
    if normalized not in SCHEDULING_STRATEGY_REGISTRY:
        raise ValueError(
            f"unsupported scheduling_strategy: {strategy!r}. "
            f"Available: {sorted(SCHEDULING_STRATEGY_REGISTRY)}"
        )
    return normalized


def resolve_strategy_from_legacy(config: Any) -> str:
    """Auto-detect strategy from legacy boolean flags for backward compatibility.

    NOTE: This function bridges the gap between the new unified
    scheduling_strategy field and the legacy heterag_enabled/vectorliterag_enabled
    boolean fields. It ensures existing configs continue to work.

    Priority:
    1. If scheduling_strategy is explicitly set (not "naive"), use it.
    2. If heterag_enabled=True, return "heterag".
    3. If vectorliterag_enabled=True, return "literag".
    4. Otherwise, return "naive".

    Args:
        config: FaissEnginConfig instance with scheduling_strategy and legacy flags.

    Returns:
        Resolved strategy name.

    Raises:
        ValueError: If heterag_enabled and vectorliterag_enabled are both True.
    """
    # Check explicit scheduling_strategy first
    explicit_strategy = str(getattr(config, "scheduling_strategy", "naive") or "naive")
    explicit_strategy = explicit_strategy.strip().lower()
    if explicit_strategy != "naive":
        # Explicit strategy takes precedence
        return validate_scheduling_strategy(explicit_strategy)

    # Check legacy boolean flags
    heterag = bool(getattr(config, "heterag_enabled", False))
    literag = bool(getattr(config, "vectorliterag_enabled", False))

    if heterag and literag:
        raise ValueError(
            "heterag_enabled and vectorliterag_enabled are mutually exclusive; "
            "use scheduling_strategy field instead"
        )

    if heterag:
        return "heterag"
    if literag:
        return "literag"

    return "naive"


def get_strategy_defaults(strategy: str, nprobe: int) -> Dict[str, Any]:
    """Get default config values for a given strategy.

    NOTE: This provides sensible defaults for strategy-specific
    fields when they are not explicitly configured. Used by launch script
    to generate JSON config.

    Args:
        strategy: Strategy name (normalized).
        nprobe: Total nprobe value for deriving nprobe_minibatch.

    Returns:
        Dict of default field values for the strategy.
    """
    normalized = validate_scheduling_strategy(strategy)

    if normalized == "naive":
        return {
            "scheduling_strategy": "naive",
            "heterag_enabled": False,
            "vectorliterag_enabled": False,
        }

    if normalized == "heterag":
        return {
            "scheduling_strategy": "heterag",
            "heterag_enabled": True,
            "heterag_nprobe_minibatch": max(1, nprobe // 4) if nprobe > 0 else 0,
            "heterag_reorder_enabled": True,
            "heterag_history_max_entries": 2048,
            "vectorliterag_enabled": False,
        }

    if normalized == "literag":
        return {
            "scheduling_strategy": "literag",
            "vectorliterag_enabled": True,
            "vectorliterag_nprobe_minibatch": max(1, nprobe // 4) if nprobe > 0 else 0,
            "vectorliterag_reorder_enabled": True,
            "vectorliterag_history_max_entries": 2048,
            "heterag_enabled": False,
        }

    if normalized == "ours":
        return {
            "scheduling_strategy": "ours",
            "ours_ipc_enabled": True,
            "ours_nprobe_minibatch": max(1, nprobe // 4) if nprobe > 0 else 0,
            "ours_reorder_enabled": True,
            "ours_history_max_entries": 2048,
            "ours_residency_tracking_enabled": True,
            "heterag_enabled": False,
            "vectorliterag_enabled": False,
        }

    # Fallback (should not reach here after validation)
    return {"scheduling_strategy": "naive"}
