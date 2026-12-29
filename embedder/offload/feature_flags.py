"""Environment-variable configuration for the embedder-offload patch.

All knobs are read from the process environment so the feature is controlled
entirely from the launch script / deployment, with zero code edits to the
served library. Nothing here has side effects on import.
"""

import os


def _truthy(name: str, default: str = "") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    """Master gate. When false the patch installs nothing (pristine behavior)."""
    return _truthy("EMBEDDER_OFFLOAD")


def threads() -> int:
    """CPU thread count pinned around the offloaded forward.

    The tiny b=1 GEMMs oversubscribe badly at the host default (28/56 threads:
    a ~2 ms layer balloons to ~130 ms). ~16 is the measured sweet spot.
    """
    try:
        n = int(os.getenv("EMBEDDER_OFFLOAD_THREADS", "16"))
        return n if n > 0 else 16
    except ValueError:
        return 16


def strategy() -> str:
    """Compute strategy. MVP supports only 's1' (fp16 storage + per-forward fp32 upcast)."""
    return os.getenv("EMBEDDER_OFFLOAD_STRATEGY", "s1").strip().lower() or "s1"


def max_batch() -> int:
    """Above this batch size, Model D is heavily dominated by GPU/streaming; warn.

    Set to 0 to disable the warning. Offload still runs (correctness is unaffected).
    """
    try:
        return int(os.getenv("EMBEDDER_OFFLOAD_MAX_BATCH", "1"))
    except ValueError:
        return 1


def active() -> bool:
    """Whole-embedder toggle: True => offload the entire embedder to CPU now.

    Default false (resident on GPU, zero overhead) until a budget signal / the
    control file activates it. This is the whole-unit plan: all-or-nothing.
    """
    return _truthy("EMBEDDER_OFFLOAD_ACTIVE")


def control_file() -> str:
    """Optional path re-read on every encode() for ONLINE toggling.

    When set and present, its contents (0/1) override ``active()``. This is the
    seam an InfUMA SHM/file budget driver plugs into to flip residency online.
    """
    return os.getenv("EMBEDDER_OFFLOAD_CONTROL_FILE", "").strip()


# ---- InfUMA SHM integration ----

def shm_enabled() -> bool:
    """Enable the InfUMA SHM control plane (MemInfo budget + ServingInfo)."""
    return _truthy("EMBEDDER_OFFLOAD_SHM")


def shm_device() -> int:
    """Logical device id used in the SHM segment names (embedder_meminfo_{dev})."""
    try:
        return int(os.getenv("EMBEDDER_OFFLOAD_SHM_DEVICE", "0"))
    except ValueError:
        return 0


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def shm_poll_interval_ms() -> int:
    return _int_env("EMBEDDER_OFFLOAD_SHM_POLL_MS", 30)


def shm_eager_grace_ms() -> int:
    return _int_env("EMBEDDER_OFFLOAD_SHM_GRACE_MS", 60)


def shm_lock_timeout_ms() -> int:
    return _int_env("EMBEDDER_OFFLOAD_SHM_LOCK_MS", 10)


def shm_hysteresis_mib() -> int:
    return _int_env("EMBEDDER_OFFLOAD_SHM_HYSTERESIS_MIB", 64)
