"""Register the standalone whole-weight CMM through GMM's open connector API."""

import mmap
import os
import struct


def read_budget_domain(device_id: int) -> tuple[int, int]:
    """Read the measured opaque residency points published by the CMM."""
    path = f"/dev/shm/embedder_meminfo_{int(device_id)}"
    fd = os.open(path, os.O_RDONLY)
    try:
        if os.fstat(fd).st_size < 40:
            raise RuntimeError(f"whole-weight MemInfo lacks budget-domain fields: {path}")
        view = mmap.mmap(fd, 40, access=mmap.ACCESS_READ)
        try:
            view.seek(24)
            lower, upper = struct.unpack("=qq", view.read(16))
        finally:
            view.close()
    finally:
        os.close(fd)
    if lower < 0 or upper < lower:
        raise RuntimeError(f"invalid whole-weight budget domain: {(lower, upper)}")
    return int(lower), int(upper)


def read_symmetric_budget_domain(device_ids) -> tuple[int, int]:
    """Lower multiple replica-local domains to one safe per-device budget."""
    rows = tuple(read_budget_domain(int(value)) for value in device_ids)
    if not rows:
        raise ValueError("at least one embedder device is required")
    return max(row[0] for row in rows), max(row[1] for row in rows)


def register_embedder(
    manager,
    *,
    device_id: int = 0,
    name: str = "embedder",
    priority=None,
):
    """Register after the component has created its MemInfo channels."""
    from gmm.types import (
        ComponentType,
        MemoryConfig,
        PriorityTier,
        ShmIpcConfig,
    )

    lower, upper = read_budget_domain(device_id)
    return manager.register(
        name=name,
        component_type=ComponentType.CUSTOM,
        component_kind="embedding",
        ipc_config=ShmIpcConfig(
            shm_prefix="/embedder_meminfo",
            device_ids=[int(device_id)],
            state_shm_suffix="",
            state_shm_readonly=False,
        ),
        memory_config=MemoryConfig(
            min_guarantee=lower,
            max_limit=upper,
            priority_tier=priority or PriorityTier.NORMAL,
            preemption_enabled=True,
        ),
    )
