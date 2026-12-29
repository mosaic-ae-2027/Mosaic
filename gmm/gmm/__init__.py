"""
GMM - Manager for multi-component memory orchestration.

NOTE: Updated exports: removed MemoryStats, AllocationResult, Policy.
Added MemoryInfo as canonical type.
"""

from .exceptions import (
    AllocationFailedError,
    ComponentExistsError,
    ComponentNotFoundError,
    GMMError,
    InsufficientMemoryError,
    IpcError,
    IpcTimeoutError,
    PolicyViolationError,
)
from .manager import GMMManager
from .registry import ComponentHandle, ComponentRegistry
from .types import (
    BudgetSnapshot,
    SERVING_INFO_FIELDS,
    BottleneckClass,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    CompositeIpcConfig,
    Granularity,
    IpcCommand,
    IpcConfig,
    IpcResponse,
    LLMBackendType,
    MemoryConfig,
    MemoryEffect,
    MemoryInfo,
    PendingShrinkIntent,
    PendingShrinkStatus,
    PolicyViolation,
    PriorityTier,
    ServingInfo,
    ShmIpcConfig,
    SocketIpcConfig,
)

__version__ = "0.2.0"
__all__ = [
    "GMMManager",
    "ComponentRegistry",
    "ComponentHandle",
    "ComponentType",
    "CapabilityProfile",
    "Granularity",
    "MemoryEffect",
    "BottleneckClass",
    "PriorityTier",
    "IpcConfig",
    "ShmIpcConfig",
    "SocketIpcConfig",
    "CompositeIpcConfig",
    "MemoryConfig",
    "MemoryInfo",
    "BudgetSnapshot",
    "PendingShrinkIntent",
    "PendingShrinkStatus",
    "ServingInfo",
    "SERVING_INFO_FIELDS",
    "ComponentStatus",
    "IpcCommand",
    "IpcResponse",
    "PolicyViolation",
    "LLMBackendType",
    "GMMError",
    "ComponentNotFoundError",
    "ComponentExistsError",
    "IpcError",
    "IpcTimeoutError",
    "AllocationFailedError",
    "InsufficientMemoryError",
    "PolicyViolationError",
]
