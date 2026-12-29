"""
InfUMA - Manager for multi-component memory orchestration.

NOTE: Updated exports: removed MemoryStats, AllocationResult, Policy.
Added MemoryInfo as canonical type.
"""

from .exceptions import (
    AllocationFailedError,
    ComponentExistsError,
    ComponentNotFoundError,
    InfUMAError,
    InsufficientMemoryError,
    IpcError,
    IpcTimeoutError,
    PolicyViolationError,
)
from .manager import InfUMAManager
from .registry import ComponentHandle, ComponentRegistry
from .types import (
    BudgetSnapshot,
    SERVING_INFO_FIELDS,
    ComponentStatus,
    ComponentType,
    CompositeIpcConfig,
    IpcCommand,
    IpcConfig,
    IpcResponse,
    LLMBackendType,
    MemoryConfig,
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
    "InfUMAManager",
    "ComponentRegistry",
    "ComponentHandle",
    "ComponentType",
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
    "InfUMAError",
    "ComponentNotFoundError",
    "ComponentExistsError",
    "IpcError",
    "IpcTimeoutError",
    "AllocationFailedError",
    "InsufficientMemoryError",
    "PolicyViolationError",
]
