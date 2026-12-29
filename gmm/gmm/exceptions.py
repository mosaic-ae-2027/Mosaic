"""
Custom exceptions for GMM Manager.

All exceptions follow the rule: always raise/return errors, never fail silently.
"""


class GMMError(RuntimeError):
    """Base exception for all GMM errors."""

    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ComponentNotFoundError(GMMError):
    """Raised when a requested component is not found in the registry."""

    def __init__(self, component_name: str):
        super().__init__(
            f"Component '{component_name}' not found",
            {"component_name": component_name}
        )
        self.component_name = component_name


class ComponentExistsError(GMMError):
    """Raised when attempting to register a component with a duplicate name."""

    def __init__(self, component_name: str):
        super().__init__(
            f"Component '{component_name}' already registered",
            {"component_name": component_name}
        )
        self.component_name = component_name


class IpcError(GMMError):
    """Base exception for IPC-related errors."""
    pass


class IpcTimeoutError(IpcError):
    """Raised when an IPC command times out."""

    def __init__(self, operation: str, timeout_ms: int, details: dict = None):
        super().__init__(
            f"IPC operation '{operation}' timed out after {timeout_ms}ms",
            {"operation": operation, "timeout_ms": timeout_ms, **(details or {})}
        )
        self.operation = operation
        self.timeout_ms = timeout_ms


class IpcProtocolError(IpcError):
    """Raised when IPC protocol is violated."""

    def __init__(self, message: str, expected: str = None, actual: str = None):
        details = {}
        if expected:
            details["expected"] = expected
        if actual:
            details["actual"] = actual
        super().__init__(message, details)


class AllocationFailedError(GMMError):
    """Raised when memory allocation fails."""

    def __init__(self, component_name: str, requested_bytes: int, reason: str):
        super().__init__(
            f"Failed to allocate {requested_bytes} bytes for '{component_name}': {reason}",
            {
                "component_name": component_name,
                "requested_bytes": requested_bytes,
                "reason": reason
            }
        )
        self.component_name = component_name
        self.requested_bytes = requested_bytes
        self.reason = reason


class InsufficientMemoryError(AllocationFailedError):
    """Raised when there is insufficient memory to fulfill an allocation request."""

    def __init__(self, component_name: str, requested_bytes: int, available_bytes: int):
        super().__init__(
            component_name,
            requested_bytes,
            f"Insufficient memory (requested: {requested_bytes}, available: {available_bytes})"
        )
        self.available_bytes = available_bytes


class PolicyViolationError(GMMError):
    """Raised when a component violates its priority policy."""

    def __init__(self, component_name: str, violation_type: str, message: str, details: dict = None):
        super().__init__(
            f"Policy violation for '{component_name}' ({violation_type}): {message}",
            {
                "component_name": component_name,
                "violation_type": violation_type,
                "message": message,
                **(details or {})
            }
        )
        self.component_name = component_name
        self.violation_type = violation_type


class ConnectorError(GMMError):
    """Raised when a component connector encounters an error."""
    pass


class ConfigurationError(GMMError):
    """Raised when there is an error in the configuration."""
    pass


class ConformanceError(ConfigurationError):
    """Raised when a connector fails the registration-time conformance check.

    Covers a factory that is not a ``ComponentConnector`` subclass, a
    contradictory/ill-formed ``CapabilityProfile``, or a connector that does not
    satisfy the required control-plane / SHM contract.
    """
    pass


class NotImplementedError(GMMError):
    """Raised when a feature is not yet implemented."""
    pass
