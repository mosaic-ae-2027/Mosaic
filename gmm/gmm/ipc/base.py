"""
Abstract base class for IPC backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

from ..types import (
    ComponentStatus,
    IpcCommand,
    IpcResponse,
    MemoryInfo,
    MemInfoStruct,
)


class IpcBackend(ABC):
    """Abstract base for all IPC mechanisms.

    Implementations must be thread-safe and handle all errors explicitly.
    """

    def __init__(self, component_name: str, config: Any):
        self._component_name = component_name
        self._config = config
        self._connected = False

    @abstractmethod
    def connect(self) -> None:
        """Establish connection to the component.

        Raises:
            IpcError: If connection fails
        """
        raise NotImplementedError("Subclasses must implement connect()")

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection and cleanup resources."""
        raise NotImplementedError("Subclasses must implement disconnect()")

    @abstractmethod
    def send_command(self, command: IpcCommand, timeout_ms: int) -> IpcResponse:
        """Send command and wait for response.

        Args:
            command: The IPC command to send
            timeout_ms: Maximum time to wait for response

        Returns:
            IpcResponse containing the result

        Raises:
            IpcTimeoutError: If command times out
            IpcProtocolError: If protocol error occurs
            IpcError: For other IPC errors
        """
        raise NotImplementedError("Subclasses must implement send_command()")

    @abstractmethod
    def query_status(self) -> ComponentStatus:
        """Query component health and status.

        Returns:
            ComponentStatus with current state

        Raises:
            IpcError: If status query fails
        """
        raise NotImplementedError("Subclasses must implement query_status()")

    @abstractmethod
    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics from component.

        Returns:
            MemoryInfo with current memory usage

        Raises:
            IpcError: If stats query fails
        """
        raise NotImplementedError("Subclasses must implement get_memory_stats()")

    @abstractmethod
    def get_mem_info(self) -> MemInfoStruct:
        """Get memory info structure from SHM state channel.

        Reads MemInfoStruct (total_size, used_size, prealloc_size)
        from the component's shared memory state channel.

        Returns:
            MemInfoStruct with memory information

        Raises:
            IpcError: If state channel not configured or read fails
        """
        raise NotImplementedError("Subclasses must implement get_mem_info()")

    def get_custom_state(self) -> Dict[str, Any]:
        """Get custom state fields from SHM state channel.

        Reads component-specific custom fields defined in the
        ShmStateLayout.custom_fields section.

        Returns:
            Dictionary of custom field names to values.
            Returns empty dict if no custom fields configured.

        Note:
            This is a default implementation that returns empty dict.
            Subclasses should override if custom state support is needed.
        """
        return {}

    # NOTE: Added set_mem_info_field for set_memory_budget support
    def set_mem_info_field(self, field_name: str, value: int) -> None:
        """Write a single MemInfoStruct field to the state channel.

        Used by connectors to set memory budget (total_size) via SHM.
        Not all backends support SHM writes; override in SHM-capable backends.

        Args:
            field_name: Field name (e.g., "total_size")
            value: Value to write

        Raises:
            IpcError: If not supported or write fails
        """
        from ..exceptions import IpcError
        raise IpcError(
            f"set_mem_info_field is not supported by {type(self).__name__}"
        )

    @property
    def is_connected(self) -> bool:
        """Check if backend is connected."""
        return self._connected

    @property
    def component_name(self) -> str:
        """Get the component name this backend is connected to."""
        return self._component_name

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
        return False
