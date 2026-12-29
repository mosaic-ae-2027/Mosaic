"""
Server module for InfUMA Manager daemon.

Provides daemon mode for background operation with HTTP API and
Unix socket for CLI communication.
"""

from .daemon import InfUMADaemon
from .rpc import JSONRPCServer

__all__ = ["InfUMADaemon", "JSONRPCServer"]
