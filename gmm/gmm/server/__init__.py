"""
Server module for GMM Manager daemon.

Provides daemon mode for background operation with HTTP API and
Unix socket for CLI communication.
"""

from .daemon import GMMDaemon
from .rpc import JSONRPCServer

__all__ = ["GMMDaemon", "JSONRPCServer"]
