"""
Daemon for InfUMA Manager.

Provides background service with HTTP API and Unix socket for CLI.
"""

import asyncio
import logging
import os
import signal
from dataclasses import dataclass, field
from typing import Dict, Optional

from .. import InfUMAManager
from ..logging import setup_infuma_logging

logger = logging.getLogger(__name__)


@dataclass
class DaemonConfig:
    """Configuration for InfUMA daemon."""
    http_port: int = 8080
    unix_socket_path: str = "/tmp/infuma/infuma.sock"
    log_level: str = "INFO"
    enable_http: bool = True
    enable_unix_socket: bool = True
    enable_memory_log: bool = False
    memory_log_interval: float = 5.0
    # Memory stats logging (JSONL persistence)
    memory_log_path: str = ""  # Empty = resolve via env/default
    memory_log_max_file_bytes: int = 100 * 1024**2
    memory_log_max_rotations: int = 3
    # ServingInfo monitoring and logging
    enable_serving_log: bool = False
    serving_log_path: str = ""  # Empty = resolve via env/default
    serving_sample_interval: float = 1.0
    serving_log_max_file_bytes: int = 100 * 1024**2
    serving_log_max_rotations: int = 3
    # NOTE: Idle window for pausing periodic JSONL writes
    # (mirrors Faiss EngineObservabilityLogger.idle_pause_s). When a
    # component shows no arrivals/completions/pending work for this many
    # seconds, ServingStatsLogger and MemoryStatsLogger skip its periodic
    # writes until the next request. ScalingEvent records are not gated.
    # Set to 0.0 to disable.
    observability_idle_pause_s: float = 5.0
    runtime_scaling_strategy: str = "none"
    runtime_scaling_params: Dict[str, str] = field(default_factory=dict)


class InfUMADaemon:
    """Background daemon for InfUMA Manager.

    Provides:
    - Unix socket for CLI communication (JSON-RPC)
    - HTTP API for external integration (optional)
    - Background health monitoring
    - Policy enforcement
    """

    def __init__(self, config: DaemonConfig):
        self._config = config
        self._manager = InfUMAManager()
        self._http_server: Optional[asyncio.AbstractServer] = None
        self._unix_server: Optional[asyncio.AbstractServer] = None
        self._running = False
        self._shutdown_event = asyncio.Event()
        # NOTE: Store loggers as instance attrs for proper cleanup in stop()
        self._memory_logger: Optional[object] = None
        self._serving_logger: Optional[object] = None

    async def start(self) -> None:
        """Start the daemon."""
        if self._running:
            return

        setup_infuma_logging(self._config.log_level)

        # Setup signal handlers
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                asyncio.get_event_loop().add_signal_handler(
                    sig, self._signal_handler
                )
            except Exception:
                pass

        # Start Manager
        self._manager.start()

        # Apply idle-pause window before any monitoring loop kicks off so the
        # very first tick already honours it. Both memory and serving loggers
        # share this gate (per-component, driven by ServingInfo deltas).
        self._manager.get_resource_monitor().set_idle_pause(
            self._config.observability_idle_pause_s
        )

        # Start resource monitoring if enabled
        if self._config.enable_memory_log:
            from ..monitoring.memory_logger import MemoryStatsLogger, resolve_memory_log_path
            mem_log_path = resolve_memory_log_path(self._config.memory_log_path)
            self._memory_logger = MemoryStatsLogger(
                log_path=mem_log_path,
                max_file_bytes=self._config.memory_log_max_file_bytes,
                max_rotations=self._config.memory_log_max_rotations,
            )
            self._manager.get_resource_monitor().set_memory_logger(self._memory_logger)
            self._manager.start_resource_monitoring(self._config.memory_log_interval)
            logger.info("  Memory log: %s (interval=%.1fs)", mem_log_path, self._config.memory_log_interval)

        # Start serving stats monitoring and logging if enabled
        if self._config.enable_serving_log:
            from ..monitoring.serving_logger import (
                ServingStatsLogger,
                resolve_serving_log_path,
            )
            log_path = resolve_serving_log_path(self._config.serving_log_path)
            self._serving_logger = ServingStatsLogger(
                log_path=log_path,
                max_file_bytes=self._config.serving_log_max_file_bytes,
                max_rotations=self._config.serving_log_max_rotations,
            )
            self._manager.get_resource_monitor().set_serving_logger(self._serving_logger)
            self._manager.start_serving_monitoring(self._config.serving_sample_interval)
            logger.info("  Serving log: %s (interval=%.1fs)", log_path, self._config.serving_sample_interval)

        if self._config.runtime_scaling_strategy.lower() != "none":
            runtime_params = self._config.runtime_scaling_params or {}
            self._manager.start_runtime_scaling(
                self._config.runtime_scaling_strategy,
                runtime_params,
            )
            logger.info(
                "  Runtime scaling: enabled (strategy=%s, params=%s)",
                self._config.runtime_scaling_strategy,
                runtime_params,
            )

        # Start Unix socket server
        if self._config.enable_unix_socket:
            await self._start_unix_socket()

        # Start HTTP server
        if self._config.enable_http:
            await self._start_http()

        self._running = True
        logger.info("InfUMA daemon started on:")
        if self._config.enable_unix_socket:
            logger.info("  Unix socket: %s", self._config.unix_socket_path)
        if self._config.enable_http:
            logger.info("  HTTP: http://localhost:%d", self._config.http_port)

        # Wait for shutdown
        await self._shutdown_event.wait()

    async def _start_unix_socket(self) -> None:
        """Start Unix socket server for CLI communication."""
        socket_dir = os.path.dirname(self._config.unix_socket_path)
        os.makedirs(socket_dir, exist_ok=True)

        # Remove existing socket file
        try:
            os.unlink(self._config.unix_socket_path)
        except FileNotFoundError:
            pass

        from .rpc import JSONRPCServer
        rpc_server = JSONRPCServer(self._manager, shutdown_callback=self._shutdown_event.set)

        self._unix_server = await asyncio.start_unix_server(
            rpc_server.handle_client,
            path=self._config.unix_socket_path
        )

    async def _start_http(self) -> None:
        """Start HTTP API server."""
        # Placeholder for HTTP server
        # Would use aiohttp or FastAPI here
        pass

    def _signal_handler(self) -> None:
        """Handle shutdown signals."""
        logger.info("Received shutdown signal...")
        self._shutdown_event.set()

    async def stop(self) -> None:
        """Stop the daemon."""
        if not self._running:
            return

        self._shutdown_event.set()

        # Cleanup loggers (flush + close file handles)
        if self._memory_logger is not None:
            self._memory_logger.close()
            self._memory_logger = None
        if self._serving_logger is not None:
            self._serving_logger.close()
            self._serving_logger = None

        # Stop servers
        if self._unix_server:
            self._unix_server.close()
            await self._unix_server.wait_closed()

        if self._http_server:
            self._http_server.close()
            await self._http_server.wait_closed()

        try:
            self._manager.stop_runtime_scaling()
        except Exception:
            logger.debug("stop_runtime_scaling raised", exc_info=True)

        # Stop Manager
        self._manager.stop()

        self._running = False
        logger.info("InfUMA daemon stopped")

    @property
    def is_running(self) -> bool:
        """Check if daemon is running."""
        return self._running


async def main_daemon():
    """Main entry point for daemon."""
    config = DaemonConfig()
    daemon = InfUMADaemon(config)

    try:
        await daemon.start()
    except KeyboardInterrupt:
        await daemon.stop()


if __name__ == "__main__":
    asyncio.run(main_daemon())
