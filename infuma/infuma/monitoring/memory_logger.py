"""
MemoryStatsLogger — JSONL file writer for MemorySnapshot and ScalingEvent time-series.

Writes one JSON object per line, using ``record_type`` to distinguish:
  - "memory_snapshot": periodic capacity/usage snapshots
  - "scaling_event":  rebalance/budget_set operations

Streaming-friendly: jq, pandas.read_json(lines=True), grep, tail -f, etc.

Features:
  - Append-only writes (~200 bytes each), low overhead
  - File rotation when max_file_bytes is exceeded
  - Configurable log path via DaemonConfig or INFUMA_MEMORY_LOG_PATH env var
"""

import json
import logging
import os
from dataclasses import asdict
from typing import Optional

from ..types import MemorySnapshot, PriorityTier, ScalingEvent

logger = logging.getLogger(__name__)


class MemoryStatsLogger:
    """Append MemorySnapshot and ScalingEvent records to a JSONL file with rotation.

    Args:
        log_path: Path to the JSONL output file
        max_file_bytes: Max file size before rotation (default 100MB)
        max_rotations: Number of rotated files to keep (default 3)
    """

    def __init__(
        self,
        log_path: str,
        max_file_bytes: int = 100 * 1024**2,
        max_rotations: int = 3,
    ):
        self._log_path = log_path
        self._max_file_bytes = max_file_bytes
        self._max_rotations = max_rotations
        self._file = None
        self._open()

    def _open(self) -> None:
        """Open the log file for append."""
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        self._file = open(self._log_path, "a", encoding="utf-8")

    def _should_rotate(self) -> bool:
        """Check if the current log file exceeds the size limit."""
        try:
            return os.path.getsize(self._log_path) >= self._max_file_bytes
        except OSError:
            return False

    def _rotate(self) -> None:
        """Rotate log files: .jsonl -> .jsonl.1, .jsonl.1 -> .jsonl.2, etc."""
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass

        oldest = f"{self._log_path}.{self._max_rotations}"
        if os.path.exists(oldest):
            try:
                os.remove(oldest)
            except OSError:
                pass

        for i in range(self._max_rotations, 0, -1):
            src = f"{self._log_path}.{i}" if i > 0 else self._log_path
            dst = f"{self._log_path}.{i + 1}"
            if os.path.exists(src):
                try:
                    os.rename(src, dst)
                except OSError:
                    pass

        if os.path.exists(self._log_path):
            try:
                os.rename(self._log_path, f"{self._log_path}.1")
            except OSError:
                pass

        self._open()
        logger.info("Rotated memory stats log at %s", self._log_path)

    def _write_record(self, record: dict) -> None:
        """Write a single JSON line and check rotation.

        Args:
            record: Dict to serialize as JSON line
        """
        if self._file is None:
            return

        try:
            # Convert datetime to ISO string for JSON serialization
            if record.get("timestamp") is not None:
                ts = record["timestamp"]
                if hasattr(ts, "isoformat"):
                    record["timestamp"] = ts.isoformat()

            line = json.dumps(record, default=str)
            self._file.write(line + "\n")
            self._file.flush()

            if self._should_rotate():
                self._rotate()

        except Exception:
            logger.debug(
                "Failed to write memory record to %s",
                self._log_path, exc_info=True,
            )

    def write_snapshot(self, snapshot: MemorySnapshot) -> None:
        """Write a MemorySnapshot as a single JSON line.

        Args:
            snapshot: The memory stats snapshot to log
        """
        record = asdict(snapshot)
        record["record_type"] = "memory_snapshot"
        self._write_record(record)

    def write_scaling_event(self, event: ScalingEvent) -> None:
        """Write a ScalingEvent as a single JSON line.

        Args:
            event: The scaling event to log
        """
        record = asdict(event)
        record["record_type"] = "scaling_event"
        # Convert PriorityTier IntEnum to string name for readability
        if record.get("priority") is not None and isinstance(
            record["priority"], PriorityTier
        ):
            record["priority"] = record["priority"].name
        self._write_record(record)

    def flush(self) -> None:
        """Flush the log file buffer."""
        if self._file is not None:
            try:
                self._file.flush()
            except Exception:
                pass

    def close(self) -> None:
        """Close the log file."""
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None


def resolve_memory_log_path(
    explicit_path: Optional[str] = None,
) -> str:
    """Resolve the memory log path from config, env, or default.

    Priority:
        1. explicit_path (from DaemonConfig or --memory-log-path CLI flag)
        2. INFUMA_MEMORY_LOG_PATH environment variable
        3. /tmp/infuma/memory_stats.jsonl

    Args:
        explicit_path: Path from config or CLI

    Returns:
        Resolved log file path
    """
    if explicit_path:
        return explicit_path
    env_path = os.environ.get("INFUMA_MEMORY_LOG_PATH")
    if env_path:
        return env_path
    return "/tmp/infuma/memory_stats.jsonl"
