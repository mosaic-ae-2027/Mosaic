"""
ServingStatsLogger — JSONL file writer for ServingSnapshot time-series data.

Writes one JSON object per line, enabling streaming consumption by:
  jq, pandas.read_json(lines=True), grep, tail -f, etc.

Features:
  - Append-only writes (~200 bytes each), low overhead
  - File rotation when max_file_bytes is exceeded
  - Configurable log path via DaemonConfig or INFUMA_SERVING_LOG_PATH env var
"""

import json
import logging
import os
from dataclasses import asdict
from typing import Optional

from ..types import ServingSnapshot

logger = logging.getLogger(__name__)


class ServingStatsLogger:
    """Append ServingSnapshot records to a JSONL file with rotation.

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
        """Rotate log files: .jsonl → .jsonl.1, .jsonl.1 → .jsonl.2, etc."""
        # Close current file
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass

        # Remove oldest rotation if it exists
        oldest = f"{self._log_path}.{self._max_rotations}"
        if os.path.exists(oldest):
            try:
                os.remove(oldest)
            except OSError:
                pass

        # Shift existing rotations: .N-1 → .N, ..., .1 → .2
        for i in range(self._max_rotations, 0, -1):
            src = f"{self._log_path}.{i}" if i > 0 else self._log_path
            dst = f"{self._log_path}.{i + 1}"
            if os.path.exists(src):
                try:
                    os.rename(src, dst)
                except OSError:
                    pass

        # Rename current log to .1
        if os.path.exists(self._log_path):
            try:
                os.rename(self._log_path, f"{self._log_path}.1")
            except OSError:
                pass

        # Open fresh file
        self._open()
        logger.info("Rotated serving stats log at %s", self._log_path)

    def write(self, snapshot: ServingSnapshot) -> None:
        """Write a ServingSnapshot as a single JSON line.

        Args:
            snapshot: The serving stats snapshot to log
        """
        if self._file is None:
            return

        try:
            record = asdict(snapshot)
            # Convert datetime to ISO string for JSON serialization
            if record.get("timestamp") is not None:
                record["timestamp"] = snapshot.timestamp.isoformat()
            line = json.dumps(record, default=str)
            self._file.write(line + "\n")
            self._file.flush()

            # Check rotation after write
            if self._should_rotate():
                self._rotate()

        except Exception:
            logger.debug(
                "Failed to write serving snapshot to %s",
                self._log_path, exc_info=True,
            )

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


def resolve_serving_log_path(
    explicit_path: Optional[str] = None,
) -> str:
    """Resolve the serving log path from config, env, or default.

    Priority:
        1. explicit_path (from DaemonConfig or --serving-log-path CLI flag)
        2. INFUMA_SERVING_LOG_PATH environment variable
        3. /tmp/infuma/serving_stats.jsonl

    Args:
        explicit_path: Path from config or CLI

    Returns:
        Resolved log file path
    """
    if explicit_path:
        return explicit_path
    env_path = os.environ.get("INFUMA_SERVING_LOG_PATH")
    if env_path:
        return env_path
    return "/tmp/infuma/serving_stats.jsonl"
