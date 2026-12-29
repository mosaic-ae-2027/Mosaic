"""
Centralized logging configuration for InfUMA.

Format matches Faiss server convention (_setup_faiss_logging in
faiss/faiss/python/server/main.py): timestamp + bold level + logger name.
"""

import logging
import sys


def setup_infuma_logging(level: str = "INFO") -> None:
    """Configure the ``infuma`` root logger.

    All child loggers (infuma.connectors.*, infuma.ipc.*, ...) inherit the
    handler and level so that ``logging.getLogger(__name__)`` in any infuma
    module produces formatted, colored output without per-module setup.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Raises:
        ValueError: If *level* is not a recognised logging level name.
    """
    log_level = getattr(logging, level.upper(), None)
    if log_level is None:
        raise ValueError(f"Unknown log level: {level!r}")

    infuma_logger = logging.getLogger("infuma")
    infuma_logger.setLevel(log_level)

    if not infuma_logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(log_level)
        console.setFormatter(
            logging.Formatter(
                "%(asctime)s \033[1m%(levelname)s\033[0m [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        infuma_logger.addHandler(console)

    infuma_logger.propagate = False
