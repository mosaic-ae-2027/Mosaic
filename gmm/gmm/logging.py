"""
Centralized logging configuration for GMM.

Format matches Faiss server convention (_setup_faiss_logging in
faiss/faiss/python/server/main.py): timestamp + bold level + logger name.
"""

import logging
import sys


def setup_gmm_logging(level: str = "INFO") -> None:
    """Configure the ``gmm`` root logger.

    All child loggers (gmm.connectors.*, gmm.ipc.*, ...) inherit the
    handler and level so that ``logging.getLogger(__name__)`` in any gmm
    module produces formatted, colored output without per-module setup.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Raises:
        ValueError: If *level* is not a recognised logging level name.
    """
    log_level = getattr(logging, level.upper(), None)
    if log_level is None:
        raise ValueError(f"Unknown log level: {level!r}")

    gmm_logger = logging.getLogger("gmm")
    gmm_logger.setLevel(log_level)

    if not gmm_logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(log_level)
        console.setFormatter(
            logging.Formatter(
                "%(asctime)s \033[1m%(levelname)s\033[0m [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        gmm_logger.addHandler(console)

    gmm_logger.propagate = False
