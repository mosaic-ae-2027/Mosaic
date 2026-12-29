"""Whole-embedder offload toggle source.

Model D is whole-unit: the plan is a single boolean — is the embedder offloaded
(all on CPU) or resident (all on GPU)? Precedence, highest first:
  1. SHM controller (InfUMA-driven, via the MemInfo byte budget) — set at runtime
     by set_shm_controller() when EMBEDDER_OFFLOAD_SHM is enabled.
  2. a re-read control FILE (0/1) — manual online toggle.
  3. the EMBEDDER_OFFLOAD_ACTIVE env flag — static default.
"""

import logging
import os

from . import feature_flags

logger = logging.getLogger("embedder_offload.control")

# Set by autopatch when the SHM controller is active (InfUMA integration).
_shm_controller = None


def set_shm_controller(controller) -> None:
    """Install (or clear with None) the InfUMA SHM controller as the top source."""
    global _shm_controller
    _shm_controller = controller


def _truthy_text(s: str) -> bool:
    return s.strip().lower() in {"1", "true", "yes", "on"}


def want_offload() -> bool:
    """Return True iff the whole embedder should be offloaded to CPU right now."""
    if _shm_controller is not None:
        return _shm_controller.want_offload()

    path = feature_flags.control_file()
    if path and os.path.isfile(path):
        try:
            with open(path, "r") as f:
                return _truthy_text(f.read())
        except OSError as exc:
            logger.warning("embedder_offload: control file unreadable (%s); using env", exc)
    return feature_flags.active()
