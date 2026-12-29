"""Load the selected KVCached SGLang autopatch in worker processes."""

from __future__ import annotations

import importlib
import os


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


if _enabled("ENABLE_KVCACHED") or _enabled("KVCACHED_AUTOPATCH"):
    # SGLang uses child Python processes. They do not execute the top-level
    # launch wrapper, so patch SGLang during interpreter startup when this
    # sitecustomize module is present on PYTHONPATH.
    importlib.import_module("sglang")
    importlib.import_module("kvcached.integration.sglang.autopatch")
