"""Standalone embedder serving component (Phase 1 of the embedder serving split).

Thin FastAPI shell around a self-contained CoreEncoder that reproduces the
in-process faiss Encoder byte-for-byte. See docs/embedder-serving-split.md.
"""

from .encoder_core import CoreEncoder
from .app import create_app

__all__ = ["CoreEncoder", "create_app"]
__version__ = "0.1.0"
