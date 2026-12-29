"""
Component connectors for InfUMA Manager.

Connectors provide a unified interface for different component types
(faiss, kvcached, custom) to interact with the Manager.
"""

from .base import ComponentConnector
from .faiss_connector import FaissConnector
from .kvcached_connector import KVCachedConnector
from .embedder_connector import EmbedderConnector

__all__ = [
    "ComponentConnector",
    "FaissConnector",
    "KVCachedConnector",
    "EmbedderConnector",
]
