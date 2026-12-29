"""Remote-embedder client for the Faiss process (Phase 2 of the serving split).

When FAISS_EMBEDDER_MODE=remote, the faiss Encoder/STEncoder are patched into a
thin UDS client to the standalone embedder server (symmetric to embedder_offload
on the server side). See docs/embedder-serving-split.md.
"""

from .client import RemoteEmbedderClient, ConsistencyError, client_from_env

__all__ = ["RemoteEmbedderClient", "ConsistencyError", "client_from_env"]
__version__ = "0.1.0"
