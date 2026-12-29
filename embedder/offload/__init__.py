"""embedder_offload — runtime patch adding Model-D (CPU-when-offloaded) fp16
weight offload to the Faiss server's HF Encoder, without editing any library.

See README.md. Enable via EMBEDDER_OFFLOAD=1 + the sitecustomize bootstrap.
"""

from .version import __version__

__all__ = ["__version__"]
