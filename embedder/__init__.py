"""embedder — unified embedder serving stack.

Subpackages:
  embedder.offload : in-process whole-unit Model-D fp16 offload + SHM/InfUMA
                     (runtime patch of faiss.engine.encoder.Encoder; server role)
  embedder.client  : Faiss-side remote UDS client + remote-role patch (mode B)
  embedder.server  : standalone FastAPI embedder server over UDS

See docs/embedder-serving-split.md.
"""

__version__ = "0.1.0"
