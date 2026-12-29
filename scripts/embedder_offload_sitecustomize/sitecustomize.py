"""Bootstrap the embedder-offload patch at interpreter startup.

Placed on PYTHONPATH by the Faiss launch script. When EMBEDDER_OFFLOAD is
truthy, importing embedder_offload.autopatch arms a post-import hook that
patches faiss.engine.encoder.Encoder the moment the server imports it. When the
flag is unset this file does nothing, so behavior is byte-for-byte pristine.

NOTE: keep this dependency-light and side-effect-free unless the flag is on.
If another package also ships a sitecustomize, chain it: this module is
imported by name at startup, and Python imports only the FIRST sitecustomize
found on the path — so this directory must host the only sitecustomize, or the
entries must be merged.
"""

import os


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


if _enabled("EMBEDDER_OFFLOAD"):
    try:
        import embedder.offload.autopatch  # noqa: F401  (import-time arms the hook)
    except Exception:
        # A bootstrap failure must never prevent the server from starting.
        import logging

        logging.getLogger("embedder_offload").exception(
            "embedder_offload: bootstrap failed; continuing without offload."
        )

# Serving split (mode B): arm the remote-client patch when this process is the
# Faiss client. Mutually exclusive with EMBEDDER_OFFLOAD (that arms the
# server-role patch; this arms the client-role patch on the same Encoder class).
# embedder_client.autopatch.install() self-gates on FAISS_EMBEDDER_MODE=remote,
# so this is a no-op otherwise.
if os.getenv("FAISS_EMBEDDER_MODE", "").strip().lower() == "remote" and not _enabled("EMBEDDER_OFFLOAD"):
    try:
        import embedder.client.autopatch  # noqa: F401  (import-time arms the remote hook)
    except Exception:
        import logging

        logging.getLogger("embedder_client").exception(
            "embedder_client: bootstrap failed; continuing without remote patch."
        )
