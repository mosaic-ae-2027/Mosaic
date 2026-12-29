"""Version + advisory compatibility matrix for the embedder-offload patch.

The patch is a *runtime* monkey-patch of ``faiss.engine.encoder.Encoder`` and
never edits any library source. ``compat.py`` performs the actual *structural*
safety checks (model shape, dtype, not accelerate-dispatched); the versions
below are advisory — used only for the audit log so drift is visible.
"""

__version__ = "0.1.0"

# Environments this MVP was developed/validated against (advisory only).
KNOWN_GOOD = {
    "transformers": ["4.57.6"],
    "torch": ["2.5.1"],
    "accelerate": ["1.14.0"],  # not required by the mechanism; recorded for audit
}
