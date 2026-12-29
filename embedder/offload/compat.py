"""Fail-safe structural compatibility checks.

The offload mechanism only depends on torch + a BERT/RoBERTa-family module tree
(``model.encoder.layer`` = a homogeneous ModuleList). If anything about the
loaded model or environment does not match expectations, ``check`` returns
False and the caller installs NOTHING — the server keeps serving, fully on GPU,
exactly as if the patch were absent. We never raise into the serving path.
"""

import logging

logger = logging.getLogger("embedder_offload.compat")


def _find_layers(model):
    """Return the transformer-layer ModuleList (model.encoder.layer) or None."""
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return None
    layers = getattr(encoder, "layer", None)
    if layers is None:
        return None
    try:
        n = len(layers)
    except TypeError:
        return None
    return layers if n > 0 else None


def check(model) -> bool:
    """True iff this model is safe to offload with the Model-D S1 mechanism."""
    try:
        # 1. Not managed by accelerate (single-GPU, hookless path only).
        if hasattr(model, "hf_device_map"):
            logger.warning(
                "embedder_offload: model is accelerate-dispatched (hf_device_map); "
                "offload disabled (Model D targets the single-GPU path only)."
            )
            return False

        # 2. Has a homogeneous encoder.layer ModuleList.
        layers = _find_layers(model)
        if layers is None:
            logger.warning(
                "embedder_offload: model has no encoder.layer ModuleList "
                "(type=%s); offload disabled.", type(model).__name__
            )
            return False

        first_type = type(layers[0])
        if any(type(l) is not first_type for l in layers):
            logger.warning(
                "embedder_offload: encoder.layer is not homogeneous; offload disabled."
            )
            return False

        # 3. Layers must be on a CUDA device (Model D flips CUDA<->CPU).
        try:
            p0 = next(layers[0].parameters())
        except StopIteration:
            logger.warning("embedder_offload: layer has no parameters; offload disabled.")
            return False
        if p0.device.type != "cuda":
            logger.warning(
                "embedder_offload: layers are on %s, expected cuda; offload disabled.",
                p0.device,
            )
            return False

        # 4. fp16 storage is the whole point ("keep fp16"). Warn (don't block)
        #    if the model was served in another dtype — the scratch matches the
        #    canonical dtype either way, but the fp16 contract only holds here.
        if p0.dtype != __import__("torch").float16:
            logger.warning(
                "embedder_offload: layer dtype is %s, not float16; the fp16 "
                "storage contract does not apply (offload still functional).",
                p0.dtype,
            )

        return True
    except Exception:  # never break the serving path on an unexpected shape
        logger.exception("embedder_offload: compat.check raised; offload disabled.")
        return False
