"""Remote-role patch: when FAISS_EMBEDDER_MODE=remote, turn the in-Faiss
``faiss.engine.encoder.Encoder`` (and ``STEncoder``) into a thin UDS client that
delegates to the standalone embedder server. Loads NO model in the Faiss process.

Symmetric to embedder_offload's server-role patch: same import-hook seam, zero
faiss-source edits, idempotent, fail-safe. Armed from sitecustomize.

Faiss's engine builds the encoder positionally as
  Encoder(model_name, model_path, pooling_method, max_length, use_fp16, device, tp_size, devices)
  STEncoder(model_name, model_path, max_length, use_fp16, device)
so the patched __init__ extracts the index's expected embedding config from those
args and hands them to the client's consistency handshake.
"""

import logging
import os

# Reuse embedder_offload's dependency-free import hook.
from embedder.offload import _import_hook

from .client import RemoteEmbedderClient

logger = logging.getLogger("embedder_client.autopatch")

TARGET_MODULE = "faiss.engine.encoder"
_SENTINEL = "_embedder_remote_patched"


def _enabled() -> bool:
    return os.getenv("FAISS_EMBEDDER_MODE", "inproc").strip().lower() == "remote"


def _get(args, kwargs, idx, name, default=None):
    if name in kwargs:
        return kwargs[name]
    if idx is not None and len(args) > idx:
        return args[idx]
    return default


def _build_client_from_encoder_args(args, kwargs, *, has_pooling):
    url = os.getenv("FAISS_EMBEDDER_URL", "").strip()
    if not url:
        raise ValueError("FAISS_EMBEDDER_URL is required when FAISS_EMBEDDER_MODE=remote")
    timeout = float(os.getenv("EMBEDDER_CALL_TIMEOUT_S", "5"))
    verify = os.getenv("EMBEDDER_SKIP_HANDSHAKE", "0").strip().lower() not in {"1", "true", "yes", "on"}

    if has_pooling:  # Encoder(model_name, model_path, pooling_method, max_length, use_fp16, device, ...)
        model_path = _get(args, kwargs, 1, "model_path")
        pooling = _get(args, kwargs, 2, "pooling_method", "mean")
        use_fp16 = _get(args, kwargs, 4, "use_fp16", True)
        device = _get(args, kwargs, 5, "device", "cuda:0")
    else:            # STEncoder(model_name, model_path, max_length, use_fp16, device)
        model_path = _get(args, kwargs, 1, "model_path")
        pooling = None                      # ST pooling is implicit; server is authoritative
        use_fp16 = _get(args, kwargs, 3, "use_fp16", True)
        device = _get(args, kwargs, 4, "device", "cuda:0")

    return RemoteEmbedderClient(
        url, expected_model=model_path, expected_pooling=pooling,
        expected_fp16=bool(use_fp16), device=device,
        pooling_method=(pooling or "mean"), timeout_s=timeout, verify=verify,
    )


def _make_remote_init(has_pooling):
    def __init__(self, *args, **kwargs):
        client = _build_client_from_encoder_args(args, kwargs, has_pooling=has_pooling)
        # Encoder-shaped attributes the engine may read.
        self._remote = client
        self.device = client.device
        self.tp_size = 1
        self.pooling_method = client.pooling_method
        self.model = None
        self.model_name = _get(args, kwargs, 0, "model_name")
        self.model_path = _get(args, kwargs, 1, "model_path")
        logger.info("embedder_client: %s in REMOTE mode -> %s",
                    type(self).__name__, os.getenv("FAISS_EMBEDDER_URL"))

    return __init__


def _make_remote_encode(orig_encode):
    def encode(self, query_list, *args, **kwargs):
        remote = getattr(self, "_remote", None)
        if remote is None:  # not remote-constructed (shouldn't happen); fall back
            return orig_encode(self, query_list, *args, **kwargs)
        is_query = kwargs.get("is_query", args[0] if args else True)
        return remote.encode(
            query_list,
            is_query=is_query,
            root_ids=kwargs.get("ams_root_ids"),
            call_ids=kwargs.get("ams_call_ids"),
        )

    return encode


def _patch_class(module, name, has_pooling):
    cls = getattr(module, name, None)
    if cls is None or getattr(cls, _SENTINEL, False):
        return
    cls.__init__ = _make_remote_init(has_pooling)
    cls.encode = _make_remote_encode(cls.encode)
    setattr(cls, _SENTINEL, True)
    logger.info("embedder_client: patched %s.%s -> remote client", TARGET_MODULE, name)


def patch_encoder_module(module) -> None:
    _patch_class(module, "Encoder", has_pooling=True)
    _patch_class(module, "STEncoder", has_pooling=False)


def install() -> bool:
    if not _enabled():
        logger.debug("embedder_client: disabled (FAISS_EMBEDDER_MODE != remote)")
        return False
    _import_hook.register(TARGET_MODULE, patch_encoder_module)
    logger.info("embedder_client: armed remote patch for %s", TARGET_MODULE)
    return True


install()
