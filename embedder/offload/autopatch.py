"""Entry point: patch ``faiss.engine.encoder.Encoder`` at runtime.

Imported by the sitecustomize bootstrap when ``EMBEDDER_OFFLOAD`` is truthy.
Registers a post-import hook; when the encoder module loads, it wraps the
``Encoder`` class's ``__init__`` (to attach a ResidencyController + install the
Model-D S1 wrappers) and ``encode`` (to reconcile residency + pin CPU threads),
via ``setattr`` only. No library source is edited. Idempotent and fail-safe:
any mismatch downgrades to a no-op with a warning, never a crash.
"""

import atexit
import contextlib
import logging
import threading

from . import compat, control, feature_flags, layer_patch
from . import _import_hook
from .residency import ResidencyController
from .version import KNOWN_GOOD, __version__

logger = logging.getLogger("embedder_offload.autopatch")

TARGET_MODULE = "faiss.engine.encoder"
_PATCH_SENTINEL = "_embedder_offload_patched"


def _versions() -> str:
    out = {"embedder_offload": __version__}
    for mod in ("torch", "transformers", "accelerate"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "n/a"
    return ", ".join(f"{k}={v}" for k, v in out.items())


def _measure_footprints(ctrl, gpu):
    """Measure resident (R) and offloaded (O) GPU footprints in bytes.

    R = allocator bytes with the model resident; O = residual after a probe
    offload (whole model -> CPU replica). Restores residency afterward.
    """
    import torch
    torch.cuda.synchronize(gpu)
    R = torch.cuda.memory_allocated(gpu)
    was_offloaded = ctrl.is_offloaded()
    ctrl.offload()
    torch.cuda.synchronize(gpu)
    O = torch.cuda.memory_allocated(gpu)
    if not was_offloaded:
        ctrl.onload()  # restore to the state we found
    return int(R), int(O)


def _start_shm(encoder, ctrl, gpu):
    """Build + start the InfUMA SHM control plane. Fail-safe: returns None on error."""
    try:
        import time
        from .shm import EmbedderShm
        from .shm_control import EmbedderShmController

        R, O = _measure_footprints(ctrl, gpu)
        dev = int(
            getattr(encoder, "_eo_shm_device", feature_flags.shm_device())
        )
        shm = EmbedderShm(dev, resident_bytes=R, offloaded_bytes=O)
        shm.create()
        hyst = feature_flags.shm_hysteresis_mib() * 1024 * 1024
        controller = EmbedderShmController(
            ctrl, encoder._eo_lock, shm, R, O, time.monotonic,
            poll_interval_ms=feature_flags.shm_poll_interval_ms(),
            eager_grace_ms=feature_flags.shm_eager_grace_ms(),
            lock_timeout_ms=feature_flags.shm_lock_timeout_ms(),
            hysteresis_bytes=hyst,
        )
        controller.start()
        control.set_shm_controller(controller)
        atexit.register(controller.stop)  # join thread before interpreter teardown
        logger.info("embedder_offload: InfUMA SHM plane up (dev=%d R=%d O=%d)", dev, R, O)
        return controller
    except Exception:
        logger.exception("embedder_offload: SHM setup failed; offload still works via file/env.")
        return None


def _make_patched_init(orig_init):
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._eo_ctrl = None
        self._eo_lock = threading.Lock()
        self._eo_shm = None
        try:
            model = getattr(self, "model", None)
            if model is None or not compat.check(model):
                return
            gpu = getattr(self, "device", None) or next(model.parameters()).device
            ctrl = ResidencyController(model, gpu)
            layer_patch.install(model, ctrl)
            self._eo_ctrl = ctrl
            logger.info(
                "embedder_offload: enabled (whole-unit) on %s (%d layers, gpu=%s)",
                type(model).__name__, ctrl.n_layers, gpu,
            )
            if feature_flags.shm_enabled():
                self._eo_shm = _start_shm(self, ctrl, gpu)
        except Exception:
            # Never let offload setup break encoder construction.
            logger.exception("embedder_offload: setup failed; running without offload.")
            self._eo_ctrl = None

    return __init__


def _batch_size(args):
    return len(args[0]) if (args and isinstance(args[0], list)) else 1


def _make_patched_encode(orig_encode):
    def encode(self, *args, **kwargs):
        ctrl = getattr(self, "_eo_ctrl", None)
        if ctrl is None:
            return orig_encode(self, *args, **kwargs)

        import time
        import torch

        shm = getattr(self, "_eo_shm", None)
        lock = getattr(self, "_eo_lock", None)

        mb = feature_flags.max_batch()
        n = _batch_size(args)
        if mb and n > mb:
            logger.warning(
                "embedder_offload: batch=%d > %d; Model D is CPU-compute bound "
                "and degrades ~linearly with batch.", n, mb,
            )

        if shm is not None:
            # ServingInfo work units are logical items, matching the Faiss
            # request counter and AMS root mass.  Counting HTTP/encode batches
            # would make the global seconds objective depend on batching.
            shm.counters.on_arrival(n)
        t0 = time.perf_counter()

        # ONE continuous _eo_lock over reconcile + is_offloaded() decision + the
        # forward (both branches). A flip (poll thread) can only acquire the lock
        # when no forward holds it, so residency is stable for the whole forward.
        guard = lock if lock is not None else contextlib.nullcontext()
        with guard:
            try:
                # A multi-device server owns one independent SHM controller
                # per replica.  Consult the controller attached to this
                # encoder rather than the process-global compatibility slot.
                ctrl.reconcile(
                    shm.want_offload() if shm is not None else control.want_offload()
                )
            except Exception:
                logger.exception("embedder_offload: reconcile failed; continuing.")
            offloaded = ctrl.is_offloaded()
            if shm is not None:
                shm.note_committed(offloaded)

            if not offloaded:
                out = orig_encode(self, *args, **kwargs)
            else:
                # Whole embedder on CPU: route inputs to CPU + pin threads.
                prev_device = self.device
                prev_threads = torch.get_num_threads()
                try:
                    self.device = "cpu"
                    torch.set_num_threads(feature_flags.threads())
                    out = orig_encode(self, *args, **kwargs)
                finally:
                    self.device = prev_device  # unconditional restore
                    torch.set_num_threads(prev_threads)

        if shm is not None:
            shm.counters.on_completion(int((time.perf_counter() - t0) * 1e6), n)
        return out

    return encode


def attach(encoder) -> bool:
    """Wire whole-unit Model-D offload (+ SHM/InfUMA when enabled) onto an
    already-constructed encoder INSTANCE (e.g. the standalone embedder server's
    CoreEncoder), instead of patching the faiss Encoder class.

    Mirrors _make_patched_init + _make_patched_encode exactly, on the instance:
    attaches _eo_ctrl / _eo_lock / _eo_shm, installs the layer wrappers, starts
    the SHM controller if EMBEDDER_OFFLOAD_SHM is set, and wraps encode() with the
    same reconcile+lock+device-routing+serving-counters logic. Fail-safe: any
    error leaves the encoder working without offload. Returns True if attached.
    """
    import types

    if not hasattr(encoder, "_eo_lock"):
        encoder._eo_lock = threading.Lock()
    encoder._eo_ctrl = None
    encoder._eo_shm = None
    try:
        model = getattr(encoder, "model", None)
        if model is None or not compat.check(model):
            return False
        gpu = getattr(encoder, "device", None) or next(model.parameters()).device
        ctrl = ResidencyController(model, gpu)
        layer_patch.install(model, ctrl)
        encoder._eo_ctrl = ctrl
        logger.info("embedder_offload: attached (whole-unit) on %s (%d layers, gpu=%s)",
                    type(model).__name__, ctrl.n_layers, gpu)
        if feature_flags.shm_enabled():
            encoder._eo_shm = _start_shm(encoder, ctrl, gpu)
        bound_orig = encoder.encode  # capture original bound method (pre-wrap)
        patched = _make_patched_encode(lambda self, *a, **k: bound_orig(*a, **k))
        encoder.encode = types.MethodType(patched, encoder)
        return True
    except Exception:
        logger.exception("embedder_offload: attach failed; running without offload.")
        encoder._eo_ctrl = None
        return False



def patch_encoder(module) -> None:
    Encoder = getattr(module, "Encoder", None)
    if Encoder is None:
        logger.warning("embedder_offload: %s has no Encoder class.", TARGET_MODULE)
        return
    if getattr(Encoder, _PATCH_SENTINEL, False):
        return  # idempotent

    Encoder.__init__ = _make_patched_init(Encoder.__init__)
    Encoder.encode = _make_patched_encode(Encoder.encode)
    setattr(Encoder, _PATCH_SENTINEL, True)

    logger.info(
        "embedder_offload: patched %s.Encoder [%s] (known-good: %s)",
        TARGET_MODULE, _versions(), KNOWN_GOOD,
    )


def install() -> bool:
    """Register the patch if enabled. Returns True if a hook was armed."""
    if not feature_flags.enabled():
        logger.debug("embedder_offload: disabled (EMBEDDER_OFFLOAD not set).")
        return False
    _import_hook.register(TARGET_MODULE, patch_encoder)
    logger.info("embedder_offload: armed for %s", TARGET_MODULE)
    return True


# Import-time side effect: arming the hook is the whole point of importing this
# module from sitecustomize.
install()
