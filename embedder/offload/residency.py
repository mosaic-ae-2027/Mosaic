"""Whole-embedder residency controller (Model D, strategy S1, full offload).

Default granularity is the WHOLE embedder: the entire model (embeddings + all
encoder layers + pooler) is either fully GPU-resident (fast fp16 GPU inference)
or fully offloaded to CPU (all VRAM freed, computes on CPU). Toggled as ONE
unit — no per-layer fractions, so there are zero per-forward GPU<->CPU crossings.

Two properties folded in:
  * Offload does NO D2H. Inference weights are static, so a persistent pinned
    CPU replica made once at load is always valid; offload just repoints each
    param/buffer at the replica and frees the GPU tensors (~microseconds).
    Only ONLOAD transfers (pinned H2D from the replica).
  * Strategy S1 ("keep fp16"): the CPU replica is fp16 (canonical storage). This
    host CPU has no vectorized fp16 GEMM, so when offloaded each encoder layer's
    forward transiently upcasts its weights into one shared fp32 scratch module
    (f16c convert) and computes in fp32; the model's stored/served dtype stays
    fp16. Non-GEMM ops (embedding lookup, LayerNorm) run fp16 on CPU natively.

Residency transitions happen strictly between forwards (the caller holds the
engine's _encoder_lock around encode). No prefetch (by design).
"""

import copy
import logging

import torch

logger = logging.getLogger("embedder_offload.residency")

GPU = "GPU"
CPU = "CPU"


class ResidencyController:
    def __init__(self, model, gpu_device, release_to_driver=True):
        self.model = model
        self.gpu = torch.device(gpu_device)
        self.state = GPU
        self.release_to_driver = release_to_driver

        self.layers = model.encoder.layer
        self.n_layers = len(self.layers)

        # Shared fp32 scratch (one encoder layer) for the S1 per-forward upcast.
        # Layers must be homogeneous with no per-layer buffers: the single shared
        # scratch would otherwise carry layer-0's buffers for every layer, and
        # load_into_scratch only copies parameters. e5's XLMRobertaLayer has none.
        n_layer_buffers = len(list(self.layers[0].buffers(recurse=True)))
        if n_layer_buffers != 0:
            raise ValueError(
                f"encoder layer has {n_layer_buffers} buffer(s); shared fp32 scratch unsafe"
            )
        scratch = copy.deepcopy(self.layers[0]).float().eval().to("cpu")
        for p in scratch.parameters():
            p.requires_grad_(False)
        self.scratch = scratch
        self._scratch_params = list(scratch.parameters())
        if len(list(self.layers[0].parameters())) != len(self._scratch_params):
            raise ValueError("scratch/layer parameter count mismatch")

        # Persistent CPU replica of the WHOLE model (valid forever: weights are
        # static). Params -> fp16 pinned (fast H2D onload); buffers -> as-is.
        self._param_replica = {}
        for name, p in model.named_parameters():
            self._param_replica[name] = p.detach().clone().to("cpu").pin_memory()
        self._buffer_replica = {}
        for name, b in model.named_buffers():
            if b is not None:
                self._buffer_replica[name] = b.detach().clone().to("cpu")

        nbytes = sum(t.numel() * t.element_size() for t in self._param_replica.values())
        logger.info(
            "embedder_offload: built CPU replica (%.0f MiB pinned params, %d buffers)",
            nbytes / (1024 ** 2), len(self._buffer_replica),
        )

    # ---- hot-path queries (used by the layer wrapper) ----
    def is_offloaded(self) -> bool:
        return self.state == CPU

    # ---- S1: stage one CPU layer's fp16 weights into the shared fp32 scratch ----
    def load_into_scratch(self, layer) -> None:
        for dst, src in zip(self._scratch_params, layer.parameters()):
            dst.copy_(src)  # fp16 -> fp32 (f16c)

    # ---- whole-model transitions (between forwards, under the encoder lock) ----
    def _repoint_to_cpu(self) -> None:
        """UNCONDITIONALLY put the whole model on the CPU replica (no D2H).

        Used by offload() and as the fail-safe revert after a partial onload, so
        the model is always in a consistent all-CPU state (never mixed GPU/CPU).
        """
        for name, p in self.model.named_parameters():
            p.data = self._param_replica[name]
        for name, b in self.model.named_buffers():
            if b is not None and name in self._buffer_replica:
                b.data = self._buffer_replica[name]
        self.state = CPU
        if self.release_to_driver:
            torch.cuda.empty_cache()  # return freed VRAM to the driver for other procs

    def offload(self) -> None:
        """Repoint all params/buffers at the CPU replica; free GPU tensors. No D2H."""
        if self.state == CPU:
            return
        self._repoint_to_cpu()
        logger.info("embedder_offload: offloaded whole embedder to CPU (VRAM freed)")

    def onload(self) -> None:
        """Repoint all params/buffers back to GPU (pinned H2D from replica).

        On ANY failure mid-migration (OOM or other CUDA fault), revert to a
        consistent all-CPU state — the params are partially moved and state is
        still CPU, so a plain offload() would be a no-op; _repoint_to_cpu()
        forces every param/buffer back to the replica. Never re-raise: keeping a
        mixed device state would crash the next encode (the fail-safe contract).
        """
        if self.state == GPU:
            return
        try:
            for name, p in self.model.named_parameters():
                p.data = self._param_replica[name].to(self.gpu, non_blocking=True)
            for name, b in self.model.named_buffers():
                if b is not None and name in self._buffer_replica:
                    b.data = self._buffer_replica[name].to(self.gpu, non_blocking=True)
            torch.cuda.synchronize()
            self.state = GPU
            logger.info("embedder_offload: onloaded whole embedder to GPU")
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            logger.warning(
                "embedder_offload: onload failed (%s); reverting to consistent CPU state.",
                exc,
            )
            self._repoint_to_cpu()  # unconditional; state was still CPU here

    def reconcile(self, want_offloaded: bool) -> None:
        if want_offloaded and self.state == GPU:
            self.offload()
        elif not want_offloaded and self.state == CPU:
            self.onload()

    def summary(self) -> str:
        return f"embedder {'CPU (offloaded)' if self.state == CPU else 'GPU (resident)'}"
