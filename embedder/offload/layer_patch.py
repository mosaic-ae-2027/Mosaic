"""Layer wrapper for whole-embedder Model D (strategy S1).

When the embedder is offloaded, the ENTIRE model runs on CPU (inputs are routed
to CPU by the encode wrapper), so there are no cross-device moves inside a
layer — the wrapper's only job is the S1 dtype upcast: run the encoder layer's
GEMMs in fp32 (via the shared scratch built from the layer's fp16 weights),
because this CPU has no fast fp16 GEMM. Non-GEMM ops (embedding lookup,
LayerNorm, pooler-tanh) run fp16 on CPU natively and are left alone.

When resident (GPU), the wrapper is a pass-through.

Only ``model.encoder.layer[*].forward`` instance methods are rebound — no
library class/source is modified.
"""

import logging

import torch

logger = logging.getLogger("embedder_offload.layer_patch")


def _to_fp32(x):
    """Upcast floating tensors to fp32 (dtype only, no device move); pass others."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (list, tuple)):
        return type(x)(_to_fp32(e) for e in x)
    if isinstance(x, dict):
        return {k: _to_fp32(v) for k, v in x.items()}
    return x


def _downcast_first(out):
    """Downcast the layer's hidden-state output (out[0]) back to fp16."""
    if isinstance(out, tuple):
        first = out[0]
        first = first.to(torch.float16) if torch.is_tensor(first) else first
        return (first,) + tuple(out[1:])
    if torch.is_tensor(out):
        return out.to(torch.float16)
    return out


def wrap_layer(layer, ctrl):
    orig_forward = layer.forward

    def forward(hidden_states, *args, **kwargs):
        if ctrl.is_offloaded():
            # Whole model is on CPU; upcast this layer's compute to fp32.
            ctrl.load_into_scratch(layer)  # fp16 -> shared fp32 scratch (f16c)
            h = hidden_states.float() if torch.is_tensor(hidden_states) else hidden_states
            fargs = tuple(_to_fp32(a) for a in args)
            fkwargs = {k: _to_fp32(v) for k, v in kwargs.items()}
            out = ctrl.scratch(h, *fargs, **fkwargs)
            return _downcast_first(out)  # back to fp16, stays on CPU
        return orig_forward(hidden_states, *args, **kwargs)

    layer.forward = forward


def install(model, ctrl):
    for layer in model.encoder.layer:
        wrap_layer(layer, ctrl)
    logger.info("embedder_offload: wrapped %d encoder layers (fp32 upcast when offloaded)",
                ctrl.n_layers)
