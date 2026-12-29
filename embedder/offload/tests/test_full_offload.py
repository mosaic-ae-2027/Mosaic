"""Validate whole-embedder Model-D S1 offload (full offload/onload + replica).

Real (tiny) XLM-RoBERTa on CUDA:
  A. Full-offload numerics parity — encode with the whole embedder offloaded
     (all on CPU, fp32-upcast) vs fully resident (GPU fp16): cosine ~ 1.0.
  B. VRAM fully freed on offload (allocated ~ 0), fp16 storage invariant.
  C. Replica offload does NO D2H (microseconds) vs onload H2D (ms).
  D. Online toggle via control file: GPU->CPU->GPU, correct each way.
  E. patch_encoder on a stub faiss Encoder: input routed to CPU when offloaded,
     idempotent, fail-safe no-op on a bad model.

Run: PYTHONPATH=<worktree> .venv/bin/python embedder_offload/tests/test_full_offload.py
"""
import os, sys, time, types
import torch
import torch.nn.functional as F

FAIL = []
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond: FAIL.append(name)

def freest():
    b, bf = 0, -1
    for i in range(torch.cuda.device_count()):
        f, _ = torch.cuda.mem_get_info(i)
        if f > bf: b, bf = i, f
    return f"cuda:{b}"

def tiny(device):
    from transformers import XLMRobertaConfig, XLMRobertaModel
    cfg = XLMRobertaConfig(vocab_size=4000, hidden_size=64, num_hidden_layers=4,
                           num_attention_heads=4, intermediate_size=128,
                           max_position_embeddings=64)
    torch.manual_seed(0)
    return XLMRobertaModel(cfg).eval().to(device).half()

def inputs(device, b=1, s=16, vocab=4000):
    # Generate on CPU with an explicit generator, then move — so GPU and CPU
    # forwards see IDENTICAL tokens (device='cuda' vs 'cpu' randint draw from
    # different RNG streams even under the same global seed).
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, vocab, (b, s), generator=g)
    mask = torch.ones(b, s, dtype=torch.long)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}

def model_param_mib(model):
    return sum(p.numel()*p.element_size() for p in model.parameters())/(1024**2)

def mem_mib():
    torch.cuda.synchronize(); return torch.cuda.memory_allocated()/(1024**2)


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA required."); return 0
    dev = freest()
    print(f"Device: {dev} torch={torch.__version__}\n")
    from embedder.offload.residency import ResidencyController
    from embedder.offload import layer_patch

    print("A/B/C/D. Whole-embedder controller on tiny XLM-R")
    model = tiny(dev)
    inp_gpu = inputs(dev)
    with torch.inference_mode():
        base = model(**inp_gpu, return_dict=True).last_hidden_state.float().cpu()
    full_mem = mem_mib()

    ctrl = ResidencyController(model, dev, release_to_driver=True)
    layer_patch.install(model, ctrl)
    model_mib = model_param_mib(model)

    # --- C: offload no-D2H timing vs onload H2D ---
    t0 = time.perf_counter(); ctrl.offload(); off_ms = (time.perf_counter()-t0)*1000
    off_mem = mem_mib()
    t0 = time.perf_counter(); ctrl.onload(); on_ms = (time.perf_counter()-t0)*1000
    freed = full_mem - off_mem
    print(f"  model params={model_mib:.2f} MiB | offload {off_ms*1000:.0f} us "
          f"(VRAM {full_mem:.2f}->{off_mem:.2f}, freed {freed:.2f} MiB), onload {on_ms:.2f} ms")
    check("offload frees ~all model param VRAM", freed >= model_mib * 0.9,
          f"freed {freed:.2f} of {model_mib:.2f} MiB")
    check("offload is cheap (no D2H, <2ms)", off_ms < 2.0, f"{off_ms*1000:.0f} us")
    check("state GPU after onload", ctrl.state == "GPU")

    # --- B: fp16 storage invariant across a flip ---
    ctrl.offload()
    check("offloaded params on CPU", next(model.parameters()).device.type == "cpu")
    check("offloaded param dtype still fp16", next(model.parameters()).dtype == torch.float16)
    check("offloaded buffers on CPU too",
          all(b.device.type == "cpu" for _, b in model.named_buffers() if b is not None))

    # --- A: full-offload numerics parity (whole model on CPU, fp32 upcast) ---
    with torch.inference_mode():
        out_cpu = model(**inputs("cpu"), return_dict=True).last_hidden_state.float()
    cos = F.cosine_similarity(base.reshape(-1), out_cpu.reshape(-1), dim=0).item()
    check("full-offload numerics parity cos>0.99", cos > 0.99, f"cos={cos:.6f}")
    check("offloaded output on CPU", out_cpu.device.type == "cpu")

    # --- D: onload back, parity restored ---
    ctrl.onload()
    check("onloaded params on CUDA", next(model.parameters()).device.type == "cuda")
    with torch.inference_mode():
        out_gpu = model(**inp_gpu, return_dict=True).last_hidden_state.float().cpu()
    cos_r = F.cosine_similarity(base.reshape(-1), out_gpu.reshape(-1), dim=0).item()
    check("after onload matches baseline cos>0.999", cos_r > 0.999, f"cos={cos_r:.6f}")

    # ================= E: class patch + input routing =================
    print("\nE. patch_encoder + encode input routing")
    from embedder.offload import autopatch

    def pooling(pooler_out, lhs, mask, method):
        m = mask.unsqueeze(-1).to(lhs.dtype)
        return (lhs * m).sum(1) / m.sum(1).clamp(min=1e-9)

    class Encoder:
        def __init__(self, model, device):
            self.model = model; self.device = device
            self.pooling_method = "mean"; self.tp_size = 1
        @torch.inference_mode(mode=True)
        def encode(self, query_list, is_query=True):
            g = torch.Generator().manual_seed(42)  # deterministic: same ids each call
            ids = torch.randint(1, 4000, (len(query_list), 12), generator=g).to(self.device)
            mask = torch.ones(len(query_list), 12, dtype=torch.long).to(self.device)
            out = self.model(input_ids=ids, attention_mask=mask, return_dict=True)
            emb = pooling(None, out.last_hidden_state, mask, self.pooling_method)
            return F.normalize(emb, dim=-1).detach().cpu().float().numpy()

    mod = types.ModuleType("faiss.engine.encoder"); mod.Encoder = Encoder
    autopatch.patch_encoder(mod)
    check("Encoder patched", getattr(Encoder, autopatch._PATCH_SENTINEL, False))
    ib = Encoder.__init__; autopatch.patch_encoder(mod)
    check("idempotent", Encoder.__init__ is ib)

    good = tiny(dev)
    enc = Encoder(good, dev)
    check("controller attached", getattr(enc, "_eo_ctrl", None) is not None)

    # resident encode (default active=0)
    os.environ.pop("EMBEDDER_OFFLOAD_ACTIVE", None)
    e_res = enc.encode(["hello world"])
    check("resident: model stays on GPU", next(good.parameters()).device.type == "cuda")

    # activate whole-embedder offload -> encode routes to CPU, model on CPU
    os.environ["EMBEDDER_OFFLOAD_ACTIVE"] = "1"
    try:
        e_off = enc.encode(["hello world"])
    finally:
        os.environ.pop("EMBEDDER_OFFLOAD_ACTIVE", None)
    check("offloaded: model on CPU during encode", next(good.parameters()).device.type == "cpu")
    check("encode device restored to GPU string after call", enc.device.startswith("cuda"))
    import numpy as np
    cos_e = float(np.dot(e_res[0], e_off[0]))
    check("resident vs offloaded embeddings match cos>0.999", cos_e > 0.999, f"cos={cos_e:.6f}")

    # toggle back to resident
    e_res2 = enc.encode(["hello world"])
    check("toggled back: model on GPU", next(good.parameters()).device.type == "cuda")

    # fail-safe on incompatible model
    class Bad(torch.nn.Module):
        def __init__(self): super().__init__(); self.lin = torch.nn.Linear(4,4).half().to(dev)
    check("fail-safe no controller on bad model",
          getattr(Encoder(Bad(), dev), "_eo_ctrl", None) is None)

    # ================= F: onload-failure revert (OOM fail-safe) =================
    print("\nF. onload-failure reverts to a consistent all-CPU state")
    m3 = tiny(dev)
    ctrl3 = ResidencyController(m3, dev); layer_patch.install(m3, ctrl3)
    ctrl3.offload()  # start offloaded (state CPU, params partially... all on CPU)
    real_sync = torch.cuda.synchronize
    calls = {"n": 0}
    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated CUDA fault during onload")
        return real_sync(*a, **k)
    torch.cuda.synchronize = boom
    try:
        ctrl3.onload()  # params move to GPU, then synchronize faults -> must revert to CPU
    finally:
        torch.cuda.synchronize = real_sync
    check("failed onload -> state CPU", ctrl3.state == "CPU")
    check("failed onload -> all params on CPU (no mixed state)",
          all(p.device.type == "cpu" for p in m3.parameters()))
    check("failed onload -> all buffers on CPU",
          all(b.device.type == "cpu" for _, b in m3.named_buffers() if b is not None))
    with torch.inference_mode():
        o3 = m3(**inputs("cpu"), return_dict=True).last_hidden_state
    check("failed onload -> subsequent CPU forward works", torch.isfinite(o3).all().item())

    print()
    if FAIL: print(f"RESULT: FAIL ({len(FAIL)}): {FAIL}"); return 1
    print("RESULT: PASS (all checks)"); return 0


if __name__ == "__main__":
    sys.exit(main())
