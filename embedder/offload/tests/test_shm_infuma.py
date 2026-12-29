"""End-to-end: embedder self-creates SHM, the InfUMA EmbedderConnector opens it
and drives residency via the byte budget; verify the flip, footprint feedback,
and serving-metrics roundtrip.

The two sides run in ONE process here (component side = patched Encoder look-alike
with a real tiny XLM-R; InfUMA side = EmbedderConnector opening the same
/dev/shm segments) — exactly the cross-process contract, minus the process
boundary.

Run: PYTHONPATH=<worktree> .venv/bin/python embedder_offload/tests/test_shm_infuma.py
"""
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

FAIL = []
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def freest():
    b, bf = 0, -1
    for i in range(torch.cuda.device_count()):
        f, _ = torch.cuda.mem_get_info(i)
        if f > bf:
            b, bf = i, f
    return f"cuda:{b}"


def tiny(device):
    from transformers import XLMRobertaConfig, XLMRobertaModel
    cfg = XLMRobertaConfig(vocab_size=4000, hidden_size=64, num_hidden_layers=4,
                           num_attention_heads=4, intermediate_size=128,
                           max_position_embeddings=64)
    torch.manual_seed(0)
    return XLMRobertaModel(cfg).eval().to(device).half()


def build_encoder(device):
    """A faiss.engine.encoder.Encoder look-alike, patched by autopatch."""
    from embedder.offload import autopatch

    def pooling(pooler_out, lhs, mask):
        m = mask.unsqueeze(-1).to(lhs.dtype)
        return (lhs * m).sum(1) / m.sum(1).clamp(min=1e-9)

    class Encoder:
        def __init__(self, model, device):
            self.model = model
            self.device = device
            self.pooling_method = "mean"
            self.tp_size = 1

        @torch.inference_mode(mode=True)
        def encode(self, query_list, is_query=True):
            g = torch.Generator().manual_seed(7)
            ids = torch.randint(1, 4000, (len(query_list), 12), generator=g).to(self.device)
            mask = torch.ones(len(query_list), 12, dtype=torch.long).to(self.device)
            out = self.model(input_ids=ids, attention_mask=mask, return_dict=True)
            emb = pooling(None, out.last_hidden_state, mask)
            return F.normalize(emb, dim=-1).detach().cpu().float().numpy()

    mod = types.ModuleType("faiss.engine.encoder")
    mod.Encoder = Encoder
    autopatch.patch_encoder(mod)
    return Encoder(tiny(device), device)


def wait_until(pred, timeout=3.0, interval=0.02):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(interval)
    return pred()


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA required.")
        return 0
    dev_str = freest()
    dev_id = int(dev_str.split(":")[1])
    print(f"Device: {dev_str} torch={torch.__version__}\n")

    # Configure the SHM plane BEFORE constructing the encoder.
    os.environ["EMBEDDER_OFFLOAD_SHM"] = "1"
    os.environ["EMBEDDER_OFFLOAD_SHM_DEVICE"] = str(dev_id)
    os.environ["EMBEDDER_OFFLOAD_SHM_POLL_MS"] = "15"
    os.environ["EMBEDDER_OFFLOAD_SHM_GRACE_MS"] = "0"   # eager immediately for the test
    os.environ.pop("EMBEDDER_OFFLOAD_ACTIVE", None)

    print("Component side: build patched encoder + self-created SHM")
    enc = build_encoder(dev_str)
    ctrl = getattr(enc, "_eo_ctrl", None)
    shmctl = getattr(enc, "_eo_shm", None)
    check("controller attached", ctrl is not None)
    check("SHM controller started", shmctl is not None)
    if shmctl is None:
        print("RESULT: FAIL (no SHM controller)")
        return 1

    R, O = shmctl._R, shmctl._O
    print(f"  measured R={R/1024/1024:.2f} MiB  O={O/1024/1024:.2f} MiB")
    check("R > O (resident larger than offloaded)", R > O)

    meminfo_path = f"/dev/shm/embedder_meminfo_{dev_id}"
    serving_path = f"/dev/shm/embedder_serving_info_{dev_id}"
    check("meminfo SHM created (40B)", os.path.exists(meminfo_path) and os.path.getsize(meminfo_path) == 40)
    check("serving SHM created (64B)", os.path.exists(serving_path) and os.path.getsize(serving_path) == 64)

    # Warm the model resident + generate serving traffic.
    for _ in range(5):
        enc.encode(["hello world"])
    check("resident after warmup", not ctrl.is_offloaded())

    print("\nInfUMA side: EmbedderConnector opens the same SHM")
    from infuma.types import (ComponentType, MemoryConfig, PriorityTier,
                              ShmIpcConfig, ShmStateLayout, MEM_INFO_FIELDS)
    from infuma.connectors import EmbedderConnector

    ipc = ShmIpcConfig(shm_prefix="/embedder_meminfo", device_ids=[dev_id],
                       state_shm_suffix="", state_shm_readonly=False,
                       state_layout=ShmStateLayout(mem_info_fields=MEM_INFO_FIELDS))
    mcfg = MemoryConfig(min_guarantee=O, max_limit=R,
                        priority_tier=PriorityTier.LOW, preemption_enabled=True)
    conn = EmbedderConnector("embedder", ComponentType.CUSTOM, mcfg, ipc)
    conn.initialize()
    check("connector initialized", conn.is_initialized)

    info = conn.get_memory_stats()
    check("connector reads budget=R", info.total_bytes == R, f"total={info.total_bytes}")
    check("connector reads used≈R (resident)", abs(info.used_bytes - R) < 1024*1024,
          f"used={info.used_bytes}")

    # ---- InfUMA shrinks the embedder to the offloaded floor ----
    print("\nInfUMA writes budget=O (shrink -> offload)")
    conn.set_memory_budget(O)
    check("component flips to OFFLOADED", wait_until(lambda: ctrl.is_offloaded()),
          f"state={ctrl.summary()}")
    # footprint feedback should drop to ~O
    check("connector sees used≈O after offload",
          wait_until(lambda: conn.get_memory_stats().used_bytes <= O + 1024*1024),
          f"used={conn.get_memory_stats().used_bytes}")
    snap = conn.get_budget_snapshot()
    check("budget snapshot desired=O", snap.desired_budget_bytes == O)

    # encode still works while offloaded (on CPU)
    e_off = enc.encode(["hello world"])
    check("encode works offloaded (finite)", bool(torch.isfinite(torch.from_numpy(e_off)).all()))
    check("model on CPU during offloaded encode", next(enc.model.parameters()).device.type == "cpu")

    # ---- InfUMA expands back to resident ----
    print("\nInfUMA writes budget=R (expand -> onload)")
    conn.set_memory_budget(R)
    check("component flips to RESIDENT", wait_until(lambda: not ctrl.is_offloaded()),
          f"state={ctrl.summary()}")
    check("connector sees used≈R after onload",
          wait_until(lambda: conn.get_memory_stats().used_bytes >= R - 1024*1024),
          f"used={conn.get_memory_stats().used_bytes}")

    # ---- serving metrics roundtrip ----
    print("\nServing metrics via ServingInfo SHM")
    for _ in range(3):
        enc.encode(["metrics probe"])
    wait_until(lambda: conn.get_serving_info().arrival_count > 0)
    si = conn.get_serving_info()
    check("serving arrival_count > 0", si.arrival_count > 0, f"arrival={si.arrival_count}")
    check("serving completion_count > 0", si.completion_count > 0, f"completion={si.completion_count}")
    check("serving last_update_ts_us > 0 (is_active)", si.is_active, f"ts={si.last_update_ts_us}")
    check("serving completion <= arrival", si.completion_count <= si.arrival_count)

    # ---- clean shutdown (join poll thread before teardown) ----
    print("\nShutdown")
    conn.shutdown()
    shmctl.stop()
    check("meminfo SHM unlinked on stop", not os.path.exists(meminfo_path))

    print()
    if FAIL:
        print(f"RESULT: FAIL ({len(FAIL)}): {FAIL}")
        return 1
    print("RESULT: PASS (all checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
