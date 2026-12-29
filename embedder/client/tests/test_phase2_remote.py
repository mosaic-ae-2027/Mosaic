"""Phase 2 validation: Faiss-side remote-role Encoder patch on real e5.

Starts the real embedder server over UDS, then exercises the remote patch:
  * a faiss.engine.encoder look-alike module with Encoder/STEncoder classes is
    patched by embedder_client.autopatch.patch_encoder_module;
  * building the patched Encoder loads NO model and passes the consistency
    handshake against the live server;
  * patched Encoder.encode(queries) returns np.float32 [N,dim], L2-normalized,
    BIT-IDENTICAL to a direct CoreEncoder.encode;
  * a mismatched expected pooling/dtype is REJECTED by the handshake;
  * empty input + retrieval-shape contract.

Run:
  PYTHONPATH=<worktree> CUDA_VISIBLE_DEVICES=3 \
    /mnt/.../.venv/bin/python embedder_client/tests/test_phase2_remote.py
"""
import json
import os
import subprocess
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E5 = os.environ.get("EMBEDDER_MODEL_PATH", "/opt/mosaic-ae/models/multilingual-e5-large")
QF = "/tmp/mosaic_ae_test_queries.json"

FAIL = []
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def load_queries(n):
    if not os.path.exists(QF):
        return ["capital of France", "founder of Amazing Stories magazine",
                "Reinhard Hauff birth date", "Otto I Count of Guelders wife"]
    d = json.load(open(QF)); out = []
    for s in d["sessions"]:
        for q in s.get("queries", []):
            qq = q.get("query") if isinstance(q, dict) else q
            if qq: out.append(qq)
    return out[:n]


def wait_ready(sock, proc, timeout_s=70):
    import httpx
    cli = httpx.Client(transport=httpx.HTTPTransport(uds=sock), base_url="http://e")
    end = time.time() + timeout_s
    while time.time() < end:
        if proc.poll() is not None:
            return None
        try:
            if cli.get("/ready", timeout=2).status_code == 200:
                return cli
        except Exception:
            pass
        time.sleep(0.5)
    return None


def make_faiss_encoder_module():
    """A stand-in for faiss.engine.encoder with the real construction signatures."""
    class Encoder:
        def __init__(self, model_name, model_path, pooling_method, max_length,
                     use_fp16, device="cuda:0", tp_size=1, devices=None):
            # real path would load a model here; the remote patch replaces this.
            raise AssertionError("original Encoder.__init__ must not run in remote mode")

        def encode(self, query_list, is_query=True, profile=False):
            raise AssertionError("original Encoder.encode must not run in remote mode")

    class STEncoder:
        def __init__(self, model_name, model_path, max_length, use_fp16, device="cuda:0"):
            raise AssertionError("original STEncoder.__init__ must not run in remote mode")

        def encode(self, query_list, batch_size=64, is_query=True):
            raise AssertionError("original STEncoder.encode must not run in remote mode")

    mod = types.ModuleType("faiss.engine.encoder")
    mod.Encoder = Encoder
    mod.STEncoder = STEncoder
    return mod


def main():
    import torch
    if not torch.cuda.is_available():
        print("SKIP: CUDA required.")
        return 0
    sock = "/tmp/embedder_phase2/embed.sock"
    os.makedirs(os.path.dirname(sock), exist_ok=True)

    print(f"Start embedder server over UDS {sock} (physical GPU "
          f"{os.environ.get('CUDA_VISIBLE_DEVICES','?')})")
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env["EMBEDDER_MODEL_PATH"] = E5
    env["EMBEDDER_UDS"] = sock
    env["EMBEDDER_DEVICE"] = "cuda:0"
    proc = subprocess.Popen([sys.executable, "-m", "embedder.server"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        cli = wait_ready(sock, proc)
        check("server ready", cli is not None)
        if cli is None:
            return 1

        # Arm the remote patch pointing at this server.
        os.environ["FAISS_EMBEDDER_MODE"] = "remote"
        os.environ["FAISS_EMBEDDER_URL"] = f"unix:{sock}"
        from embedder.client import autopatch as client_patch

        mod = make_faiss_encoder_module()
        client_patch.patch_encoder_module(mod)
        check("Encoder patched", getattr(mod.Encoder, client_patch._SENTINEL, False))
        check("STEncoder patched", getattr(mod.STEncoder, client_patch._SENTINEL, False))

        # Build the patched Encoder exactly as faiss engine.py does (positional),
        # with config matching the server -> handshake must PASS, no model loaded.
        enc = mod.Encoder("e5", E5, "mean", 512, True, "cuda:0", 1, None)
        check("remote Encoder built (no model)", enc.model is None and enc._remote is not None)

        # Parity vs direct CoreEncoder.
        from embedder.server import CoreEncoder
        ref = CoreEncoder(E5, pooling_method="mean", max_length=512, use_fp16=True, device="cuda:0")
        qs = load_queries(40)
        remote_vecs = enc.encode(qs, is_query=True)
        ref_vecs = ref.encode(qs, is_query=True)
        check("remote returns np.float32", remote_vecs.dtype == np.float32)
        check("remote shape [N,1024]", remote_vecs.shape == (len(qs), 1024), str(remote_vecs.shape))
        max_abs = float(np.max(np.abs(remote_vecs - ref_vecs))) if remote_vecs.shape == ref_vecs.shape else 9.9
        check("remote vs direct bit-identical (max|Δ|<1e-5)", max_abs < 1e-5, f"maxΔ={max_abs:.2e}")
        check("remote vectors L2-normalized",
              np.allclose(np.linalg.norm(remote_vecs, axis=1), 1.0, atol=1e-3))

        # Empty input contract.
        empty = enc.encode([])
        check("empty input -> (0,*) array", empty.shape[0] == 0)

        # Handshake REJECTS a mismatched pooling.
        from embedder.client.client import RemoteEmbedderClient, ConsistencyError
        rejected = False
        try:
            RemoteEmbedderClient(f"unix:{sock}", expected_pooling="cls",
                                 expected_fp16=True, timeout_s=5)
        except ConsistencyError as e:
            rejected = True
            print(f"  (expected) handshake rejected mismatch: {e}")
        check("handshake rejects wrong pooling (cls vs mean)", rejected)

        # Handshake REJECTS a mismatched dtype.
        rejected2 = False
        try:
            RemoteEmbedderClient(f"unix:{sock}", expected_pooling="mean",
                                 expected_fp16=False, timeout_s=5)  # server is fp16
        except ConsistencyError:
            rejected2 = True
        check("handshake rejects wrong dtype (fp32 vs fp16)", rejected2)

        enc._remote.close()
        cli.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            os.unlink(sock)
        except OSError:
            pass

    print()
    print("RESULT: " + ("PASS (all checks)" if not FAIL else f"FAIL {FAIL}"))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
