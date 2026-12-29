"""Phase 1 validation: embedder server over UDS on real e5.

Starts `python -m embedder.server --uds <sock>` as a subprocess, waits for
/ready, then:
  * /health returns the consistency contract (model/pooling/dtype/dim/normalize);
  * /embed vectors are BIT-IDENTICAL to a direct CoreEncoder.encode on real
    Search-R1 queries (same model/pooling/dtype -> the server plumbing
    round-trip must not perturb the vectors);
  * batch + empty-input behaviour.

Run:
  PYTHONPATH=<worktree> CUDA_VISIBLE_DEVICES=3 \
    /mnt/.../.venv/bin/python embedder_server/tests/test_phase1_server.py
"""
import json
import os
import subprocess
import sys
import time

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
        return ["What is the capital of France?", "founder of Amazing Stories magazine",
                "Peter Dale Scott mother's name", "date of death of Ferdinand de Lesseps"]
    d = json.load(open(QF)); out = []
    for s in d["sessions"]:
        for q in s.get("queries", []):
            qq = q.get("query") if isinstance(q, dict) else q
            if qq: out.append(qq)
    return out[:n]


def uds_client(sock):
    import httpx
    return httpx.Client(transport=httpx.HTTPTransport(uds=sock), base_url="http://embedder")


def main():
    import torch
    if not torch.cuda.is_available():
        print("SKIP: CUDA required.")
        return 0
    sock = "/tmp/embedder_phase1/embed.sock"
    os.makedirs(os.path.dirname(sock), exist_ok=True)

    print(f"Starting embedder server over UDS {sock} (e5 on cuda:0 == physical "
          f"{os.environ.get('CUDA_VISIBLE_DEVICES','?')})")
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env["EMBEDDER_MODEL_PATH"] = E5
    env["EMBEDDER_UDS"] = sock
    env["EMBEDDER_DEVICE"] = "cuda:0"
    proc = subprocess.Popen([sys.executable, "-m", "embedder.server"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        cli = uds_client(sock)
        # wait for /ready
        ready = False
        for _ in range(120):  # up to ~60s (model load)
            if proc.poll() is not None:
                print("server exited early"); return 1
            try:
                if cli.get("/ready", timeout=2).status_code == 200:
                    ready = True; break
            except Exception:
                pass
            time.sleep(0.5)
        check("server /ready within timeout", ready)
        if not ready:
            return 1

        # /health consistency contract
        h = cli.get("/health", timeout=5).json()
        print(f"  /health = {h}")
        check("health pooling=mean", h.get("pooling") == "mean")
        check("health dtype=fp16", h.get("dtype") == "fp16")
        check("health normalize=True", h.get("normalize") is True)
        check("health dim=1024", h.get("dim") == 1024, str(h.get("dim")))
        check("health model_path matches", h.get("model_path") == E5)

        # reference: direct CoreEncoder on the SAME model
        from embedder.server import CoreEncoder
        ref = CoreEncoder(E5, pooling_method="mean", max_length=512, use_fp16=True, device="cuda:0")

        qs = load_queries(40)
        # server /embed (batch)
        r = cli.post("/embed", json={"queries": qs, "is_query": True}, timeout=30).json()
        server_vecs = np.asarray(r["embeddings"], dtype=np.float32)
        check("server dim=1024", r["dim"] == 1024)
        check("server count==len(qs)", r["count"] == len(qs))
        check("server dtype=fp16", r["dtype"] == "fp16")

        ref_vecs = ref.encode(qs, is_query=True)
        # bit-identical (same model+code); allow float32 JSON round-trip epsilon
        max_abs = float(np.max(np.abs(server_vecs - ref_vecs))) if server_vecs.shape == ref_vecs.shape else 9.9
        cos = float(np.mean([np.dot(a, b) for a, b in zip(server_vecs, ref_vecs)]))
        check("server vs direct shape match", server_vecs.shape == ref_vecs.shape,
              f"{server_vecs.shape} vs {ref_vecs.shape}")
        check("server vs direct max|Δ| < 1e-5 (plumbing lossless)", max_abs < 1e-5, f"maxΔ={max_abs:.2e}")
        check("server vs direct cos > 0.99999", cos > 0.99999, f"cos={cos:.8f}")
        check("vectors are L2-normalized", np.allclose(np.linalg.norm(server_vecs, axis=1), 1.0, atol=1e-3))

        # single query + empty input
        one = cli.post("/embed", json={"queries": [qs[0]]}, timeout=10).json()
        check("single-query embed ok", one["count"] == 1 and one["dim"] == 1024)
        empty = cli.post("/embed", json={"queries": []}, timeout=10).json()
        check("empty input -> 0 vectors", empty["count"] == 0)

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
