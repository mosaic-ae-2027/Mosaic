"""Phase 4 validation: InfUMA drives the standalone embedder server's residency
over SHM, CROSS-PROCESS, on real e5.

  * embedder server subprocess loads real e5 with EMBEDDER_OFFLOAD_SHM=1 -> it
    attaches Model-D offload + self-creates /dev/shm/embedder_meminfo_{dev} +
    embedder_serving_info_{dev} and runs the poll thread;
  * this (InfUMA-side) process opens those segments via EmbedderConnector;
  * set_memory_budget(O) -> server offloads -> real GPU VRAM freed (nvidia-smi),
    /embed still works (CPU), used_size feedback -> O;
  * set_memory_budget(R) -> server onloads -> VRAM restored;
  * /embed vectors stay correct (parity vs resident baseline) throughout;
  * serving metrics roundtrip via ServingInfo SHM.

Run:
  PYTHONPATH=<worktree>:<worktree>/infuma CUDA_VISIBLE_DEVICES=3 \
    /mnt/.../.venv/bin/python embedder_server/tests/test_phase4_infuma.py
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


def nvidia_used_mib(real_idx):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
         "-i", str(real_idx)]).decode().strip()
    return int(out.splitlines()[0])


def load_queries(n):
    if not os.path.exists(QF):
        return ["capital of France", "founder of Amazing Stories", "Reinhard Hauff birth date"]
    d = json.load(open(QF)); out = []
    for s in d["sessions"]:
        for q in s.get("queries", []):
            qq = q.get("query") if isinstance(q, dict) else q
            if qq: out.append(qq)
    return out[:n]


def uds(sock, timeout=30):
    import httpx
    return httpx.Client(transport=httpx.HTTPTransport(uds=sock), base_url="http://e", timeout=timeout)


def embed(cli, qs):
    r = cli.post("/embed", json={"queries": qs, "is_query": True}).json()
    return np.asarray(r["embeddings"], dtype=np.float32)


def wait_until(pred, timeout=10.0, interval=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if pred(): return True
        time.sleep(interval)
    return pred()


def main():
    import torch
    if not torch.cuda.is_available():
        print("SKIP: CUDA required.")
        return 0
    real_idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    sock = "/tmp/embedder_phase4/embed.sock"
    os.makedirs(os.path.dirname(sock), exist_ok=True)
    print(f"Phase 4: real e5 embedder server + InfUMA over SHM (physical GPU {real_idx})")

    base_used = nvidia_used_mib(real_idx)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + os.path.join(REPO, "infuma") + os.pathsep + env.get("PYTHONPATH", "")
    env["EMBEDDER_MODEL_PATH"] = E5
    env["EMBEDDER_UDS"] = sock
    env["EMBEDDER_DEVICE"] = "cuda:0"
    env["EMBEDDER_OFFLOAD_SHM"] = "1"
    env["EMBEDDER_OFFLOAD_SHM_DEVICE"] = str(real_idx)
    env["EMBEDDER_OFFLOAD_SHM_POLL_MS"] = "20"
    env["EMBEDDER_OFFLOAD_SHM_GRACE_MS"] = "0"
    proc = subprocess.Popen([sys.executable, "-m", "embedder.server"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    meminfo = f"/dev/shm/embedder_meminfo_{real_idx}"
    try:
        cli = uds(sock)
        ready = False
        for _ in range(160):
            if proc.poll() is not None:
                print("server exited early"); return 1
            try:
                if cli.get("/ready", timeout=2).status_code == 200:
                    ready = True; break
            except Exception:
                pass
            time.sleep(0.5)
        check("server ready", ready)
        if not ready:
            return 1
        check("server self-created MemInfo SHM", os.path.exists(meminfo))

        qs = load_queries(30)
        base_emb = embed(cli, qs)          # resident baseline
        resident_used = nvidia_used_mib(real_idx)
        print(f"  VRAM: base={base_used} resident={resident_used} MiB")

        # InfUMA side opens the SAME SHM.
        from infuma.types import (ComponentType, MemoryConfig, PriorityTier,
                                  ShmIpcConfig, ShmStateLayout, MEM_INFO_FIELDS)
        from infuma.connectors import EmbedderConnector
        ipc = ShmIpcConfig(shm_prefix="/embedder_meminfo", device_ids=[real_idx],
                           state_shm_suffix="", state_shm_readonly=False,
                           state_layout=ShmStateLayout(mem_info_fields=MEM_INFO_FIELDS))
        mi = None
        conn = None
        for _ in range(40):
            try:
                mi0 = None
                conn = EmbedderConnector("embedder", ComponentType.CUSTOM,
                    MemoryConfig(min_guarantee=1, max_limit=2*1024**3, priority_tier=PriorityTier.LOW), ipc)
                conn.initialize(); mi = conn.get_memory_stats(); break
            except Exception:
                time.sleep(0.25)
        check("InfUMA connector opened server SHM", conn is not None and mi is not None)
        if conn is None:
            return 1
        R = int(mi.total_bytes)
        check("connector reads budget=R (~1GiB)", 900*1024**2 < R < 1300*1024**2, f"R={R/1024/1024:.0f} MiB")
        O = max(1, R // 200)  # any budget < R triggers offload

        # ---- InfUMA shrink -> offload ----
        print("[InfUMA] set_memory_budget(O) -> offload")
        conn.set_memory_budget(O)
        # server /health reflects offloaded
        offloaded = wait_until(lambda: cli.get("/health", timeout=3).json().get("offloaded") is True, timeout=8)
        check("server reports offloaded", offloaded)
        time.sleep(0.4)
        off_used = nvidia_used_mib(real_idx)
        freed = resident_used - off_used
        print(f"  VRAM offloaded={off_used} MiB (freed {freed} MiB)")
        check("real GPU VRAM freed ~1 GiB", freed > 900, f"freed {freed} MiB")
        check("connector used<=O after offload",
              wait_until(lambda: conn.get_memory_stats().used_bytes <= O + 4*1024*1024, timeout=8),
              f"used={conn.get_memory_stats().used_bytes/1024/1024:.1f} MiB")

        # /embed still works while offloaded (on CPU) + parity
        off_emb = embed(cli, qs)
        cos = float(np.mean([np.dot(a, b) for a, b in zip(base_emb, off_emb)]))
        check("/embed works offloaded & parity cos>0.999", cos > 0.999, f"cos={cos:.6f}")
        check("server health offloaded=True during encode",
              cli.get("/health").json().get("offloaded") is True)

        # ---- InfUMA expand -> onload ----
        print("[InfUMA] set_memory_budget(R) -> onload")
        conn.set_memory_budget(R)
        onl = wait_until(lambda: cli.get("/health", timeout=3).json().get("offloaded") is False, timeout=15)
        check("server reports resident again", onl)
        time.sleep(0.3)
        re_used = nvidia_used_mib(real_idx)
        check("VRAM restored after onload", re_used - off_used > 900, f"regained {re_used-off_used} MiB")

        # serving metrics roundtrip
        for _ in range(3): embed(cli, ["metrics probe"])
        wait_until(lambda: conn.get_serving_info().arrival_count > 0, timeout=5)
        si = conn.get_serving_info()
        print(f"  serving: arrival={si.arrival_count} completion={si.completion_count} "
              f"last_latency={si.last_batch_latency_us}us")
        check("serving metrics roundtrip (arrival>0 & active)", si.arrival_count > 0 and si.is_active)

        conn.shutdown()
        cli.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        for p in (sock, meminfo, f"/dev/shm/embedder_serving_info_{real_idx}"):
            try:
                os.unlink(p)
            except OSError:
                pass

    print()
    print("RESULT: " + ("PASS (all checks)" if not FAIL else f"FAIL {FAIL}"))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
