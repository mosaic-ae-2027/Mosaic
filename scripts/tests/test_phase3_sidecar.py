"""Phase 3 validation: sidecar supervisor lifecycle correctness.

Uses the REAL embedder server as the embedder, and a stub downstream that
connects via the remote client (proving the supervisor-wired end-to-end path),
then exercises:

  S1 success:   downstream encodes then exits 0 -> supervisor exits 0, embedder
                torn down, socket cleaned; ordering (downstream only ran after
                /ready) is proven by the encode succeeding.
  S2 SIGTERM:   long-running downstream -> SIGTERM the supervisor -> both children
                die, socket cleaned.
  S3 SIGKILL:   SIGKILL the supervisor (no teardown chance) -> PR_SET_PDEATHSIG
                makes both children die anyway.

Run:
  PYTHONPATH=<worktree> CUDA_VISIBLE_DEVICES=3 \
    /mnt/.../.venv/bin/python scripts/tests/test_phase3_sidecar.py
"""
import os
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E5 = os.environ.get("EMBEDDER_MODEL_PATH", "/opt/mosaic-ae/models/multilingual-e5-large")
PY = sys.executable

FAIL = []
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def pgrep(pattern):
    r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def write_stub(path, runid):
    src = f'''
import os, sys, time
from embedder.client import RemoteEmbedderClient
url = os.environ["FAISS_EMBEDDER_URL"]
c = RemoteEmbedderClient(url, expected_pooling="mean", expected_fp16=True, timeout_s=15)
v = c.encode(["hello", "world", "foo bar"])
assert v.shape == (3, 1024), v.shape
open(os.environ["DOWN_MARKER"], "w").write("encoded_ok")
if os.environ.get("DOWN_MODE", "exit") == "exit":
    sys.exit(0)
while True:
    time.sleep(1)
'''
    open(path, "w").write(src)


def run_scenario(runid, down_mode):
    base = f"/tmp/eo_sc_{runid}"
    os.makedirs(base, exist_ok=True)
    sock = f"{base}/embed.sock"
    stub = f"{base}/downstream_stub.py"
    marker = f"{base}/marker"
    write_stub(stub, runid)

    emb_cmd = f"{PY} -m embedder.server --uds {sock} --model {E5} --device cuda:0"
    down_cmd = f"{PY} {stub} {runid}"      # runid in argv -> pgrep-able
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env["DOWN_MARKER"] = marker
    env["DOWN_MODE"] = down_mode

    sup = subprocess.Popen(
        [PY, f"{REPO}/scripts/faiss_sidecar_supervisor.py",
         "--embedder-cmd", emb_cmd, "--downstream-cmd", down_cmd,
         "--embedder-url", f"unix:{sock}", "--ready-timeout", "90"],
        env=env,
    )
    return sup, sock, marker, stub


def wait_marker(marker, proc, timeout=100):
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(marker):
            return True
        if proc.poll() is not None:
            return os.path.exists(marker)
        time.sleep(0.3)
    return os.path.exists(marker)


def cleanup_dir(runid):
    subprocess.run(["rm", "-rf", f"/tmp/eo_sc_{runid}"])


def main():
    import torch
    if not torch.cuda.is_available():
        print("SKIP: CUDA required.")
        return 0

    # ---------- S1: success path ----------
    print("S1: downstream encodes then exits 0 -> supervisor exits 0, clean teardown")
    rid = "s1"
    sup, sock, marker, stub = run_scenario(rid, "exit")
    try:
        code = sup.wait(timeout=140)
    except subprocess.TimeoutExpired:
        sup.kill(); code = -1
    check("S1 downstream connected+encoded (marker)", os.path.exists(marker))
    check("S1 supervisor exited 0 (downstream success)", code == 0, f"code={code}")
    time.sleep(1.5)
    check("S1 embedder torn down", not pgrep(sock))
    check("S1 downstream gone", not pgrep(rid))
    check("S1 socket cleaned", not os.path.exists(sock))
    cleanup_dir(rid)

    # ---------- S2: SIGTERM teardown ----------
    print("\nS2: long downstream -> SIGTERM supervisor -> both die, socket cleaned")
    rid = "s2"
    sup, sock, marker, stub = run_scenario(rid, "sleep")
    ok = wait_marker(marker, sup)
    check("S2 both up (downstream encoded)", ok and bool(pgrep(sock)) and bool(pgrep(rid)))
    sup.send_signal(signal.SIGTERM)
    try:
        sup.wait(timeout=30)
    except subprocess.TimeoutExpired:
        sup.kill()
    time.sleep(2.0)
    check("S2 supervisor exited", sup.poll() is not None)
    check("S2 embedder terminated", not pgrep(sock))
    check("S2 downstream terminated", not pgrep(rid))
    check("S2 socket cleaned", not os.path.exists(sock))
    cleanup_dir(rid)

    # ---------- S3: SIGKILL supervisor -> PDEATHSIG kills children ----------
    print("\nS3: SIGKILL supervisor (no teardown) -> PDEATHSIG kills both children")
    rid = "s3"
    sup, sock, marker, stub = run_scenario(rid, "sleep")
    ok = wait_marker(marker, sup)
    check("S3 both up", ok and bool(pgrep(sock)) and bool(pgrep(rid)))
    os.kill(sup.pid, signal.SIGKILL)   # no chance to run teardown handler
    # PDEATHSIG should reap children shortly after the parent dies.
    end = time.time() + 8
    while time.time() < end and (pgrep(sock) or pgrep(rid)):
        time.sleep(0.3)
    check("S3 embedder died via PDEATHSIG", not pgrep(sock))
    check("S3 downstream died via PDEATHSIG", not pgrep(rid))
    # socket may remain (no teardown ran on SIGKILL) — clean it ourselves.
    try:
        os.unlink(sock)
    except OSError:
        pass
    cleanup_dir(rid)

    print()
    print("RESULT: " + ("PASS (all checks)" if not FAIL else f"FAIL {FAIL}"))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
