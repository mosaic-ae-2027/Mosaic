"""faiss_sidecar_supervisor — mode B lifecycle owner.

Binds the embedder server's process lifecycle to the Faiss (downstream) server:
  1. start the embedder server (own process group, PR_SET_PDEATHSIG so it dies
     if the supervisor dies);
  2. readiness gate: poll the embedder /ready over UDS/HTTP until ready;
  3. consistency handshake (optional): GET /health, assert it matches expectations;
  4. start the downstream (Faiss) with FAISS_EMBEDDER_MODE=remote + URL injected;
  5. supervise: if downstream exits -> tear down embedder and exit with its code;
     if embedder exits -> restart (backoff) or fail-stop per policy;
  6. forward SIGTERM/SIGINT to both; on teardown SIGTERM (grace) then SIGKILL the
     process groups and clean the UDS socket.

Config via args or env (see main()). This module is faiss-agnostic: it just runs
two commands, so it is unit-testable with a stub downstream.
"""

import argparse
import ctypes
import logging
import os
import shlex
import signal
import subprocess
import sys
import time

logger = logging.getLogger("sidecar")

_PR_SET_PDEATHSIG = 1


def _pdeathsig_preexec():
    """Return a preexec_fn that (Linux) makes the child receive SIGKILL if the
    supervisor dies, and puts the child in its own session/process group."""
    def _fn():
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        except Exception:
            pass
        try:
            os.setsid()  # own session -> killpg targets the whole subtree
        except Exception:
            pass
    return _fn


def _uds_client(url, timeout=2.0):
    import httpx
    u = url.strip()
    if u.startswith("unix:"):
        return httpx.Client(transport=httpx.HTTPTransport(uds=u[5:]), base_url="http://e",
                            timeout=timeout)
    if u.startswith("/"):
        return httpx.Client(transport=httpx.HTTPTransport(uds=u), base_url="http://e",
                            timeout=timeout)
    return httpx.Client(base_url=u.rstrip("/"), timeout=timeout)


class Sidecar:
    def __init__(self, embedder_cmd, downstream_cmd, embedder_url,
                 ready_timeout_s=60.0, restart_policy="restart",
                 grace_s=8.0, uds_path=None, handshake=None):
        self.embedder_cmd = embedder_cmd
        self.downstream_cmd = downstream_cmd
        self.embedder_url = embedder_url
        self.ready_timeout_s = float(ready_timeout_s)
        self.restart_policy = restart_policy  # "restart" | "failstop"
        self.grace_s = float(grace_s)
        self.uds_path = uds_path
        self.handshake = handshake or {}
        self.emb = None
        self.down = None
        self._stopping = False

    # ---- process control ----
    def _spawn(self, cmd, extra_env=None):
        env = dict(os.environ)
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
        return subprocess.Popen(cmd, env=env, preexec_fn=_pdeathsig_preexec())

    def _killpg(self, proc, sig):
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _terminate(self, proc):
        if proc is None:
            return
        self._killpg(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=self.grace_s)
        except subprocess.TimeoutExpired:
            self._killpg(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass

    # ---- readiness / handshake ----
    def _wait_ready(self):
        end = time.time() + self.ready_timeout_s
        cli = _uds_client(self.embedder_url)
        try:
            while time.time() < end:
                if self.emb.poll() is not None:
                    return False, "embedder exited before ready"
                try:
                    if cli.get("/ready").status_code == 200:
                        return True, "ready"
                except Exception:
                    pass
                time.sleep(0.4)
            return False, "readiness timeout"
        finally:
            cli.close()

    def _check_handshake(self):
        if not self.handshake:
            return True, "no handshake configured"
        cli = _uds_client(self.embedder_url)
        try:
            h = cli.get("/health").json()
        except Exception as e:
            return False, f"health unreachable: {e}"
        finally:
            cli.close()
        for k, v in self.handshake.items():
            if h.get(k) != v:
                return False, f"handshake mismatch: {k}={h.get(k)!r} != {v!r}"
        return True, "handshake ok"

    # ---- lifecycle ----
    def start(self):
        logger.info("sidecar: starting embedder: %s", " ".join(self.embedder_cmd))
        self.emb = self._spawn(self.embedder_cmd)
        ok, msg = self._wait_ready()
        if not ok:
            self._terminate(self.emb)
            raise RuntimeError(f"embedder not ready: {msg}")
        logger.info("sidecar: embedder ready")
        ok, msg = self._check_handshake()
        if not ok:
            self._terminate(self.emb)
            raise RuntimeError(f"consistency handshake failed: {msg}")
        logger.info("sidecar: %s; starting downstream: %s", msg, " ".join(self.downstream_cmd))
        self.down = self._spawn(self.downstream_cmd, extra_env={
            "FAISS_EMBEDDER_MODE": "remote",
            "FAISS_EMBEDDER_URL": self.embedder_url,
            # Standalone-embedder flags must not reach the Faiss client.
            # Otherwise sitecustomize selects the server-side offload patch
            # and Faiss loads a duplicate embedding model.
            "EMBEDDER_OFFLOAD": None,
            "EMBEDDER_OFFLOAD_SHM": None,
            "EMBEDDER_OFFLOAD_ACTIVE": None,
        })

    def supervise(self):
        """Block until downstream exits (or fail-stop). Returns downstream's code."""
        backoff = 1.0
        while True:
            pid, status = os.wait()
            code = os.waitstatus_to_exitcode(status)
            if self.down is not None and pid == self.down.pid:
                logger.info("sidecar: downstream exited (code=%s); tearing down embedder", code)
                self.teardown()
                return code
            if self.emb is not None and pid == self.emb.pid:
                if self._stopping:
                    return 0
                if self.restart_policy == "failstop":
                    logger.error("sidecar: embedder died; fail-stop -> tearing down downstream")
                    self.teardown()
                    return 1
                logger.warning("sidecar: embedder died; restarting in %.1fs", backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                self.emb = self._spawn(self.embedder_cmd)
                ok, msg = self._wait_ready()
                if not ok:
                    logger.error("sidecar: embedder restart failed (%s); tearing down", msg)
                    self.teardown()
                    return 1
                logger.info("sidecar: embedder restarted and ready")

    def teardown(self):
        self._stopping = True
        self._terminate(self.down)
        self._terminate(self.emb)
        if self.uds_path:
            try:
                os.unlink(self.uds_path)
            except OSError:
                pass

    def install_signal_forwarding(self):
        def _handler(signum, frame):
            logger.info("sidecar: got signal %s; tearing down", signum)
            self.teardown()
            sys.exit(0)
        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)


def main(argv=None):
    p = argparse.ArgumentParser("faiss_sidecar_supervisor")
    p.add_argument("--embedder-cmd", default=os.getenv("EMBEDDER_CMD",
                   "python -m embedder.server"))
    p.add_argument("--downstream-cmd", default=os.getenv("DOWNSTREAM_CMD"))
    p.add_argument("--embedder-arg", action="append", default=None,
                   help="One embedder argv item; repeat to avoid shell quoting")
    p.add_argument("--downstream-arg", action="append", default=None,
                   help="One downstream argv item; repeat to avoid shell quoting")
    p.add_argument("--embedder-url", default=os.getenv("FAISS_EMBEDDER_URL",
                   "unix:/tmp/embedder/embed.sock"))
    p.add_argument("--ready-timeout", type=float, default=float(os.getenv("EMBEDDER_READY_TIMEOUT_S", "60")))
    p.add_argument("--restart-policy", default=os.getenv("EMBEDDER_RESTART_POLICY", "restart"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if not args.downstream_arg and not args.downstream_cmd:
        print("supervisor: --downstream-cmd / DOWNSTREAM_CMD required", file=sys.stderr)
        return 2
    uds = args.embedder_url[5:] if args.embedder_url.startswith("unix:") else None

    sc = Sidecar(
        embedder_cmd=args.embedder_arg or shlex.split(args.embedder_cmd),
        downstream_cmd=args.downstream_arg or shlex.split(args.downstream_cmd),
        embedder_url=args.embedder_url,
        ready_timeout_s=args.ready_timeout,
        restart_policy=args.restart_policy,
        uds_path=uds,
    )
    sc.install_signal_forwarding()
    try:
        sc.start()
        return sc.supervise()
    except Exception as e:
        logger.error("sidecar: %s", e)
        sc.teardown()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
