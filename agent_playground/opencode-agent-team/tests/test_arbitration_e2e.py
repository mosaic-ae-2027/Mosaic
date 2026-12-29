"""End-to-end integration test for slack-aware arbitration.

Wires the real chain used in the experiment:

    RecordingProxy (opencode)  ->  kvarbiter (kvcached aiohttp server)  ->  engine

and checks that (a) every recorded request carries the ``arbitration`` block
copied from the arbiter's ``x-arbiter-*`` response headers, and (b) under a
single-slot shared queue a tight-SLO request overtakes a loose one queued ahead
of it (Prism §6.2).

Skipped automatically if kvcached (the arbiter server) is not importable.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

pytest.importorskip("aiohttp")
kvarb = pytest.importorskip("kvcached.arbitration")
from aiohttp import web  # noqa: E402

from kvcached.arbitration import reset_registry  # noqa: E402
from kvcached.arbitration.config import ArbiterConfig, ModelParams  # noqa: E402
from kvcached.arbitration.server import ArbiterProxy  # noqa: E402

from opencode_agent_team.backend import BackendLifecycle  # noqa: E402
from opencode_agent_team.proxy import (  # noqa: E402
    ProxySettings,
    RecordingProxy,
    TraceRecorder,
)
from opencode_agent_team.replay import ReplayController  # noqa: E402


@pytest.fixture(autouse=True)
def _localhost_no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


class _SlowEngine:
    """A fake OpenAI engine that holds each request for ``delay`` seconds."""

    def __init__(self, delay: float):
        self.delay = delay
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                time.sleep(owner.delay)  # occupy the "GPU"
                payload = json.dumps(
                    {
                        "id": "fake",
                        "model": body.get("model", "model"),
                        "choices": [
                            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class _Arbiter:
    """Runs the real kvarbiter aiohttp server in a background event loop."""

    def __init__(self, backends, config, gpu_key):
        self._proxy = ArbiterProxy(backends=backends, config=config, gpu_key=gpu_key)
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner: web.AppRunner | None = None
        self.port: int | None = None

    def _run(self):
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        runner = web.AppRunner(self._proxy.build_app())
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        self.port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001
        self._runner = runner
        self._ready.set()
        loop.run_forever()
        loop.run_until_complete(runner.cleanup())
        loop.close()

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self._ready.wait(5), "arbiter did not start"
        return self

    def __exit__(self, *_):
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"


def _config(cap):
    return ArbiterConfig(
        default=ModelParams(ttft_slo_s=10.0, prefill_speed_tok_s=1000.0),
        models={
            "tight": ModelParams(ttft_slo_s=1.0, prefill_speed_tok_s=1000.0),
            "loose": ModelParams(ttft_slo_s=100.0, prefill_speed_tok_s=1000.0),
        },
        concurrency_cap=cap,
        auto_calibrate=False,
    )


def _post(proxy, model, content, session):
    return requests.post(
        f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
        headers={"X-Session-Id": session},
        json={"model": model, "messages": [{"role": "user", "content": content}], "stream": False},
        timeout=30,
    )


def test_records_arbitration_block_through_full_chain(tmp_path):
    reset_registry()
    recorder = TraceRecorder(tmp_path / "trace.json", "task")
    with _SlowEngine(0.0) as engine:
        with _Arbiter([engine.base_url], _config(cap=4), "gpuI") as arbiter:
            settings = ProxySettings(
                arbiter.base_url,
                "secret",
                BackendLifecycle("openai"),
                recorder,
                ReplayController(None),
            )
            with RecordingProxy(settings, host="127.0.0.1") as proxy:
                resp = _post(proxy, "tight", "hello", "ses-1")

    assert resp.status_code == 200
    # The arbiter's decision surfaced as x-arbiter-* headers and was recorded.
    rec = recorder.requests[0]
    arb = rec["arbitration"]
    assert arb is not None
    assert arb["gpu_key"] == "gpuI"
    assert arb["on_time"] == "1"
    assert "slack_s" in arb and "wait_s" in arb and "dispatch_ordinal" in arb
    assert float(arb["cap"]) == 4


def test_tight_overtakes_loose_under_shared_queue(tmp_path):
    reset_registry()
    recorder = TraceRecorder(tmp_path / "trace.json", "task")
    with _SlowEngine(0.25) as engine:  # each request holds the single slot 0.25s
        with _Arbiter([engine.base_url], _config(cap=1), "gpuJ") as arbiter:
            settings = ProxySettings(
                arbiter.base_url,
                "secret",
                BackendLifecycle("openai"),
                recorder,
                ReplayController(None),
            )
            with RecordingProxy(settings, host="127.0.0.1") as proxy:
                pool = ThreadPoolExecutor(max_workers=3)
                # occupier grabs the only slot first...
                f_occ = pool.submit(_post, proxy, "tight", "occupier", "ses-occ")
                time.sleep(0.05)
                # ...loose queues BEFORE tight...
                f_loose = pool.submit(_post, proxy, "loose", "loose", "ses-loose")
                time.sleep(0.03)
                f_tight = pool.submit(_post, proxy, "tight", "tight", "ses-tight")
                for f in (f_occ, f_loose, f_tight):
                    assert f.result().status_code == 200
                pool.shutdown()

    # Map recorded requests by their prompt content to the arbiter decision.
    by_content = {
        rec["request"]["messages"][0]["content"]: rec["arbitration"]
        for rec in recorder.requests
    }
    occ_ord = int(by_content["occupier"]["dispatch_ordinal"])
    loose_ord = int(by_content["loose"]["dispatch_ordinal"])
    tight_ord = int(by_content["tight"]["dispatch_ordinal"])
    assert occ_ord == 0
    # Even though loose was submitted first, the tight-SLO request is dispatched
    # ahead of it by the shared per-GPU slack-aware queue.
    assert tight_ord < loose_ord
