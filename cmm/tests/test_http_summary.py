import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cmm.http_summary import CMMHttpReadinessProbe, CMMHttpSummaryReader


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = json.dumps({"schema_version": "test.summary.v1"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


def test_loopback_summary_does_not_inherit_broken_http_proxy(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    reader = CMMHttpSummaryReader(
        f"http://127.0.0.1:{server.server_port}", "/summary"
    )
    try:
        assert reader()["schema_version"] == "test.summary.v1"
    finally:
        reader.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_readiness_probe_exposes_only_boolean_terminal():
    seen = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"strong_ready": True}

    class _Client:
        def get(self, path, params):
            seen.update({"path": path, "params": params})
            return _Response()

        def close(self):
            return None

    probe = object.__new__(CMMHttpReadinessProbe)
    probe._client = _Client()
    probe._path = "/ready"
    assert probe(123) is True
    assert seen == {
        "path": "/ready",
        "params": {"target_budget_bytes": 123},
    }
