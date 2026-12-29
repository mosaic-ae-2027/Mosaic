from pathlib import Path

import orchestration.telemetry as telemetry
from orchestration.telemetry import _latest_batch


def test_latest_batch_extracts_scheduler_running_queue_and_token_usage(tmp_path: Path):
    log = tmp_path / "engine.log"
    log.write_text(
        "[x] Decode batch, #running-req: 7, #token: 123, token usage: 0.95, "
        "cuda graph: True, gen throughput (token/s): 8.0, #queue-req: 82\n",
        encoding="utf-8",
    )
    assert _latest_batch(log) == {
        "phase": "Decode",
        "token_usage": 0.95,
        "running_count": 7,
        "pending_count": 82,
        "source": str(log),
    }


def test_collect_can_disable_metrics_without_http_scrape(tmp_path: Path, monkeypatch):
    """The performance telemetry path must not call SGLang /metrics."""

    def fail_metrics(*args, **kwargs):
        raise AssertionError("/metrics must be disabled for this sample")

    monkeypatch.setattr(telemetry, "_metrics", fail_metrics)
    monkeypatch.setattr(telemetry, "_serving", lambda _ipc: None)
    monkeypatch.setattr(telemetry, "_latest_state", lambda _ipc: None)
    monkeypatch.setattr(telemetry, "_latest_batch", lambda _path: None)
    monkeypatch.setattr(telemetry, "_pool", lambda _path: None)
    monkeypatch.setattr(telemetry, "_gpu", lambda: [])

    output = tmp_path / "telemetry.jsonl"
    telemetry.collect(
        output=output,
        pool_journal=tmp_path / "pool.json",
        parent_ipc="parent",
        child_ipc="child",
        parent_port=8000,
        child_port=8001,
        parent_log=None,
        child_log=None,
        interval_s=0.001,
        metrics_interval_s=0,
        metrics_timeout_s=0.1,
        duration_s=0.003,
    )

    rows = [__import__("json").loads(line) for line in output.read_text().splitlines()]
    assert rows
    assert rows[0]["components"]["parent"]["metrics"]["disabled"] is True
    assert rows[0]["components"]["child"]["metrics"]["disabled"] is True
