import os

from opencode_agent_team.network import ensure_local_no_proxy


def test_local_no_proxy_preserves_existing_entries(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "example.com")
    monkeypatch.delenv("no_proxy", raising=False)

    ensure_local_no_proxy()

    values = os.environ["NO_PROXY"].split(",")
    assert "example.com" in values
    assert "127.0.0.1" in values
    assert "localhost" in values
    assert os.environ["no_proxy"] == os.environ["NO_PROXY"]
