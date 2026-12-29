import importlib.util
from pathlib import Path


_PATH = Path(__file__).resolve().parents[1] / "faiss_sidecar_supervisor.py"
_SPEC = importlib.util.spec_from_file_location("faiss_sidecar_supervisor", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
Sidecar = _MODULE.Sidecar


def test_spawn_environment_can_remove_embedder_only_flags(monkeypatch):
    captured = {}

    class _Process:
        def __init__(self, cmd, *, env, preexec_fn):
            captured.update(env)

    monkeypatch.setenv("EMBEDDER_OFFLOAD", "1")
    monkeypatch.setattr(_MODULE.subprocess, "Popen", _Process)
    sidecar = Sidecar(("true",), ("true",), "unix:/tmp/e")
    sidecar._spawn(("true",), {"EMBEDDER_OFFLOAD": None, "X": "1"})
    assert "EMBEDDER_OFFLOAD" not in captured
    assert captured["X"] == "1"
