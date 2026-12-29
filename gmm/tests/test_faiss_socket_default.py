from gmm.connectors import faiss_connector as module
from gmm.connectors.faiss_connector import FaissConnector
from gmm.types import ComponentType, MemoryConfig, ShmIpcConfig


def test_faiss_command_plane_uses_server_default(monkeypatch):
    captured = {}

    class FakeSocketBackend:
        def __init__(self, component_name, config):
            captured["component_name"] = component_name
            captured["config"] = config

        def connect(self):
            captured["connected"] = True

    monkeypatch.delenv("FAISS_SOCKET_DIR", raising=False)
    monkeypatch.setattr(module, "UnixSocketBackend", FakeSocketBackend)
    connector = FaissConnector(
        component_name="vector-index",
        component_type=ComponentType.FAISS,
        memory_config=MemoryConfig(min_guarantee=0, max_limit=1),
        ipc_config=ShmIpcConfig(
            shm_prefix="/faiss_gpu_pool", device_ids=[0]
        ),
    )

    connector._init_faiss_socket_backend()

    assert captured["component_name"] == "faiss-engine"
    assert captured["config"].socket_dir == "/tmp/infuma"
    assert captured["connected"] is True


def test_faiss_command_plane_honors_explicit_directory(monkeypatch):
    captured = {}

    class FakeSocketBackend:
        def __init__(self, _component_name, config):
            captured["config"] = config

        def connect(self):
            pass

    monkeypatch.setenv("FAISS_SOCKET_DIR", "/run/faiss-control")
    monkeypatch.setattr(module, "UnixSocketBackend", FakeSocketBackend)
    connector = FaissConnector(
        component_name="vector-index",
        component_type=ComponentType.FAISS,
        memory_config=MemoryConfig(min_guarantee=0, max_limit=1),
        ipc_config=ShmIpcConfig(
            shm_prefix="/faiss_gpu_pool", device_ids=[0]
        ),
    )

    connector._init_faiss_socket_backend()

    assert captured["config"].socket_dir == "/run/faiss-control"
