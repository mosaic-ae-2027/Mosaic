import os
import struct

import pytest

from gmm.connectors.embedding_connector import EmbeddingModelConnector
from gmm.exceptions import ConnectorError
from gmm.types import (
    ComponentType,
    MemoryConfig,
    ShmIpcConfig,
)


@pytest.fixture
def component_channels():
    device = os.getpid() + 100_000
    prefix = f"/gmm_test_whole_weight_{os.getpid()}"
    mem_path = f"/dev/shm/{prefix.lstrip('/')}_{device}"
    serving_path = f"/dev/shm/embedder_serving_info_{device}"
    lower, upper = 128, 512
    with open(mem_path, "wb") as stream:
        stream.write(struct.pack("=qqqqq", upper, upper, 0, lower, upper))
    with open(serving_path, "wb") as stream:
        stream.write(struct.pack("=qqqqqqqq", 1, 100, 7, 5, 2, 5, 900, 42))
    try:
        yield device, prefix, mem_path, serving_path, lower, upper
    finally:
        for path in (mem_path, serving_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def _connector(component_channels):
    device, prefix, _, _, lower, upper = component_channels
    connector = EmbeddingModelConnector(
        "whole-weight",
        ComponentType.CUSTOM,
        MemoryConfig(min_guarantee=lower, max_limit=upper),
        ShmIpcConfig(device_ids=[device], shm_prefix=prefix),
    )
    connector.initialize()
    return connector


def test_real_shm_connector_exposes_discrete_domain_and_serving(component_channels):
    connector = _connector(component_channels)
    try:
        _, _, _, _, lower, upper = component_channels
        domain = connector.get_budget_domain()
        assert domain.discrete_points_bytes == (lower, upper)
        assert connector.get_current_budget() == upper
        serving = connector.get_serving_info()
        assert serving.arrival_count == 7
        assert serving.pending_count == 2
        assert serving.last_batch_latency_us == 900
    finally:
        connector.shutdown()


def test_budget_write_is_intent_and_usage_is_convergence(component_channels):
    connector = _connector(component_channels)
    _, _, mem_path, _, lower, upper = component_channels
    try:
        assert connector.set_memory_budget(lower) is False
        assert connector.get_current_budget() == lower
        pending = connector.get_budget_snapshot()
        assert pending.desired_budget_bytes == lower
        assert pending.actual_budget_bytes == upper
        with open(mem_path, "r+b") as stream:
            stream.seek(8)
            stream.write(struct.pack("=q", lower))
        assert connector.set_memory_budget(lower) is True
        converged = connector.get_budget_snapshot()
        assert converged.desired_budget_bytes == lower
        assert converged.actual_budget_bytes == lower
        with pytest.raises(ConnectorError, match="feasible domain"):
            connector.set_memory_budget((lower + upper) // 2)
    finally:
        connector.shutdown()


def test_configured_bounds_must_match_cmm_domain(component_channels):
    device, prefix, _, _, lower, upper = component_channels
    connector = EmbeddingModelConnector(
        "whole-weight",
        ComponentType.CUSTOM,
        MemoryConfig(min_guarantee=lower + 1, max_limit=upper),
        ShmIpcConfig(device_ids=[device], shm_prefix=prefix),
    )
    with pytest.raises(ConnectorError, match="do not match"):
        connector.initialize()


def test_multi_device_connector_uses_one_symmetric_per_device_budget():
    devices = (os.getpid() + 200_000, os.getpid() + 200_001)
    prefix = f"/gmm_test_whole_weight_multi_{os.getpid()}"
    paths = []
    try:
        for index, device in enumerate(devices):
            mem = f"/dev/shm/{prefix.lstrip('/')}_{device}"
            serving = f"/dev/shm/embedder_serving_info_{device}"
            local_upper = 500 + index
            with open(mem, "wb") as stream:
                stream.write(struct.pack("=qqqqq", 501, local_upper, 0, 0, local_upper))
            with open(serving, "wb") as stream:
                stream.write(
                    struct.pack("=qqqqqqqq", 1, 100, 3 + index, 2, 1 + index, 2, 900, 42)
                )
            paths.extend((mem, serving))
        connector = EmbeddingModelConnector(
            "whole-weight-multi",
            ComponentType.CUSTOM,
            MemoryConfig(min_guarantee=0, max_limit=501),
            ShmIpcConfig(device_ids=list(devices), shm_prefix=prefix),
        )
        connector.initialize()
        assert connector.get_current_budget() == 501
        snapshot = connector.get_budget_snapshot()
        assert snapshot.desired_budget_bytes == 1002
        assert snapshot.actual_budget_bytes == 1002
        assert set(snapshot.per_device_actual.values()) == {501}
        serving = connector.get_serving_info()
        assert serving.arrival_count == 7
        assert serving.pending_count == 3
        connector.shutdown()
    finally:
        for path in paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
