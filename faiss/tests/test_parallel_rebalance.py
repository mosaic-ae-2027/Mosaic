import threading

import pytest


def test_parallel_rebalance_runs_all_shards_and_preserves_result_order(monkeypatch):
    import faiss.gpu_wrappers as gpu_wrappers

    shards = [object() for _ in range(4)]
    positions = {id(shard): index for index, shard in enumerate(shards)}
    barrier = threading.Barrier(len(shards))

    def fake_rebalance(shard, **options):
        barrier.wait(timeout=2.0)
        return {
            "shard_marker": positions[id(shard)],
            "reserve_bytes": int(options["reserve_bytes"]),
        }

    monkeypatch.setattr(gpu_wrappers, "rebalance_ivf_lists", fake_rebalance)
    rows = gpu_wrappers.rebalance_ivf_shards(
        shards,
        [{"reserve_bytes": index} for index in range(len(shards))],
        include_timing=True,
    )

    assert [row["shard_marker"] for row in rows] == [0, 1, 2, 3]
    assert [row["reserve_bytes"] for row in rows] == [0, 1, 2, 3]
    assert all(row["duration_ms"] >= 0 for row in rows)


def test_parallel_rebalance_rejects_option_count_mismatch():
    import faiss.gpu_wrappers as gpu_wrappers

    with pytest.raises(ValueError, match="one options mapping per shard"):
        gpu_wrappers.rebalance_ivf_shards([object(), object()], [{}])


def test_parallel_rebalance_reports_failing_shard(monkeypatch):
    import faiss.gpu_wrappers as gpu_wrappers

    shards = [object(), object()]

    def fake_rebalance(shard, **_options):
        if shard is shards[1]:
            raise RuntimeError("boom")
        return {}

    monkeypatch.setattr(gpu_wrappers, "rebalance_ivf_lists", fake_rebalance)
    with pytest.raises(RuntimeError, match="failed on shard 1: boom"):
        gpu_wrappers.rebalance_ivf_shards(shards, [{}, {}])
