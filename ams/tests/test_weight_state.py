import pytest

from ams import WeightCallTracker


def test_concurrent_calls_keep_dense_weight_active_until_last_return():
    tracker = WeightCallTracker("embedder")
    tracker.enter(root_id="r1", call_id="c1")
    tracker.enter(root_id="r2", call_id="c2")
    assert tracker.public_summary() == {
        "schema_version": "ams.weight-demand-summary.v1",
        "semantic_generation": 2,
        "active_call_count": 2,
        "active_root_count": 2,
    }
    tracker.exit(root_id="r1", call_id="c1")
    assert tracker.private_snapshot()["state"] == "ACTIVE"
    tracker.exit(root_id="r2", call_id="c2")
    assert tracker.private_snapshot()["state"] == "IDLE"


def test_sparse_units_remain_private_to_cmm_summary():
    tracker = WeightCallTracker("index")
    tracker.enter(root_id="r", call_id="q", unit_ids=[7, 3, 7])
    assert tracker.private_snapshot()["active_calls"][0]["unit_ids"] == ["3", "7"]
    assert "unit" not in str(tracker.public_summary())


def test_active_call_context_releases_on_failure():
    tracker = WeightCallTracker("embedder")
    with pytest.raises(RuntimeError):
        with tracker.active_call(root_id="r", call_id="c"):
            raise RuntimeError("boom")
    assert tracker.public_summary()["active_call_count"] == 0
