"""
Tests for IvfAffinityScheduler: GPU-cache-aware batch reordering.

Pure Python — no GPU required.
"""

import time

import numpy as np
import pytest

_sched_mod = pytest.importorskip(
    "faiss.engine.scheduler",
    reason="faiss.engine requires transformers",
)
IvfAffinityScheduler = _sched_mod.IvfAffinityScheduler
SchedulerRequest = _sched_mod.SchedulerRequest
SchedulingContext = _sched_mod.SchedulingContext


# ---------------------------------------------------------------------------
# Helpers (reused pattern from test_engine_scheduler.py)
# ---------------------------------------------------------------------------

class _DummyFuture:
    def __init__(self):
        self._result = None

    def set_result(self, value):
        self._result = value


def _make_request(
    source_id: str = "src",
    req_id: str = None,
    enqueue_time: float = None,
) -> SchedulerRequest:
    t = enqueue_time or time.monotonic()
    return SchedulerRequest(
        id=req_id or f"{source_id}-{t}",
        query="q",
        num=10,
        return_score=False,
        enqueue_time=t,
        source_id=source_id,
        future=_DummyFuture(),
    )


def _make_scheduler(**kwargs):
    defaults = dict(max_batch_size=10, max_wait_ms=0, step_interval_ms=0)
    defaults.update(kwargs)
    return IvfAffinityScheduler(**defaults)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBeforeDispatch:

    def test_no_context_returns_unchanged(self):
        sched = _make_scheduler()
        r1, r2, r3 = (_make_request(req_id=f"r{i}") for i in range(3))
        batch = [r1, r2, r3]

        result = sched.before_dispatch(batch, context=None)
        assert [r.id for r in result] == ["r0", "r1", "r2"]

    def test_no_hints_returns_unchanged(self):
        sched = _make_scheduler()
        r1, r2, r3 = (_make_request(req_id=f"r{i}") for i in range(3))
        batch = [r1, r2, r3]

        ctx = SchedulingContext(
            now=time.monotonic(),
            gpu_resident_list_ids=frozenset({0, 1, 2}),
            cluster_hints={},  # empty hints
        )

        result = sched.before_dispatch(batch, ctx)
        assert [r.id for r in result] == ["r0", "r1", "r2"]

    def test_reorders_by_gpu_overlap(self):
        """Requests with higher GPU cache overlap should come first."""
        sched = _make_scheduler()

        r1 = _make_request(req_id="r1")  # hints: {0,1}  → 2 hits
        r2 = _make_request(req_id="r2")  # hints: {5,6}  → 0 hits
        r3 = _make_request(req_id="r3")  # hints: {0,2}  → 2 hits

        gpu_resident = frozenset({0, 1, 2, 3})
        hints = {
            "r1": np.array([0, 1]),
            "r2": np.array([5, 6]),
            "r3": np.array([0, 2]),
        }

        ctx = SchedulingContext(
            now=time.monotonic(),
            gpu_resident_list_ids=gpu_resident,
            cluster_hints=hints,
        )

        result = sched.before_dispatch([r1, r2, r3], ctx)
        ids = [r.id for r in result]

        # r1 and r3 have 2 hits each → should come before r2 (0 hits)
        assert ids[-1] == "r2", f"r2 (0 hits) should be last, got {ids}"
        assert set(ids[:2]) == {"r1", "r3"}, f"r1/r3 (2 hits) should be first, got {ids}"

    def test_no_gpu_resident_returns_unchanged(self):
        sched = _make_scheduler()
        r1 = _make_request(req_id="r1")

        ctx = SchedulingContext(
            now=time.monotonic(),
            gpu_resident_list_ids=None,  # not available
            cluster_hints={"r1": np.array([0, 1])},
        )

        result = sched.before_dispatch([r1], ctx)
        assert result[0].id == "r1"


class TestBatchFormation:

    def test_pop_batch_is_fifo(self):
        """IvfAffinityScheduler uses FIFO for batch formation (not reordering)."""
        sched = _make_scheduler(max_batch_size=3)
        now = time.monotonic()

        r1 = _make_request(req_id="first", enqueue_time=now)
        r2 = _make_request(req_id="second", enqueue_time=now + 0.001)
        r3 = _make_request(req_id="third", enqueue_time=now + 0.002)

        sched.add_request(r1)
        sched.add_request(r2)
        sched.add_request(r3)

        batch = sched._pop_batch(now + 1.0, 3)
        assert [r.id for r in batch] == ["first", "second", "third"]


class TestPeekUnhinted:

    def test_returns_only_unhinted(self):
        sched = _make_scheduler()

        r1 = _make_request(req_id="h1")
        r2 = _make_request(req_id="h2")
        r3 = _make_request(req_id="no_hint_a")
        r4 = _make_request(req_id="no_hint_b")

        for r in [r1, r2, r3, r4]:
            sched.add_request(r)

        hints = {"h1": np.array([0]), "h2": np.array([1])}
        result = sched.peek_unhinted_requests(hints, limit=10)
        ids = {r.id for r in result}
        assert ids == {"no_hint_a", "no_hint_b"}

    def test_respects_limit(self):
        sched = _make_scheduler()
        for i in range(5):
            sched.add_request(_make_request(req_id=f"r{i}"))

        result = sched.peek_unhinted_requests({}, limit=2)
        assert len(result) == 2
