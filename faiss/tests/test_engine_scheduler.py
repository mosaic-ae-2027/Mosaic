import threading
import time

import pytest

from faiss.engine.scheduler import (
    SchedulerRequest,
    FifoScheduler,
    RoundRobinScheduler,
    PriorityScheduler,
    SessionFairScheduler,
)


class _DummyFuture:
    def __init__(self):
        self._result = None

    def set_result(self, value):
        self._result = value


def _make_request(source_id: str, enqueue_time: float) -> SchedulerRequest:
    return SchedulerRequest(
        id=f"{source_id}-{enqueue_time}",
        query="q",
        num=10,
        return_score=False,
        enqueue_time=enqueue_time,
        source_id=source_id,
        future=_DummyFuture(),
    )


def _make_session_request(
    req_id: str,
    session_id: str,
    enqueue_time: float,
) -> SchedulerRequest:
    return SchedulerRequest(
        id=req_id,
        query="q",
        num=10,
        return_score=False,
        enqueue_time=enqueue_time,
        source_id="src",
        future=_DummyFuture(),
        session_id=session_id,
    )


def test_priority_scheduler_orders_by_priority_then_time():
    now = time.monotonic()
    sched = PriorityScheduler(
        max_batch_size=10,
        max_wait_ms=0,
        step_interval_ms=0,
        source_priorities={"high": 10, "low": 0},
        default_priority=0,
    )

    # enqueue: low (t0), high (t1), low (t2)
    r1 = _make_request("low", now)
    r2 = _make_request("high", now + 0.001)
    r3 = _make_request("low", now + 0.002)

    sched.add_request(r1)
    sched.add_request(r2)
    sched.add_request(r3)

    assert sched.pending_count() == 3

    # step should pick high-priority first, regardless of time
    batch = sched._pop_batch(now + 1.0, 3)
    assert [r.source_id for r in batch] == ["high", "low", "low"]


def test_priority_scheduler_respects_default_priority_and_fifo():
    now = time.monotonic()
    sched = PriorityScheduler(
        max_batch_size=10,
        max_wait_ms=0,
        step_interval_ms=0,
        source_priorities={"vip": 5},
        default_priority=1,
    )

    r1 = _make_request("userA", now)
    r2 = _make_request("vip", now + 0.001)
    r3 = _make_request("userB", now + 0.002)

    sched.add_request(r1)
    sched.add_request(r2)
    sched.add_request(r3)

    batch = sched._pop_batch(now + 1.0, 3)
    # vip (prio 5) first, then userA (prio 1, earlier), then userB
    assert [r.source_id for r in batch] == ["vip", "userA", "userB"]


def test_session_fair_uses_head_wait_not_session_lifetime():
    now = time.monotonic()
    sched = SessionFairScheduler(
        max_batch_size=1,
        max_wait_ms=0,
        step_interval_ms=0,
        alpha=1.0,
        beta=0.0,
        gamma=0.0,
    )

    # Warm an old session state, then complete it. Its next request should not
    # inherit the lifetime age of this earlier work.
    sched.add_request(_make_session_request("old-init", "old", now - 100.0))
    first = sched._pop_batch(now - 99.0, 1)
    assert [r.id for r in first] == ["old-init"]
    sched.after_dispatch(first, context=None)

    # The new session's head request has waited longer than the old session's
    # fresh request, so it must win despite the old session's long lifetime.
    sched.add_request(_make_session_request("old-fresh", "old", now - 0.001))
    sched.add_request(_make_session_request("new-waiting", "new", now - 0.010))

    batch = sched._pop_batch(now, 1)
    assert [r.id for r in batch] == ["new-waiting"]


def test_session_fair_starvation_boost_is_smooth_and_capped():
    now = time.monotonic()
    sched = SessionFairScheduler(
        max_batch_size=1,
        max_wait_ms=0,
        step_interval_ms=0,
        alpha=0.0,
        beta=2.0,
        gamma=0.0,
        starvation_threshold_s=0.2,
        starvation_scale_s=0.1,
        starvation_cap=3,
    )

    sched.add_request(_make_session_request("req", "s", now - 0.45))
    state = sched._sessions["sid:s"]

    # waited 450ms; overdue is 250ms; scale is 100ms, so boost=2.5.
    prio = sched._compute_priority("sid:s", state, now, now - 0.45)
    assert prio == pytest.approx(5.0)

    # Large waits are bounded by starvation_cap.
    capped = sched._compute_priority("sid:s", state, now, now - 2.0)
    assert capped == pytest.approx(6.0)

import time
from concurrent.futures import Future

import pytest

from faiss.engine.engine import BaseEngine
from faiss.engine.scheduler import FifoScheduler, RoundRobinScheduler, SchedulerRequest


class _DummyEncoder:
    """Encoder stub that passes queries through unchanged."""
    def encode(self, queries):
        return queries


class DummyEngine(BaseEngine):
    def __init__(self):
        super().__init__(config=None)
        self.batch_calls = []
        self.encoder = _DummyEncoder()
        self._search_lock = threading.Lock()

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = 1
        results = [{"text": query} for _ in range(num)]
        if return_score:
            return results, [0.0 for _ in range(num)]
        return results

    def _batch_search(
        self,
        query_list,
        query_id_list,
        num,
        return_score,
        eval_cache,
    ):
        if num is None:
            num = 1
        self.batch_calls.append((list(query_list), num, return_score))
        results = [[{"text": query} for _ in range(num)] for query in query_list]
        if return_score:
            scores = [[0.0 for _ in range(num)] for _ in query_list]
            return results, scores
        return results

    def _batch_search_preencoded(
        self,
        embeddings,
        query_id_list,
        num,
        return_score,
    ):
        """Async path: embeddings are the raw queries (passthrough encoder)."""
        if num is None:
            num = 1
        queries = list(embeddings)
        self.batch_calls.append((queries, num, return_score))
        results = [[{"text": q} for _ in range(num)] for q in queries]
        if return_score:
            scores = [[0.0 for _ in range(num)] for _ in queries]
            return results, scores
        return results

    def _add(self, query: str, return_centroid: bool, retrain: bool):
        raise NotImplementedError("DummyEngine does not support add")

    def _batch_add(self, query_list, return_centroid: bool, retrain: bool):
        raise NotImplementedError("DummyEngine does not support batch add")


def _make_engine_request(req_id: str, query: str, source_id: str) -> SchedulerRequest:
    return SchedulerRequest(
        id=req_id,
        query=query,
        num=1,
        return_score=False,
        enqueue_time=time.monotonic(),
        source_id=source_id,
        future=Future(),
    )


def test_fifo_scheduler_batches_in_order():
    scheduler = FifoScheduler(max_batch_size=2, max_wait_ms=0, step_interval_ms=0)
    scheduler.add_request(_make_engine_request("r1", "q1", "s1"))
    scheduler.add_request(_make_engine_request("r2", "q2", "s1"))

    assert scheduler.should_step() is True
    batch = scheduler.step()
    assert [req.id for req in batch] == ["r1", "r2"]


def test_round_robin_scheduler_rotates_sources():
    scheduler = RoundRobinScheduler(max_batch_size=3, max_wait_ms=0, step_interval_ms=0)
    scheduler.add_request(_make_engine_request("a1", "q1", "A"))
    scheduler.add_request(_make_engine_request("a2", "q2", "A"))
    scheduler.add_request(_make_engine_request("b1", "q3", "B"))

    batch = scheduler.step()
    assert [req.id for req in batch] == ["a1", "b1", "a2"]


def test_async_batching_engine_returns_results():
    scheduler = FifoScheduler(max_batch_size=8, max_wait_ms=0, step_interval_ms=0)
    engine = DummyEngine()
    engine.enable_async(scheduler, max_queue_size=16, idle_sleep_s=0.001)

    try:
        futures = [
            engine.search_async("alpha", num=2),
            engine.search_async("beta", num=2),
            engine.search_async("gamma", num=2),
        ]
        results = [future.result(timeout=2) for future in futures]
        assert len(results) == 3
        assert results[0][0]["text"] == "alpha"
        assert results[1][0]["text"] == "beta"
        assert results[2][0]["text"] == "gamma"
        assert len(engine.batch_calls) == 1
        assert engine.batch_calls[0][0] == ["alpha", "beta", "gamma"]
    finally:
        engine.shutdown_async(drain=True)
