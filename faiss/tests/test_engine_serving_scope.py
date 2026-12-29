from faiss.engine.engine import _AsyncBatchingController


class _Scheduler:
    def __init__(self):
        self.requests = []

    def pending_count(self):
        return len(self.requests)

    def add_request(self, request):
        self.requests.append(request)


class _ServingWriter:
    def __init__(self):
        self.arrivals = []

    def record_arrival(self, work_units=1):
        self.arrivals.append(int(work_units))


def _controller(monkeypatch, scope):
    monkeypatch.setenv("FAISS_SERVING_SCOPE", scope)
    writer = _ServingWriter()
    controller = _AsyncBatchingController(
        engine=object(),
        scheduler=_Scheduler(),
        max_queue_size=8,
        idle_sleep_s=0.01,
        serving_writer=writer,
    )
    return controller, writer


def test_pipeline_scope_counts_arrival_at_submission(monkeypatch):
    controller, writer = _controller(monkeypatch, "pipeline")

    controller.submit("query", 5, False, "source")

    assert writer.arrivals == [1]


def test_index_scope_defers_arrival_until_after_embedding(monkeypatch):
    controller, writer = _controller(monkeypatch, "index")

    controller.submit("query", 5, False, "source")

    assert writer.arrivals == []


def test_unknown_serving_scope_is_rejected(monkeypatch):
    import pytest

    monkeypatch.setenv("FAISS_SERVING_SCOPE", "unknown")
    with pytest.raises(ValueError, match="FAISS_SERVING_SCOPE"):
        _AsyncBatchingController(
            engine=object(),
            scheduler=_Scheduler(),
            max_queue_size=8,
            idle_sleep_s=0.01,
            serving_writer=_ServingWriter(),
        )
