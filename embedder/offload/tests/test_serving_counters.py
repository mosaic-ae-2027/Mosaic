from embedder.offload.shm_control import ServingCounters


def test_serving_counters_use_logical_items_not_encode_batches():
    counters = ServingCounters()
    counters.on_arrival(8)
    counters.on_completion(12_000, 8)

    arrival, completion, pending, batches, latency = counters.snapshot()
    assert (arrival, completion, pending) == (8, 8, 0)
    assert batches == 1
    assert latency == 12_000
