"""
Engine eviction integration tests.

Verifies engine.evict_lists / engine.load_lists / engine.rebalance end-to-end
on real GPU hardware.  Pure-Python _EvictionTracker tests have been removed
because eviction is now handled entirely by C++ PoolEvictionStrategy
(covered by test_data_migration_correctness.py::TestPoolEvictionStrategy).

GPU tests skip gracefully.
"""

import numpy as np
import pytest

import faiss

try:
    from faiss.engine.engine import FaissEngine, FaissEnginConfig
    _HAS_ENGINE = True
except ImportError:
    _HAS_ENGINE = False


# ---------------------------------------------------------------------------
# Helpers (reused from test_engine_gpu_policies.py)
# ---------------------------------------------------------------------------

class _ConcreteFaissEngine(FaissEngine if _HAS_ENGINE else object):
    def _add(self, query, return_centroid, retrain):
        raise NotImplementedError("test double")

    def _batch_add(self, query_list, return_centroid, retrain):
        raise NotImplementedError("test double")


class _DummyEncoder:
    def __init__(self, dim):
        self._dim = dim

    def encode(self, query):
        if isinstance(query, str):
            return np.random.rand(1, self._dim).astype("float32")
        return np.random.rand(len(query), self._dim).astype("float32")


def _make_small_gpu_ivfflat(d=16, nb=1000, nlist=10):
    xb = np.random.rand(nb, d).astype("float32")
    quantizer = faiss.IndexFlatL2(d)
    cpu_index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    cpu_index.train(xb)
    cpu_index.add(xb)
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
    # copyFrom auto-enables no-copy eviction with externalIndex_ pointing to
    # cpu_index.  Disable it to use the safe GPU->CPU internal-copy path.
    if hasattr(gpu_index, "setNoCopyEvictEnabled"):
        gpu_index.setNoCopyEvictEnabled(False)
    elif hasattr(faiss, "set_no_copy_evict"):
        faiss.set_no_copy_evict(gpu_index, False)
    return gpu_index, res, xb


def _make_engine_around_gpu_index(gpu_index, xb):
    """Build a lightweight engine wrapper around an existing GPU index."""
    if not _HAS_ENGINE:
        pytest.skip("faiss.engine requires transformers")

    cfg = FaissEnginConfig(
        index_type="IVFFlat",
        index_path="/dev/null",
        corpus_path="dummy",
        retrieval_method="dummy",
        retrieval_topk=5,
        retrieval_batch_size=4,
        retrieval_model_path="dummy",
        retrieval_query_max_length=8,
        retrieval_use_fp16=False,
        retrieval_pooling_method="mean",
        return_embedding=False,
        larger_topk=5,
        use_sentence_transformer=False,
        eviction_policy="lru",
        eviction_max_attempts=4,
        nprobe=1,
    )

    engine = _ConcreteFaissEngine.__new__(_ConcreteFaissEngine)
    engine.config = cfg
    engine.index = gpu_index
    engine.corpus = [None] * xb.shape[0]
    engine.encoder = _DummyEncoder(dim=gpu_index.d)

    # Minimal state so evict/load don't crash
    engine._search_lock = __import__("threading").Lock()
    engine._async_controller = None
    engine._serving_writer = None
    engine._gpu_eviction_supported = True
    engine._eviction_tracker = None  # Python tracker removed; C++ handles eviction
    engine._cluster_policy = None

    return engine


# ---------------------------------------------------------------------------
# GPU integration tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(faiss.get_num_gpus() < 1, reason="gpu only test")
@pytest.mark.skipif(not _HAS_ENGINE, reason="faiss.engine requires transformers")
class TestEngineEvictLoadGpu:

    def test_evict_lists_returns_bytes(self):
        gpu_index, _res, xb = _make_small_gpu_ivfflat()
        engine = _make_engine_around_gpu_index(gpu_index, xb)

        result = engine.evict_lists([0, 1, 2])
        assert set(result.keys()) == {0, 1, 2}
        for lid, bytes_freed in result.items():
            assert bytes_freed >= 0

    def test_load_after_evict(self):
        gpu_index, _res, xb = _make_small_gpu_ivfflat()
        engine = _make_engine_around_gpu_index(gpu_index, xb)

        engine.evict_lists([0, 1])
        assert not faiss.is_list_on_gpu(gpu_index, 0)

        result = engine.load_lists([0, 1])
        assert faiss.is_list_on_gpu(gpu_index, 0)
        assert faiss.is_list_on_gpu(gpu_index, 1)

    def test_evict_load_search_roundtrip(self):
        gpu_index, _res, xb = _make_small_gpu_ivfflat(d=32, nb=2000, nlist=20)
        engine = _make_engine_around_gpu_index(gpu_index, xb)

        xq = xb[:5].copy()
        k = 5
        _, I0 = gpu_index.search(xq, k)

        engine.evict_lists([0, 1, 2, 3, 4])
        engine.load_lists([0, 1, 2, 3, 4])

        _, I2 = gpu_index.search(xq, k)
        assert np.array_equal(I0, I2), "Results after evict+load must match baseline"

    @pytest.mark.skipif(
        not hasattr(faiss, "rebalance_ivf_lists"),
        reason="rebalance_ivf_lists not available",
    )
    def test_rebalance_returns_stats(self):
        gpu_index, _res, xb = _make_small_gpu_ivfflat()
        engine = _make_engine_around_gpu_index(gpu_index, xb)

        results = engine.rebalance(target_fraction=0.5)
        # engine.rebalance returns a list of dicts (one per shard)
        assert isinstance(results, list)
        for r in results:
            assert "lists_evicted" in r
            assert "lists_fetched" in r
