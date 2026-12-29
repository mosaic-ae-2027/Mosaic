"""
Data migration correctness tests for Faiss GPU IVF eviction/loading/rebalance.

Verifies that evict→search→load→search roundtrips preserve exact results,
rebalance respects frequency/recency ordering, pool eviction strategies
(LRU/LFU) produce correct victim selection, and auto-fetch restores accuracy.

GPU required; skipped gracefully when unavailable.
"""

import numpy as np
import pytest

import faiss

pytestmark = pytest.mark.skipif(
    faiss.get_num_gpus() < 1,
    reason="gpu only test",
)

# ---------------------------------------------------------------------------
# Helpers (reused patterns from faiss/gpu/test/test_ivfflat_evict_load.py)
# ---------------------------------------------------------------------------

def _build_cpu_ivfflat(xb, d, nlist, nprobe, metric=faiss.METRIC_L2):
    quantizer = faiss.IndexFlatL2(d)
    cpu_index = faiss.IndexIVFFlat(quantizer, d, nlist, metric)
    cpu_index.train(xb)
    cpu_index.add(xb)
    cpu_index.nprobe = nprobe
    return cpu_index


def _to_gpu(cpu_index, device=0):
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, device, cpu_index)
    gpu_index.nprobe = cpu_index.nprobe
    return gpu_index, res


def _touched_lists(cpu_index, xq, nprobe):
    """Return unique IVF list IDs probed by *xq*."""
    _, ids = cpu_index.quantizer.search(xq, nprobe)
    return np.unique(ids.reshape(-1))


def _recall_at_k(I_ref, I_test, k):
    """Fraction of top-k reference results found in test results."""
    assert I_ref.shape == I_test.shape
    n = I_ref.shape[0]
    hits = 0
    for i in range(n):
        hits += len(set(I_ref[i, :k].tolist()) & set(I_test[i, :k].tolist()))
    return hits / (n * k)


def _gpu_resident_set(gpu_index, nlist):
    """Return the set of list IDs currently on GPU."""
    return {i for i in range(nlist) if faiss.is_list_on_gpu(gpu_index, i)}


# ---------------------------------------------------------------------------
# Correctness: evict/load roundtrip
# ---------------------------------------------------------------------------

class TestEvictLoadRoundtrip:
    """Evict touched lists, reload, verify results match baseline exactly."""

    D, NB, NQ, NLIST, K = 128, 10_000, 20, 100, 10

    def _setup_index(self, nprobe):
        rng = np.random.RandomState(42)
        xb = rng.random((self.NB, self.D)).astype("float32")
        xq = xb[: self.NQ].copy()
        cpu = _build_cpu_ivfflat(xb, self.D, self.NLIST, nprobe)
        gpu, res = _to_gpu(cpu)
        return cpu, gpu, res, xq

    def test_exact_match(self):
        cpu, gpu, _res, xq = self._setup_index(nprobe=4)

        D0, I0 = gpu.search(xq, self.K)

        lists = _touched_lists(cpu, xq, gpu.nprobe)
        faiss.evict_ivf_lists(gpu, lists)

        # Results should change
        _, I1 = gpu.search(xq, self.K)
        assert not np.array_equal(I0, I1), "Expected changed results after eviction"

        faiss.load_ivf_lists(gpu, lists)

        D2, I2 = gpu.search(xq, self.K)
        assert np.array_equal(I0, I2), "Results after reload must match baseline"
        np.testing.assert_allclose(D0, D2, atol=1e-5)

    @pytest.mark.parametrize("nprobe", [1, 4, 16])
    def test_parametrized_nprobe(self, nprobe):
        cpu, gpu, _res, xq = self._setup_index(nprobe)

        D0, I0 = gpu.search(xq, self.K)
        lists = _touched_lists(cpu, xq, nprobe)

        faiss.evict_ivf_lists(gpu, lists)
        faiss.load_ivf_lists(gpu, lists)

        D2, I2 = gpu.search(xq, self.K)
        assert np.array_equal(I0, I2)
        np.testing.assert_allclose(D0, D2, atol=1e-5)


# ---------------------------------------------------------------------------
# Correctness: rebalance
# ---------------------------------------------------------------------------

class TestRebalance:

    D, NB, NQ, NLIST, K, NPROBE = 64, 10_000, 30, 100, 10, 4

    def _setup(self):
        rng = np.random.RandomState(123)
        xb = rng.random((self.NB, self.D)).astype("float32")
        xq = rng.random((self.NQ, self.D)).astype("float32")
        cpu = _build_cpu_ivfflat(xb, self.D, self.NLIST, self.NPROBE)
        gpu, res = _to_gpu(cpu)
        return cpu, gpu, res, xb, xq

    @pytest.mark.skipif(
        not hasattr(faiss, "rebalance_ivf_lists"),
        reason="rebalance_ivf_lists not available",
    )
    @pytest.mark.skipif(
        not hasattr(faiss, "GpuIndexIVFFlat_RebalanceOptions"),
        reason="RebalanceOptions not exposed by SWIG; rebalance params ignored",
    )
    def test_preserves_search_accuracy(self):
        cpu, gpu, _res, _xb, xq = self._setup()

        _, I_baseline = gpu.search(xq, self.K)

        # Evict ~50 % of lists to simulate memory pressure
        all_lists = list(range(self.NLIST))
        evict_ids = np.array(all_lists[: self.NLIST // 2], dtype=np.int64)
        faiss.evict_ivf_lists(gpu, evict_ids)

        stats = faiss.rebalance_ivf_lists(
            gpu,
            target_gpu_fill_fraction=0.8,
            sort_by_frequency=True,
        )

        assert "lists_evicted" in stats
        assert "lists_fetched" in stats
        assert stats["actual_gpu_fill_fraction"] <= 0.81  # small tolerance

        _, I_after = gpu.search(xq, self.K)
        recall = _recall_at_k(I_baseline, I_after, self.K)
        assert recall >= 0.8, f"recall@{self.K}={recall:.2f} too low after rebalance"

    @pytest.mark.skipif(
        not hasattr(faiss, "rebalance_ivf_lists"),
        reason="rebalance_ivf_lists not available",
    )
    @pytest.mark.skipif(
        not hasattr(faiss, "GpuIndexIVFFlat_RebalanceOptions"),
        reason="RebalanceOptions not exposed by SWIG; rebalance params ignored",
    )
    def test_frequency_vs_recency(self):
        """Frequency sort keeps frequently-probed lists; recency sort keeps recently-probed lists."""
        cpu, gpu, _res, _xb, xq = self._setup()

        # Workload A: touch lists via xq[0:10] repeated → builds frequency
        for _ in range(5):
            gpu.search(xq[:10], self.K)
        lists_a = set(_touched_lists(cpu, xq[:10], self.NPROBE).tolist())

        # Workload B: touch lists via xq[20:30] once → sets recency
        gpu.search(xq[20:30], self.K)
        lists_b = set(_touched_lists(cpu, xq[20:30], self.NPROBE).tolist())

        # Evict everything, then rebalance with tight budget
        all_ids = np.arange(self.NLIST, dtype=np.int64)
        faiss.evict_ivf_lists(gpu, all_ids)

        # Frequency sort
        faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.3, sort_by_frequency=True)
        on_gpu_freq = _gpu_resident_set(gpu, self.NLIST)

        faiss.evict_ivf_lists(gpu, np.array(list(on_gpu_freq), dtype=np.int64))

        # Recency sort
        faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.3, sort_by_frequency=False)
        on_gpu_rec = _gpu_resident_set(gpu, self.NLIST)

        # Frequency sort should favour lists_a; recency sort should favour lists_b
        freq_overlap_a = len(on_gpu_freq & lists_a)
        freq_overlap_b = len(on_gpu_freq & lists_b)
        rec_overlap_a = len(on_gpu_rec & lists_a)
        rec_overlap_b = len(on_gpu_rec & lists_b)

        assert freq_overlap_a >= freq_overlap_b, (
            f"Frequency sort should prefer A over B: "
            f"A={freq_overlap_a}, B={freq_overlap_b}"
        )
        assert rec_overlap_b >= rec_overlap_a, (
            f"Recency sort should prefer B over A: "
            f"B={rec_overlap_b}, A={rec_overlap_a}"
        )


# ---------------------------------------------------------------------------
# Correctness: PoolEvictionStrategy
# ---------------------------------------------------------------------------

class TestPoolEvictionStrategy:
    """Verify C++ PoolEvictionStrategy (LRU=1, LFU=2) produces correct ordering."""

    D, NB, NQ, NLIST, K, NPROBE = 64, 10_000, 20, 80, 5, 4

    def _setup(self):
        rng = np.random.RandomState(77)
        xb = rng.random((self.NB, self.D)).astype("float32")
        xq_a = rng.random((self.NQ, self.D)).astype("float32")
        xq_b = rng.random((self.NQ, self.D)).astype("float32")
        cpu = _build_cpu_ivfflat(xb, self.D, self.NLIST, self.NPROBE)
        gpu, res = _to_gpu(cpu)
        return cpu, gpu, res, xq_a, xq_b

    @pytest.mark.skipif(
        not hasattr(faiss, "rebalance_ivf_lists"),
        reason="rebalance_ivf_lists not available",
    )
    @pytest.mark.skipif(
        not hasattr(faiss, "GpuIndexIVFFlat_RebalanceOptions"),
        reason="RebalanceOptions not exposed by SWIG; rebalance params ignored",
    )
    def test_lru(self):
        cpu, gpu, _res, xq_a, xq_b = self._setup()
        gpu.setPoolEvictionStrategy(1)  # LRU

        # Search A first (becomes "old"), then B (becomes "recent")
        gpu.search(xq_a, self.K)
        lists_a = set(_touched_lists(cpu, xq_a, self.NPROBE).tolist())

        gpu.search(xq_b, self.K)
        lists_b = set(_touched_lists(cpu, xq_b, self.NPROBE).tolist())

        # Rebalance with tight budget forces eviction of cold (old) lists
        faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.4)
        on_gpu = _gpu_resident_set(gpu, self.NLIST)

        # LRU: recently-accessed lists_b should survive more than old lists_a
        b_survived = len(on_gpu & lists_b)
        a_survived = len(on_gpu & lists_a)
        assert b_survived >= a_survived, (
            f"LRU: recent set B should survive >= old set A: "
            f"B={b_survived}, A={a_survived}"
        )

    @pytest.mark.skipif(
        not hasattr(faiss, "rebalance_ivf_lists"),
        reason="rebalance_ivf_lists not available",
    )
    @pytest.mark.skipif(
        not hasattr(faiss, "GpuIndexIVFFlat_RebalanceOptions"),
        reason="RebalanceOptions not exposed by SWIG; rebalance params ignored",
    )
    def test_lfu(self):
        cpu, gpu, _res, xq_a, xq_b = self._setup()
        gpu.setPoolEvictionStrategy(2)  # LFU

        # Search A many times (high frequency), B once (low frequency)
        for _ in range(10):
            gpu.search(xq_a, self.K)
        gpu.search(xq_b, self.K)

        lists_a = set(_touched_lists(cpu, xq_a, self.NPROBE).tolist())
        lists_b = set(_touched_lists(cpu, xq_b, self.NPROBE).tolist())

        faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.4)
        on_gpu = _gpu_resident_set(gpu, self.NLIST)

        # LFU: high-frequency A should survive more than low-frequency B
        a_survived = len(on_gpu & lists_a)
        b_survived = len(on_gpu & lists_b)
        assert a_survived >= b_survived, (
            f"LFU: frequent set A should survive >= infrequent set B: "
            f"A={a_survived}, B={b_survived}"
        )


# ---------------------------------------------------------------------------
# Correctness: auto-fetch after eviction
# ---------------------------------------------------------------------------

def test_auto_fetch_correctness_after_eviction():
    d, nb, nq, nlist, k, nprobe = 64, 5_000, 10, 50, 5, 5

    rng = np.random.RandomState(999)
    xb = rng.random((nb, d)).astype("float32")
    xq = rng.random((nq, d)).astype("float32")

    cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
    gpu, _res = _to_gpu(cpu)

    _, I_baseline = gpu.search(xq, k)

    # Evict half the lists
    lists = _touched_lists(cpu, xq, nprobe)
    half = lists[: len(lists) // 2]
    faiss.evict_ivf_lists(gpu, half)

    # Enable auto-fetch (missPolicy = AutoFetch)
    faiss.set_auto_fetch(gpu, True)
    faiss.reset_auto_fetch_stats(gpu)

    _, I_af = gpu.search(xq, k)

    stats = faiss.get_auto_fetch_stats(gpu)
    assert stats["total_lists_fetched"] > 0, "Expected auto-fetch to trigger"

    assert np.array_equal(I_baseline, I_af), (
        "Auto-fetch search must match baseline"
    )

    faiss.set_auto_fetch(gpu, False)


# ---------------------------------------------------------------------------
# Correctness: auto_fetch + eviction_policy coexistence
# ---------------------------------------------------------------------------

class TestAutoFetchWithEvictionPolicy:
    """Verify auto_fetch and eviction_policy can coexist in FaissEngine config."""

    def test_engine_accepts_both_policies(self):
        """FaissEngine should not raise when both eviction_policy and
        gpu_miss_policy='auto_fetch' are configured."""
        from faiss.engine.engine import FaissEnginConfig

        # Just verify the config can be constructed without error
        config = FaissEnginConfig(
            index_type="IVFFlat",
            index_path="",
            corpus_path="",
            retrieval_method="test",
            retrieval_topk=10,
            retrieval_batch_size=32,
            retrieval_query_max_length=512,
            retrieval_use_fp16=False,
            retrieval_pooling_method="mean",
            return_embedding=False,
            larger_topk=20,
            use_sentence_transformer=False,
            eviction_policy="lru",
            eviction_max_attempts=64,
            nprobe=4,
            gpu_miss_policy="auto_fetch",
        )
        # Key assertion: both fields set without conflict
        assert config.eviction_policy == "lru"
        assert config.gpu_miss_policy == "auto_fetch"

    def test_pool_eviction_strategy_set_from_python(self):
        """setPoolEvictionStrategy is callable from Python and accepts LRU/LFU."""
        d, nlist, nprobe = 64, 8, 2
        xb = np.random.randn(256, d).astype("f")
        cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
        gpu, _res = _to_gpu(cpu)

        # LRU = 1
        gpu.setPoolEvictionStrategy(1)
        assert gpu.getPoolEvictionStrategy() == 1

        # LFU = 2
        gpu.setPoolEvictionStrategy(2)
        assert gpu.getPoolEvictionStrategy() == 2
