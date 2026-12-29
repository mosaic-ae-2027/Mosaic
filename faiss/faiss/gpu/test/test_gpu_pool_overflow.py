"""Tests for GPU pool overflow fallback and zero-reservation pool.

Requires GPU hardware. Covers:
- poolEnabled_ with setDeviceMemoryReservation(0)
- tempMem overflow fallback (pool → cudaMalloc)
- Search correctness under overflow
"""
import gc
import os
import struct
import time

import numpy as np
import pytest

import faiss

pytestmark = pytest.mark.skipif(
    faiss.get_num_gpus() < 1, reason="No GPU available"
)

MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# N1: setDeviceMemoryReservation(0) creates pool infrastructure
# ---------------------------------------------------------------------------

class TestPoolZeroReservation:

    def test_zero_reservation_creates_shm(self):
        """setDeviceMemoryReservation(0) must create MemInfo SHM."""
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        res.setDeviceMemoryReservation(0)
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = 0
        cfg.use_cuvs = False
        index = faiss.GpuIndexFlatL2(res, 64, cfg)
        time.sleep(0.15)

        shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
        assert os.path.exists(shm_path), \
            "MemInfo SHM must exist even with zero reservation"

        with open(shm_path, "rb") as f:
            data = f.read(24)
        total, used, prealloc = struct.unpack("qqq", data)
        # total should be >= 0 (reservedBytes from tempMem, even if 0)
        assert total >= 0, f"total_size={total} should be non-negative"

        del index, res
        gc.collect()

    def test_zero_reservation_allows_budget_expansion(self):
        """Empty pool can be expanded via SHM budget write."""
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        res.setDeviceMemoryReservation(0)
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = 0
        cfg.use_cuvs = False
        index = faiss.GpuIndexFlatL2(res, 64, cfg)
        time.sleep(0.15)

        shm_path = "/dev/shm/faiss_gpu_pool_meminfo_0"
        with open(shm_path, "rb") as f:
            initial_total = struct.unpack("qqq", f.read(24))[0]

        # Write expanded budget (add 64 MiB)
        new_budget = initial_total + 32 * MIB
        with open(shm_path, "r+b") as f:
            f.write(struct.pack("q", new_budget))

        # Wait for poll loop to process (10ms interval + margin)
        time.sleep(0.3)

        with open(shm_path, "rb") as f:
            actual_total = struct.unpack("qqq", f.read(24))[0]
        assert actual_total > initial_total, \
            f"Pool should have expanded: {actual_total} > {initial_total}"

        del index, res
        gc.collect()


# ---------------------------------------------------------------------------
# N2: tempMem overflow fallback
# ---------------------------------------------------------------------------

class TestTempMemOverflow:

    def test_overflow_search_succeeds_with_zero_tempmem(self):
        """setTempMemory(0) forces overflow; search must still succeed."""
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        res.setDeviceMemoryReservation(64 * MIB)
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = 0
        cfg.use_cuvs = False
        index = faiss.GpuIndexFlatL2(res, 128, cfg)

        xb = np.random.random((1000, 128)).astype("float32")
        index.add(xb)
        xq = np.random.random((10, 128)).astype("float32")
        D, I = index.search(xq, 5)

        assert D.shape == (10, 5)
        assert I.shape == (10, 5)
        assert np.all(I >= 0), "All indices should be valid"

        del index, res
        gc.collect()

    def test_overflow_results_match_cpu(self):
        """Overflow path must produce correct search results vs CPU baseline."""
        d, nb, nq, k = 128, 5000, 10, 5
        np.random.seed(42)
        xb = np.random.random((nb, d)).astype("float32")
        xq = np.random.random((nq, d)).astype("float32")

        # CPU baseline
        cpu_index = faiss.IndexFlatL2(d)
        cpu_index.add(xb)
        D_cpu, I_cpu = cpu_index.search(xq, k)

        # GPU with zero temp mem (forces overflow)
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        res.setDeviceMemoryReservation(64 * MIB)
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = 0
        cfg.use_cuvs = False
        gpu_index = faiss.GpuIndexFlatL2(res, d, cfg)
        gpu_index.add(xb)
        D_gpu, I_gpu = gpu_index.search(xq, k)

        np.testing.assert_array_equal(I_gpu, I_cpu)
        np.testing.assert_allclose(D_gpu, D_cpu, rtol=1e-4)

        del gpu_index, res
        gc.collect()
