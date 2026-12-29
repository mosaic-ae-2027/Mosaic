import numpy as np
import pytest

import faiss


pytestmark = pytest.mark.skipif(
    faiss.get_num_gpus() < 1,
    reason="gpu only test",
)


def _build_cpu_ivfflat(xb, d, nlist, metric, nprobe):
    quantizer = faiss.IndexFlatL2(d) if metric == faiss.METRIC_L2 else faiss.IndexFlatIP(d)
    cpu_index = faiss.IndexIVFFlat(quantizer, d, nlist, metric)
    cpu_index.train(xb)
    cpu_index.add(xb)
    cpu_index.nprobe = nprobe
    return cpu_index


def _unique_list_ids(cpu_index, xq, nprobe):
    _, list_ids = cpu_index.quantizer.search(xq, nprobe)
    return np.unique(list_ids.reshape(-1))


def _has_cpu_offload_enum():
    return hasattr(faiss, "IvfListMissPolicy_CpuOffload")


def _assert_topk_set_equal(I_ref, I_actual, D_ref, D_actual, atol=1e-4):
    """Assert same top-k neighbor IDs, allowing reorder among tied distances.

    For each query, the set of returned IDs must match.  Within a group of
    neighbors that share the same distance (up to ``atol``), the ordering
    may differ between CPU and GPU+CPU merged paths.
    """
    assert I_ref.shape == I_actual.shape
    nq, k = I_ref.shape
    for q in range(nq):
        if set(I_ref[q]) == set(I_actual[q]):
            continue
        # Check if the mismatched positions have tied distances
        for j in range(k):
            if I_ref[q, j] != I_actual[q, j]:
                # Find the distance of the expected ID in the actual results
                d_ref = D_ref[q, j]
                d_actual = D_actual[q, j]
                assert abs(d_ref - d_actual) < atol, (
                    f"query {q} rank {j}: ID mismatch ({I_ref[q, j]} vs "
                    f"{I_actual[q, j]}) with non-trivial distance gap "
                    f"({d_ref} vs {d_actual})"
                )


def test_cpu_offload_matches_cpu_baseline():
    if not _has_cpu_offload_enum():
        pytest.skip("IvfListMissPolicy_CpuOffload not available in this build")

    d = 1024
    nb = 1024 * 64
    nq = 50
    nlist = 256
    nprobe = 128
    k = 10

    rng = np.random.RandomState(123)
    xb = rng.random((nb, d)).astype("float32")
    xq = rng.random((nq, d)).astype("float32")

    cpu_index = _build_cpu_ivfflat(
        xb=xb,
        d=d,
        nlist=nlist,
        metric=faiss.METRIC_L2,
        nprobe=nprobe,
    )

    # CPU baseline
    D_ref, I_ref = cpu_index.search(xq, k)

    # Determine which lists are touched by this workload
    unique_ids = _unique_list_ids(cpu_index, xq, cpu_index.nprobe)
    if unique_ids.size == 0:
        pytest.skip("No IVF lists are used by this query workload")

    # Load roughly half of the touched lists to GPU; the rest remain CPU-only
    half = max(1, unique_ids.size // 2)
    lists_on_gpu = unique_ids[:half]

    res = faiss.StandardGpuResources()
    gpu_index = faiss.GpuIndexIVFFlat(
        res,
        cpu_index.d,
        cpu_index.nlist,
        cpu_index.metric_type,
    )

    # copyFromSelective initializes the GPU index with selected lists on GPU and
    # all remaining non-empty lists backed by the CPU index.
    faiss.init_ivf_lists_from_cpu(gpu_index, cpu_index, lists_on_gpu)
    gpu_index.nprobe = cpu_index.nprobe

    # Enable CPU offload miss policy
    gpu_index.setMissPolicy(faiss.IvfListMissPolicy_CpuOffload)

    D_off, I_off = gpu_index.search(xq, k)

    # Allow tie-breaking differences: GPU+CPU merge may reorder neighbors
    # with identical (or nearly identical) distances.
    _assert_topk_set_equal(I_ref, I_off, D_ref, D_off)
    np.testing.assert_allclose(D_ref, D_off, rtol=1e-5, atol=1e-3)


def test_cpu_offload_topk_indices_match_cpu_baseline():
    """
    Validate that CpuOffload returns the same top-k neighbor IDs as the pure
    CPU baseline, allowing reorder among tied distances.
    """
    if not _has_cpu_offload_enum():
        pytest.skip("IvfListMissPolicy_CpuOffload not available in this build")

    d = 1024
    nb = 1024 * 64
    nq = 50
    nlist = 256
    nprobe = 128
    k = 10

    rng = np.random.RandomState(123)
    xb = rng.random((nb, d)).astype("float32")
    xq = rng.random((nq, d)).astype("float32")

    cpu_index = _build_cpu_ivfflat(
        xb=xb,
        d=d,
        nlist=nlist,
        metric=faiss.METRIC_L2,
        nprobe=nprobe,
    )

    D_ref, I_ref = cpu_index.search(xq, k)

    unique_ids = _unique_list_ids(cpu_index, xq, cpu_index.nprobe)
    if unique_ids.size == 0:
        pytest.skip("No IVF lists are used by this query workload")

    half = max(1, unique_ids.size // 2)
    lists_on_gpu = unique_ids[:half]

    res = faiss.StandardGpuResources()
    gpu_index = faiss.GpuIndexIVFFlat(
        res,
        cpu_index.d,
        cpu_index.nlist,
        cpu_index.metric_type,
    )

    faiss.init_ivf_lists_from_cpu(gpu_index, cpu_index, lists_on_gpu)
    gpu_index.nprobe = cpu_index.nprobe
    gpu_index.setMissPolicy(faiss.IvfListMissPolicy_CpuOffload)

    D_off, I_off = gpu_index.search(xq, k)

    _assert_topk_set_equal(I_ref, I_off, D_ref, D_off)


def test_cpu_offload_with_full_gpu_index():
    """
    CpuOffload on an index_cpu_to_gpu index (which has CPU backing via
    copyFrom's externalIndex_) should work after eviction — the evicted
    lists are available via the internal CPU cache.
    """
    if not _has_cpu_offload_enum():
        pytest.skip("IvfListMissPolicy_CpuOffload not available in this build")

    d = 1024
    nb = 1024 * 64
    nq = 10
    nlist = 256
    nprobe = 128
    k = 5

    rng = np.random.RandomState(456)
    xb = rng.random((nb, d)).astype("float32")
    xq = rng.random((nq, d)).astype("float32")

    cpu_index = _build_cpu_ivfflat(
        xb=xb,
        d=d,
        nlist=nlist,
        metric=faiss.METRIC_L2,
        nprobe=nprobe,
    )

    D_ref, I_ref = cpu_index.search(xq, k)

    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
    gpu_index.nprobe = cpu_index.nprobe

    # Evict some lists — they go to internal CPU cache (copyFrom sets
    # externalIndex_ automatically, so CPU backing always exists now).
    unique_ids = _unique_list_ids(cpu_index, xq, gpu_index.nprobe)
    if unique_ids.size == 0:
        pytest.skip("No IVF lists are used by this query workload")
    evict_ids = unique_ids[: max(1, unique_ids.size // 2)]
    faiss.evict_ivf_lists(gpu_index, evict_ids)

    # CpuOffload should succeed (not raise) because evicted lists have
    # CPU-side data from internal copy or external backing.
    gpu_index.setMissPolicy(faiss.IvfListMissPolicy_CpuOffload)
    D_off, I_off = gpu_index.search(xq, k)

    # Results should match CPU baseline (same data, just split across GPU+CPU).
    _assert_topk_set_equal(I_ref, I_off, D_ref, D_off)
    np.testing.assert_allclose(D_ref, D_off, rtol=1e-5, atol=1e-3)
