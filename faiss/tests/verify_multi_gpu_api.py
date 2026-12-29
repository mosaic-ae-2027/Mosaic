#!/usr/bin/env python3
"""
Verification script for multi-GPU Faiss APIs.
Run this independently to check if the Faiss build has all required features.
"""
import sys
import faiss
import numpy as np


def check_api_availability():
    print("=" * 60)
    print("Faiss API Availability Check")
    print("=" * 60)

    # Basic GPU support
    print(f"\n[1] Basic GPU Support")
    print(f"    faiss.get_num_gpus() = {faiss.get_num_gpus()}")
    print(f"    hasattr(faiss, 'StandardGpuResources') = {hasattr(faiss, 'StandardGpuResources')}")

    # Multi-GPU cloner
    print(f"\n[2] Multi-GPU Cloner")
    print(f"    hasattr(faiss, 'index_cpu_to_gpu_multiple_py') = {hasattr(faiss, 'index_cpu_to_gpu_multiple_py')}")
    print(f"    hasattr(faiss, 'GpuMultipleClonerOptions') = {hasattr(faiss, 'GpuMultipleClonerOptions')}")

    # IndexShardsIVF support
    print(f"\n[3] IndexShardsIVF Support")
    print(f"    hasattr(faiss, 'IndexShardsIVF') = {hasattr(faiss, 'IndexShardsIVF')}")
    print(f"    hasattr(faiss, 'downcast_index') = {hasattr(faiss, 'downcast_index')}")

    # GPU eviction APIs
    print(f"\n[4] GPU Eviction APIs")
    print(f"    hasattr(faiss, 'is_list_on_gpu') = {hasattr(faiss, 'is_list_on_gpu')}")
    print(f"    hasattr(faiss, 'load_ivf_lists') = {hasattr(faiss, 'load_ivf_lists')}")
    print(f"    hasattr(faiss, 'evict_ivf_lists') = {hasattr(faiss, 'evict_ivf_lists')}")
    print(f"    hasattr(faiss, 'get_evicted_lists') = {hasattr(faiss, 'get_evicted_lists')}")
    print(f"    hasattr(faiss, 'get_list_data_sizes') = {hasattr(faiss, 'get_list_data_sizes')}")

    # Pool stats APIs
    print(f"\n[5] Pool Stats APIs")
    if hasattr(faiss, 'StandardGpuResources'):
        res = faiss.StandardGpuResources()
        print(f"    hasattr(res, 'getPreallocPoolStatsForDevice') = {hasattr(res, 'getPreallocPoolStatsForDevice')}")
        print(f"    hasattr(res, 'setDeviceMemoryReservation') = {hasattr(res, 'setDeviceMemoryReservation')}")
    else:
        print(f"    StandardGpuResources not available")

    # Auto-fetch APIs
    print(f"\n[6] Auto-Fetch APIs")
    print(f"    hasattr(faiss, 'IvfListMissPolicy_AutoFetch') = {hasattr(faiss, 'IvfListMissPolicy_AutoFetch')}")
    print(f"    hasattr(faiss, 'set_auto_fetch') = {hasattr(faiss, 'set_auto_fetch')}")
    print(f"    hasattr(faiss, 'is_auto_fetch_enabled') = {hasattr(faiss, 'is_auto_fetch_enabled')}")

    # CpuOffload APIs
    print(f"\n[7] CpuOffload APIs")
    print(f"    hasattr(faiss, 'IvfListMissPolicy_CpuOffload') = {hasattr(faiss, 'IvfListMissPolicy_CpuOffload')}")
    print(f"    hasattr(faiss, 'build_sharded_ivfflat_cpu_offload_index') = {hasattr(faiss, 'build_sharded_ivfflat_cpu_offload_index')}")

    # init_ivf_lists_from_cpu
    print(f"\n[8] IVF List Init API")
    print(f"    hasattr(faiss, 'init_ivf_lists_from_cpu') = {hasattr(faiss, 'init_ivf_lists_from_cpu')}")

    print("\n" + "=" * 60)


def test_multi_gpu_index_structure():
    """Test that multi-GPU index has correct structure."""
    print("\n" + "=" * 60)
    print("Multi-GPU Index Structure Test")
    print("=" * 60)

    ngpu = faiss.get_num_gpus()
    if ngpu < 2:
        print(f"SKIP: Need >= 2 GPUs, found {ngpu}")
        return

    # Build a small CPU index
    d = 32
    nb = 1000
    nlist = 64
    rng = np.random.RandomState(123)
    xb = rng.random((nb, d)).astype('float32')

    quantizer = faiss.IndexFlatL2(d)
    cpu_index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    cpu_index.train(xb)
    cpu_index.add(xb)

    # Create multi-GPU index
    res_list = [faiss.StandardGpuResources() for _ in range(2)]
    co = faiss.GpuMultipleClonerOptions()
    co.shard = True
    co.shard_type = 5
    co.common_ivf_quantizer = True

    gpu_index = faiss.index_cpu_to_gpu_multiple_py(res_list, cpu_index, co, [0, 1])

    print(f"\n[1] Index Type")
    print(f"    type(gpu_index) = {type(gpu_index).__name__}")
    print(f"    gpu_index.__class__.__mro__ = {gpu_index.__class__.__mro__}")

    print(f"\n[2] IndexShardsIVF Methods")
    print(f"    hasattr(gpu_index, 'count') = {hasattr(gpu_index, 'count')}")
    print(f"    hasattr(gpu_index, 'at') = {hasattr(gpu_index, 'at')}")
    print(f"    hasattr(gpu_index, 'nlist') = {hasattr(gpu_index, 'nlist')}")
    print(f"    hasattr(gpu_index, 'quantizer') = {hasattr(gpu_index, 'quantizer')}")

    if hasattr(gpu_index, 'count'):
        print(f"    gpu_index.count() = {gpu_index.count()}")

    print(f"\n[3] Eviction Methods on IndexShardsIVF")
    print(f"    hasattr(gpu_index, 'isListOnGpu') = {hasattr(gpu_index, 'isListOnGpu')}")
    print(f"    hasattr(gpu_index, 'loadCentroidToGpu') = {hasattr(gpu_index, 'loadCentroidToGpu')}")
    print(f"    hasattr(gpu_index, 'evictCentroidToCpu') = {hasattr(gpu_index, 'evictCentroidToCpu')}")

    print(f"\n[4] Shard Inspection")
    if hasattr(gpu_index, 'count') and hasattr(gpu_index, 'at'):
        n_shards = int(gpu_index.count())
        for i in range(n_shards):
            shard = faiss.downcast_index(gpu_index.at(i))
            print(f"    Shard {i}:")
            print(f"      type = {type(shard).__name__}")
            print(f"      has isListOnGpu = {hasattr(shard, 'isListOnGpu')}")
            print(f"      has loadCentroidToGpu = {hasattr(shard, 'loadCentroidToGpu')}")
            print(f"      has evictCentroidToCpu = {hasattr(shard, 'evictCentroidToCpu')}")
            print(f"      has setMissPolicy = {hasattr(shard, 'setMissPolicy')}")
            print(f"      has nlist = {hasattr(shard, 'nlist')}")
            if hasattr(shard, 'nlist'):
                print(f"      nlist = {shard.nlist}")

    print(f"\n[5] Pool Stats")
    for i, res in enumerate(res_list):
        print(f"    Resource {i}:")
        print(f"      has getPreallocPoolStatsForDevice = {hasattr(res, 'getPreallocPoolStatsForDevice')}")
        if hasattr(res, 'getPreallocPoolStatsForDevice'):
            try:
                stats = res.getPreallocPoolStatsForDevice(i)
                print(f"      totalBytes = {stats.totalBytes}")
                print(f"      freeBytes = {stats.freeBytes}")
                print(f"      reservedBytes = {stats.reservedBytes}")
            except Exception as e:
                print(f"      ERROR: {e}")

    print("\n" + "=" * 60)


def test_real_index_loading():
    """Test loading the actual index file used in production."""
    print("\n" + "=" * 60)
    print("Real Index Loading Test")
    print("=" * 60)

    index_path = "/share_data/public_data/browsecomp-plus-ivf-rebuilt/e5_IVF2048,Flat.index"

    import os
    if not os.path.exists(index_path):
        print(f"SKIP: Index file not found: {index_path}")
        return

    print(f"\n[1] Loading CPU index from {index_path}")
    cpu_index = faiss.read_index(index_path)
    print(f"    CPU index loaded: ntotal={cpu_index.ntotal}, nlist={getattr(cpu_index, 'nlist', 'N/A')}")

    ngpu = faiss.get_num_gpus()
    if ngpu < 2:
        print(f"SKIP: Need >= 2 GPUs for multi-GPU test, found {ngpu}")
        return

    print(f"\n[2] Creating multi-GPU index")
    devices = [0, 1]
    res_list = [faiss.StandardGpuResources() for _ in devices]

    # Set pool size
    pool_size = 40 * 1024 * 1024 * 1024  # 40GB
    for res in res_list:
        if hasattr(res, 'setDeviceMemoryReservation'):
            res.setDeviceMemoryReservation(pool_size)

    co = faiss.GpuMultipleClonerOptions()
    co.shard = True
    co.shard_type = 5
    co.common_ivf_quantizer = True

    gpu_index = faiss.index_cpu_to_gpu_multiple_py(res_list, cpu_index, co, devices)
    print(f"    GPU index created: type = {type(gpu_index).__name__}")

    print(f"\n[3] Checking index structure")
    print(f"    hasattr(gpu_index, 'count') = {hasattr(gpu_index, 'count')}")
    print(f"    hasattr(gpu_index, 'at') = {hasattr(gpu_index, 'at')}")

    if hasattr(gpu_index, 'count') and hasattr(gpu_index, 'at'):
        n_shards = int(gpu_index.count())
        print(f"    Shard count: {n_shards}")

        for i in range(n_shards):
            shard = faiss.downcast_index(gpu_index.at(i))
            print(f"\n    Shard {i}:")
            print(f"      type = {type(shard).__name__}")
            print(f"      has isListOnGpu = {hasattr(shard, 'isListOnGpu')}")
            print(f"      has loadCentroidToGpu = {hasattr(shard, 'loadCentroidToGpu')}")
            print(f"      has evictCentroidToCpu = {hasattr(shard, 'evictCentroidToCpu')}")
            print(f"      has setMissPolicy = {hasattr(shard, 'setMissPolicy')}")
            if hasattr(shard, 'nlist'):
                print(f"      nlist = {shard.nlist}")

    print(f"\n[4] Checking pool stats")
    for i, (res, dev) in enumerate(zip(res_list, devices)):
        if hasattr(res, 'getPreallocPoolStatsForDevice'):
            try:
                stats = res.getPreallocPoolStatsForDevice(dev)
                pool_gb = stats.totalBytes / (1024**3)
                free_gb = stats.freeBytes / (1024**3)
                print(f"    GPU {dev}: pool={pool_gb:.2f} GB, free={free_gb:.2f} GB, chunks={stats.chunkCount}")
            except Exception as e:
                print(f"    GPU {dev}: ERROR - {e}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    check_api_availability()
    test_multi_gpu_index_structure()
    test_real_index_loading()
