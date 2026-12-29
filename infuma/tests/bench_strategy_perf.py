"""
Performance benchmarks for eviction strategies, rebalance, and Python tracker.

Outputs matplotlib PNG charts. Can be run as:
  python -m pytest infuma/tests/bench_strategy_perf.py -s
  python infuma/tests/bench_strategy_perf.py [--output-dir DIR]

GPU benchmarks skip gracefully when unavailable.
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Lazy imports (avoid crash if faiss not built with GPU)
# ---------------------------------------------------------------------------

try:
    import faiss
    _HAS_GPU = faiss.get_num_gpus() > 0
except Exception:
    _HAS_GPU = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_cpu_ivfflat(xb, d, nlist, nprobe):
    quantizer = faiss.IndexFlatL2(d)
    cpu = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    cpu.train(xb)
    cpu.add(xb)
    cpu.nprobe = nprobe
    return cpu


def _to_gpu(cpu_index, device=0):
    res = faiss.StandardGpuResources()
    gpu = faiss.index_cpu_to_gpu(res, device, cpu_index)
    gpu.nprobe = cpu_index.nprobe
    return gpu, res


def _touched_lists(cpu_index, xq, nprobe):
    _, ids = cpu_index.quantizer.search(xq, nprobe)
    return np.unique(ids.reshape(-1))


def _recall_at_k(I_ref, I_test, k):
    n = I_ref.shape[0]
    hits = sum(
        len(set(I_ref[i, :k].tolist()) & set(I_test[i, :k].tolist()))
        for i in range(n)
    )
    return hits / (n * k)


def _stats_summary(times):
    arr = np.array(times)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p50": float(np.median(arr)),
        "p99": float(np.percentile(arr, 99)),
    }


# ---------------------------------------------------------------------------
# Benchmark 1: Evict/Load throughput
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_GPU, reason="gpu only benchmark")
@pytest.mark.parametrize("evict_count", [10, 50, 100])
def test_bench_evict_load_throughput(evict_count):
    d, nb, nlist, nprobe = 64, 20_000, 200, 4
    rng = np.random.RandomState(42)
    xb = rng.random((nb, d)).astype("float32")

    cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
    gpu, _res = _to_gpu(cpu)

    list_ids = np.arange(min(evict_count, nlist), dtype=np.int64)

    # Warm up
    gpu.search(xb[:10], 5)

    # Evict
    t0 = time.perf_counter()
    faiss.evict_ivf_lists(gpu, list_ids)
    evict_time = time.perf_counter() - t0

    # Load
    t0 = time.perf_counter()
    faiss.load_ivf_lists(gpu, list_ids)
    load_time = time.perf_counter() - t0

    print(f"\n[evict_count={evict_count}] evict={evict_time*1000:.1f}ms, "
          f"load={load_time*1000:.1f}ms, "
          f"evict_tput={evict_count/evict_time:.0f} lists/s, "
          f"load_tput={evict_count/load_time:.0f} lists/s")


# ---------------------------------------------------------------------------
# Benchmark 2: Pool eviction strategy → search quality
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_GPU, reason="gpu only benchmark")
@pytest.mark.skipif(
    not (_HAS_GPU and hasattr(faiss, "rebalance_ivf_lists")),
    reason="rebalance_ivf_lists not available",
)
@pytest.mark.parametrize("strategy_id,strategy_name", [
    (0, "Random"), (1, "LRU"), (2, "LFU"),
])
def test_bench_strategy_search_quality(strategy_id, strategy_name):
    d, nb, nlist, k, nprobe = 64, 10_000, 80, 10, 4
    rng = np.random.RandomState(55)
    xb = rng.random((nb, d)).astype("float32")
    xq_hot = rng.random((20, d)).astype("float32")
    xq_cold = rng.random((20, d)).astype("float32")

    cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
    gpu, _res = _to_gpu(cpu)
    gpu.setPoolEvictionStrategy(strategy_id)

    # Baseline
    _, I_baseline = gpu.search(xq_hot, k)

    # Build hot workload
    for _ in range(10):
        gpu.search(xq_hot, k)
    # Touch cold workload once
    gpu.search(xq_cold, k)

    # Force tight budget → eviction
    faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.4)

    # Measure recall on hot queries after eviction
    _, I_after = gpu.search(xq_hot, k)
    recall = _recall_at_k(I_baseline, I_after, k)

    # Measure search latency
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        gpu.search(xq_hot, k)
        times.append(time.perf_counter() - t0)

    s = _stats_summary(times)
    print(f"\n[{strategy_name}] recall@{k}={recall:.3f}, "
          f"latency_ms: mean={s['mean']*1000:.2f}, p99={s['p99']*1000:.2f}")


# ---------------------------------------------------------------------------
# Benchmark 3: Rebalance latency vs index size
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_GPU, reason="gpu only benchmark")
@pytest.mark.skipif(
    not (_HAS_GPU and hasattr(faiss, "rebalance_ivf_lists")),
    reason="rebalance_ivf_lists not available",
)
@pytest.mark.parametrize("nb", [10_000, 50_000])
def test_bench_rebalance_latency(nb):
    d, nlist, nprobe = 64, 100, 4
    rng = np.random.RandomState(99)
    xb = rng.random((nb, d)).astype("float32")

    cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
    gpu, _res = _to_gpu(cpu)

    # Warm up
    xq = rng.random((10, d)).astype("float32")
    gpu.search(xq, 5)

    # Evict half
    faiss.evict_ivf_lists(gpu, np.arange(nlist // 2, dtype=np.int64))

    t0 = time.perf_counter()
    stats = faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.8)
    elapsed = time.perf_counter() - t0

    print(f"\n[nb={nb}] rebalance={elapsed*1000:.1f}ms, "
          f"fetched={stats['lists_fetched']}, evicted={stats['lists_evicted']}")


# ---------------------------------------------------------------------------
# Benchmark 4: Python EvictionTracker throughput (no GPU)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["lru", "fifo", "lfu"])
@pytest.mark.parametrize("n_lists", [100, 1000, 5000])
def test_bench_tracker_throughput(policy, n_lists):
    _engine_mod = pytest.importorskip(
        "faiss.engine.engine",
        reason="faiss.engine requires transformers",
    )
    _EvictionTracker = _engine_mod._EvictionTracker

    tracker = _EvictionTracker(policy)

    # Setup: load all lists
    for lid in range(n_lists):
        tracker.record_loaded(lid)

    # Benchmark: cycles of record_access + pop_victim
    rng = np.random.RandomState(42)
    n_ops = 1000
    access_batch = 10

    t0 = time.perf_counter()
    for _ in range(n_ops):
        ids = rng.randint(0, n_lists, size=access_batch).tolist()
        tracker.record_access(ids)
        v = tracker.pop_victim(protected=set())
        if v is not None:
            tracker.record_loaded(v)  # re-insert to keep pool full
    elapsed = time.perf_counter() - t0

    ops_per_sec = n_ops / elapsed
    print(f"\n[{policy}, n={n_lists}] {ops_per_sec:.0f} ops/s, "
          f"total={elapsed*1000:.1f}ms")


# ---------------------------------------------------------------------------
# Visualization (standalone mode)
# ---------------------------------------------------------------------------

def _run_and_plot(output_dir):
    """Run benchmarks and generate PNG charts."""
    if not _HAS_MPL:
        print("matplotlib not available, skipping plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    # --- Tracker throughput chart ---
    try:
        from faiss.engine.engine import _EvictionTracker
    except ImportError:
        print("faiss.engine not available (needs transformers), skipping tracker plot")
        return

    policies = ["lru", "fifo", "lfu"]
    sizes = [100, 1000, 5000]
    results = defaultdict(dict)
    rng = np.random.RandomState(42)

    for policy in policies:
        for n in sizes:
            tracker = _EvictionTracker(policy)
            for lid in range(n):
                tracker.record_loaded(lid)

            t0 = time.perf_counter()
            for _ in range(1000):
                ids = rng.randint(0, n, size=10).tolist()
                tracker.record_access(ids)
                v = tracker.pop_victim(protected=set())
                if v is not None:
                    tracker.record_loaded(v)
            results[policy][n] = 1000 / (time.perf_counter() - t0)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(sizes))
    width = 0.25
    for i, policy in enumerate(policies):
        vals = [results[policy][n] for n in sizes]
        ax.bar(x + i * width, vals, width, label=policy.upper())

    ax.set_xlabel("Number of IVF lists")
    ax.set_ylabel("Operations / second")
    ax.set_title("Python EvictionTracker Throughput")
    ax.set_xticks(x + width)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "tracker_throughput.png"), dpi=150)
    plt.close(fig)
    print(f"Saved {output_dir}/tracker_throughput.png")

    # --- GPU benchmarks (if available) ---
    if not _HAS_GPU:
        print("No GPU available, skipping GPU benchmark plots")
        return

    if not hasattr(faiss, "rebalance_ivf_lists"):
        print("rebalance_ivf_lists not available, skipping strategy plots")
        return

    # Strategy recall comparison
    d, nb, nlist, k, nprobe = 64, 10_000, 80, 10, 4
    xb = rng.random((nb, d)).astype("float32")
    xq_hot = rng.random((20, d)).astype("float32")
    xq_cold = rng.random((20, d)).astype("float32")

    strategy_recalls = {}
    strategy_latencies = {}
    for sid, sname in [(0, "Random"), (1, "LRU"), (2, "LFU")]:
        cpu = _build_cpu_ivfflat(xb, d, nlist, nprobe)
        gpu, _res = _to_gpu(cpu)
        gpu.setPoolEvictionStrategy(sid)

        _, I_base = gpu.search(xq_hot, k)
        for _ in range(10):
            gpu.search(xq_hot, k)
        gpu.search(xq_cold, k)

        faiss.rebalance_ivf_lists(gpu, target_gpu_fill_fraction=0.4)
        _, I_after = gpu.search(xq_hot, k)
        strategy_recalls[sname] = _recall_at_k(I_base, I_after, k)

        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            gpu.search(xq_hot, k)
            times.append((time.perf_counter() - t0) * 1000)
        strategy_latencies[sname] = times

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    names = list(strategy_recalls.keys())
    recalls = [strategy_recalls[n] for n in names]
    ax1.bar(names, recalls, color=["#e74c3c", "#3498db", "#2ecc71"])
    ax1.set_ylabel(f"Recall@{k}")
    ax1.set_title("Eviction Strategy: Search Quality")
    ax1.set_ylim(0, 1.05)

    ax2.boxplot(
        [strategy_latencies[n] for n in names],
        labels=names,
    )
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Eviction Strategy: Search Latency")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "strategy_recall_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"Saved {output_dir}/strategy_recall_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks with visualization")
    parser.add_argument("--output-dir", default=".", help="Directory for PNG output")
    args = parser.parse_args()
    _run_and_plot(args.output_dir)
