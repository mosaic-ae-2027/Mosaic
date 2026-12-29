#!/usr/bin/env python3
"""Run one fresh-process four-GPU Faiss microbenchmark point."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import threading
import time
import traceback
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping

import numpy as np


GIB = 1024 ** 3
RUNNER_VERSION = "uam.faiss-microbench-point.v7"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _digest_ids(values: Iterable[int]) -> str:
    return _sha256_json(sorted(set(int(x) for x in values)))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _summary(values: Iterable[float]) -> dict[str, Any]:
    rows = [float(x) for x in values]
    return {
        "count": len(rows),
        "mean": float(np.mean(rows)) if rows else None,
        "p50": _percentile(rows, 50),
        "p90": _percentile(rows, 90),
        "p99": _percentile(rows, 99),
        "min": min(rows) if rows else None,
        "max": max(rows) if rows else None,
    }


def _run_text(command: list[str]) -> str:
    try:
        return subprocess.run(
            command, check=True, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=30,
        ).stdout.strip()
    except Exception:
        return ""


def _gpu_inventory() -> list[dict[str, Any]]:
    output = _run_text([
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    rows = []
    for line in output.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 6:
            continue
        rows.append({
            "index": int(fields[0]),
            "uuid": fields[1],
            "name": fields[2],
            "memory_total_mib": int(fields[3]),
            "memory_used_mib": int(fields[4]),
            "utilization_gpu_percent": int(fields[5]),
        })
    return rows


class _SystemSampler:
    def __init__(self, output: Path, interval_s: float = 1.0):
        self._output = output
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._phase = "not_started"
        self._phase_lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def set_phase(self, phase: str) -> None:
        with self._phase_lock:
            self._phase = phase

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=max(5.0, self._interval_s * 3))

    def _loop(self) -> None:
        self._output.parent.mkdir(parents=True, exist_ok=True)
        process = None
        try:
            import psutil  # type: ignore
            process = psutil.Process(os.getpid())
            process.cpu_percent(None)
        except Exception:
            psutil = None  # type: ignore
        with self._output.open("a", encoding="utf-8") as handle:
            while not self._stop.is_set():
                with self._phase_lock:
                    phase = self._phase
                row: dict[str, Any] = {
                    "wall_time": time.time(),
                    "monotonic_time": time.monotonic(),
                    "phase": phase,
                    "gpus": _gpu_inventory(),
                }
                if process is not None:
                    try:
                        memory = process.memory_info()
                        row["process"] = {
                            "cpu_percent": float(process.cpu_percent(None)),
                            "rss_bytes": int(memory.rss),
                            "vms_bytes": int(memory.vms),
                            "threads": int(process.num_threads()),
                        }
                        row["host_cpu_percent"] = float(psutil.cpu_percent(None))
                    except Exception:
                        pass
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                handle.flush()
                self._stop.wait(self._interval_s)


class _FrozenEncoder:
    mapping: dict[str, np.ndarray] = {}

    def __init__(self, *args: Any, **kwargs: Any):
        del args, kwargs

    def encode(
        self, query_list: str | list[str], batch_size: int = 64,
        is_query: bool = True,
    ) -> np.ndarray:
        del batch_size, is_query
        queries = [query_list] if isinstance(query_list, str) else list(query_list)
        try:
            return np.asarray(
                np.stack([self.mapping[item] for item in queries]),
                dtype=np.float32, order="C",
            )
        except KeyError as exc:
            raise KeyError(f"query is absent from frozen embedding table: {exc}") from exc


def _dummy_load_docs(corpus: Any, ids: Iterable[int]) -> list[dict[str, str]]:
    del corpus
    return [{"id": str(int(item))} for item in ids]


def _install_frozen_data_plane(embeddings_path: Path) -> dict[str, Any]:
    payload = np.load(embeddings_path, allow_pickle=False)
    queries = [str(x) for x in payload["queries"].tolist()]
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32, order="C")
    _FrozenEncoder.mapping = {
        query: embeddings[i].copy() for i, query in enumerate(queries)
    }

    import faiss.engine.engine as engine_module
    import faiss.ours.adapter as ours_adapter

    engine_module.STEncoder = _FrozenEncoder
    engine_module.Encoder = _FrozenEncoder
    engine_module.load_corpus = lambda _path: None
    engine_module.load_docs = _dummy_load_docs
    ours_adapter.load_docs = _dummy_load_docs
    return {"queries": queries, "embeddings": embeddings}


def _build_engine_config(
    config: Mapping[str, Any], run_dir: Path, *, policy: str, omp_threads: int,
):
    from faiss.engine.engine import FaissEnginConfig

    runtime = dict(config["runtime"])
    policy_cfg = dict(config[f"{policy}_policy"])
    kwargs: dict[str, Any] = {
        "index_type": "IVF4096,Flat",
        "index_path": config["artifacts"]["index_path"],
        "corpus_path": config["artifacts"]["corpus_path"],
        "retrieval_method": "e5",
        "retrieval_model_path": config["artifacts"]["model_path"],
        "retrieval_topk": int(runtime["topk"]),
        "retrieval_batch_size": int(runtime["retrieval_batch_size"]),
        "retrieval_query_max_length": 512,
        "retrieval_use_fp16": False,
        "retrieval_pooling_method": "mean",
        "return_embedding": False,
        "larger_topk": int(runtime["larger_topk"]),
        "use_sentence_transformer": True,
        "eviction_policy": runtime["eviction_policy"],
        "eviction_max_attempts": 10000,
        "nprobe": int(runtime["nprobe"]),
        "gpu_enabled": True,
        "gpu_ngpu": 4,
        "gpu_devices": list(runtime["gpu_devices"]),
        "gpu_shard": bool(runtime["gpu_shard"]),
        "gpu_shard_type": int(runtime["gpu_shard_type"]),
        "gpu_common_ivf_quantizer": bool(runtime["gpu_common_ivf_quantizer"]),
        "gpu_pool_size_bytes": int(config["workload"]["conditioning_per_device_gib"]) * GIB,
        "gpu_pool_chunk_size_bytes": int(runtime["gpu_pool_chunk_size_bytes"]),
        "gpu_temp_memory_bytes": int(runtime["gpu_temp_memory_bytes"]),
        "gpu_miss_policy": runtime["gpu_miss_policy"],
        "gpu_no_copy_evict": bool(runtime["gpu_no_copy_evict"]),
        "gpu_ivf_placement_strategy": runtime["gpu_ivf_placement_strategy"],
        "embedding_use_cpu": True,
        "embedding_tp_size": 1,
        "async_enabled": True,
        "async_scheduler_type": runtime["async_scheduler_type"],
        "async_max_batch_size": int(runtime["async_max_batch_size"]),
        "async_max_wait_ms": int(runtime["async_max_wait_ms"]),
        "async_step_interval_ms": int(runtime["async_step_interval_ms"]),
        "async_queue_size": 2048,
        "async_idle_sleep_s": float(runtime["async_idle_sleep_s"]),
        "async_trace_enabled": True,
        "async_trace_output_dir": str(run_dir / "traces"),
        "async_trace_basename": "request",
        "async_trace_buffer_size": 8192,
        "async_trace_flush_interval_s": 0.2,
        "schedule_profile_enabled": True,
        "schedule_profile_log_path": str(run_dir / "schedule_profile.jsonl"),
        "schedule_profile_buffer_size": 16384,
        "schedule_profile_flush_interval_s": 0.2,
        "observability_enabled": False,
        "socket_server_enabled": False,
        "activation_decay_interval": int(runtime["activation_decay_interval"]),
        "stable_swap_enabled": bool(runtime["stable_swap_enabled"]),
        "cpu_offload_omp_threads_per_shard": int(omp_threads),
        "cpu_offload_shard_threaded": bool(runtime["cpu_offload_shard_threaded"]),
        "cpu_offload_fastpath_enabled": bool(runtime["cpu_offload_fastpath_enabled"]),
        "cpu_offload_external_parallel_mode": int(runtime["cpu_offload_external_parallel_mode"]),
        "cpu_offload_min_gpu_probe_fraction": float(runtime["cpu_offload_min_gpu_probe_fraction"]),
        "cpu_offload_compact_mixed_enabled": bool(runtime["cpu_offload_compact_mixed_enabled"]),
        "cpu_offload_overlap_mixed_enabled": bool(runtime["cpu_offload_overlap_mixed_enabled"]),
        "cpu_offload_scratch_enabled": bool(runtime["cpu_offload_scratch_enabled"]),
        "cpu_offload_profiling_enabled": True,
        "cpu_offload_profile_log_path": str(run_dir / "cpu_offload_profile.jsonl"),
        "scale_profile_enabled": True,
        "scale_profile_log_path": str(run_dir / "scale_profile.jsonl"),
        "use_rwlock": bool(runtime["use_rwlock"]),
    }
    kwargs.update(policy_cfg)
    return FaissEnginConfig(**kwargs)


def _compact_layout(response: Mapping[str, Any]) -> dict[str, Any]:
    if response.get("status") != "success":
        raise RuntimeError(f"layout snapshot failed: {response}")
    raw = response["layout"]
    shards = []
    resident_ids: set[int] = set()
    resident_bytes_by_id: dict[str, int] = {}
    for shard_key in sorted((key for key in raw if key != "__meta__"), key=int):
        item = raw[shard_key]
        chunks = []
        shard_resident: set[int] = set()
        for chunk_index, chunk in enumerate(item.get("chunks", [])):
            list_ids = [int(x) for x in chunk.get("list_ids", [])]
            list_bytes = [int(x) for x in chunk.get("list_bytes", [])]
            pairs = sorted(zip(list_ids, list_bytes), key=lambda pair: pair[0])
            for list_id, byte_count in pairs:
                resident_ids.add(list_id)
                shard_resident.add(list_id)
                resident_bytes_by_id[str(list_id)] = byte_count
            chunks.append({
                "chunk_index": chunk_index,
                "total_bytes": int(chunk.get("total_bytes", 0)),
                "free_bytes": int(chunk.get("free_bytes", 0)),
                "max_contiguous_free_bytes": int(
                    chunk.get("max_contiguous_free_bytes", 0)
                ),
                "fresh_extent": bool(chunk.get("fresh_extent", False)),
                "list_bytes": [[lid, size] for lid, size in pairs],
                "activation_score": float(chunk.get("activation_score", 0.0)),
            })
        shards.append({
            "shard_id": int(shard_key),
            "device_id": int(item.get("device_id", shard_key)),
            "pool_total_bytes": int(item.get("pool_total_bytes", 0)),
            "pool_free_bytes": int(item.get("pool_free_bytes", 0)),
            "fixed_bytes": int(item.get("fixed_bytes", 0)),
            "resident_ids": sorted(shard_resident),
            "resident_digest": _digest_ids(shard_resident),
            "chunks": chunks,
        })
    stable = [{
        "shard_id": item["shard_id"],
        "device_id": item["device_id"],
        "pool_total_bytes": item["pool_total_bytes"],
        "pool_free_bytes": item["pool_free_bytes"],
        "chunks": item["chunks"],
    } for item in shards]
    return {
        "shards": shards,
        "resident_ids": sorted(resident_ids),
        "resident_count": len(resident_ids),
        "resident_digest": _digest_ids(resident_ids),
        "resident_bytes_by_id": resident_bytes_by_id,
        "layout_fingerprint": _sha256_json(stable),
        "pool_total_per_device_bytes": [item["pool_total_bytes"] for item in shards],
        "pool_total_aggregate_bytes": sum(item["pool_total_bytes"] for item in shards),
        "pool_used_aggregate_bytes": sum(
            item["pool_total_bytes"] - item["pool_free_bytes"] for item in shards
        ),
        "fixed_aggregate_bytes": sum(item["fixed_bytes"] for item in shards),
        "peer_access_matrix": raw.get("__meta__", {}).get("peer_access_matrix", []),
    }


def _activation_snapshot(control: Any, shard_count: int) -> dict[str, Any]:
    shards = []
    stable = []
    for shard_id in range(shard_count):
        response = control._cmd_get_activation_stats(shard_id)
        if response.get("status") != "success":
            raise RuntimeError(f"activation snapshot failed: {response}")
        rows = sorted(
            ({
                "list_id": int(item["list_id"]),
                "probe_count": int(item.get("probe_count", 0)),
                "load_count": int(item.get("load_count", 0)),
                "last_probe_ts": int(item.get("last_probe_ts", 0)),
            } for item in response.get("stats", [])),
            key=lambda item: item["list_id"],
        )
        shards.append({"shard_id": shard_id, "stats": rows})
        stable.append({"shard_id": shard_id, "stats": rows})
    return {
        "shards": shards,
        "fingerprint": _sha256_json(stable),
        "nonzero_probe_lists": sum(
            1 for shard in shards for item in shard["stats"]
            if item["probe_count"] > 0
        ),
    }


def _query_probes(engine: Any, embeddings: np.ndarray, nprobe: int) -> list[list[int]]:
    _, ids = engine.index.quantizer.search(
        np.asarray(embeddings, dtype=np.float32, order="C"), int(nprobe)
    )
    return [[int(x) for x in row if int(x) >= 0] for row in ids]


def _result_hash(result: Any) -> str:
    def ids(value: Any) -> Any:
        if isinstance(value, Mapping):
            return str(value.get("id", value))
        if isinstance(value, list):
            return [ids(item) for item in value]
        if isinstance(value, tuple):
            return ids(value[0])
        return str(value)
    return _sha256_json(ids(result))


def _submit_group(
    engine: Any, queries: list[str], *, session_id: str, source_id: str,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    futures = []
    for index, query in enumerate(queries):
        row: dict[str, Any] = {
            "index": index,
            "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "submit_ns": time.monotonic_ns(),
        }
        future = engine.search_async(
            query, num=5, return_score=False, source_id=source_id,
            session_id=session_id,
        )
        future.add_done_callback(
            lambda _future, target=row: target.update(
                {"complete_ns": time.monotonic_ns()}
            )
        )
        futures.append((future, row))
        rows.append(row)
    for future, row in futures:
        result = future.result(timeout=timeout_s)
        row["result_hash"] = _result_hash(result)
        row["latency_ms"] = (
            int(row["complete_ns"]) - int(row["submit_ns"])
        ) / 1e6
    return {
        "requests": rows,
        "latency_ms": _summary(row["latency_ms"] for row in rows),
        "result_hashes": [row["result_hash"] for row in rows],
    }


def _measure(
    engine: Any, queries: list[str], *, concurrency: int, count: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    begin_ns = time.monotonic_ns()
    for wave_start in range(0, count, concurrency):
        wave_count = min(concurrency, count - wave_start)
        pending = []
        for offset in range(wave_count):
            request_index = wave_start + offset
            query = queries[request_index % len(queries)]
            row: dict[str, Any] = {
                "request_index": request_index,
                "wave": wave_start // concurrency,
                "query_index": request_index % len(queries),
                "submit_ns": time.monotonic_ns(),
            }
            future = engine.search_async(
                query, num=5, return_score=False, source_id="measurement",
                session_id="measurement-target-live",
            )
            future.add_done_callback(
                lambda _future, target=row: target.update(
                    {"complete_ns": time.monotonic_ns()}
                )
            )
            pending.append((future, row))
            rows.append(row)
        for future, row in pending:
            result = future.result(timeout=timeout_s)
            row["result_hash"] = _result_hash(result)
            row["latency_ms"] = (
                int(row["complete_ns"]) - int(row["submit_ns"])
            ) / 1e6
    end_ns = max(int(row["complete_ns"]) for row in rows)
    wall_s = (end_ns - begin_ns) / 1e9
    return {
        "request_count": len(rows),
        "concurrency": concurrency,
        "wall_s": wall_s,
        "qps": len(rows) / wall_s,
        "client_e2e_ms": _summary(row["latency_ms"] for row in rows),
        "requests": rows,
        "unique_result_hashes": sorted(set(row["result_hash"] for row in rows)),
    }


def _read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _trace_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [
        row for row in rows if row.get("session_id") == "measurement-target-live"
    ]
    total_ms = [float(row["latency_us"]["total_us"]) / 1000 for row in measured]
    queue_ms = [float(row["latency_us"]["queue_wait_us"]) / 1000 for row in measured]
    search_ms = [
        float(row.get("batch_timing_us", {}).get("search_us", 0)) / 1000
        for row in measured
    ]
    lock_ms = [
        float(row.get("batch_timing_us", {}).get("search_lock_wait_us", 0)) / 1000
        for row in measured
    ]
    batch_sizes = [
        int(row.get("batch_timing_us", {}).get("batch_size", 0))
        for row in measured
    ]
    search_records = [row.get("search", {}) for row in measured]
    probe_count = sum(int(row.get("probe_count", 0)) for row in search_records)
    gpu_probe_count = sum(int(row.get("gpu_probe_count", 0)) for row in search_records)
    cpu_probe_count = sum(
        int(row.get("cpu_fallback_probe_count", 0)) for row in search_records
    )
    return {
        "all_trace_count": len(rows),
        "measurement_trace_count": len(measured),
        "total_ms": _summary(total_ms),
        "queue_ms": _summary(queue_ms),
        "server_search_ms": _summary(search_ms),
        "search_lock_wait_ms": _summary(lock_ms),
        "batch_size": _summary(batch_sizes),
        "probe_count": probe_count,
        "gpu_probe_count": gpu_probe_count,
        "cpu_fallback_probe_count": cpu_probe_count,
        "gpu_probe_fraction": gpu_probe_count / probe_count if probe_count else None,
    }


def _hit_metrics(
    probe_rows: list[list[int]], resident_ids: Iterable[int],
    bytes_by_id: Mapping[str, int], before_target_ids: Iterable[int],
) -> dict[str, Any]:
    resident = set(int(x) for x in resident_ids)
    before = set(int(x) for x in before_target_ids)
    probes = [int(x) for row in probe_rows for x in row]
    gpu_occurrences = sum(1 for list_id in probes if list_id in resident)
    total_bytes = sum(int(bytes_by_id.get(str(list_id), 0)) for list_id in probes)
    gpu_bytes = sum(
        int(bytes_by_id.get(str(list_id), 0))
        for list_id in probes if list_id in resident
    )
    target_unique = set(probes)
    return {
        "probe_occurrences": len(probes),
        "gpu_probe_occurrences": gpu_occurrences,
        "gpu_list_hit_rate": gpu_occurrences / len(probes) if probes else None,
        "probed_bytes": total_bytes,
        "gpu_probed_bytes": gpu_bytes,
        "gpu_byte_hit_rate": gpu_bytes / total_bytes if total_bytes else None,
        "target_unique_lists": len(target_unique),
        "target_resident_lists": len(target_unique & resident),
        "target_survival_rate": (
            len(target_unique & resident) / len(target_unique & before)
            if target_unique & before else None
        ),
        "lost_target_ids": sorted((target_unique & before) - resident),
    }


def _load_exact_union(
    engine: Any, control: Any, union_ids: list[int]
) -> dict[str, Any]:
    initial = _compact_layout(control._cmd_get_pool_layout())
    evictions = []
    empty = initial
    for pass_index in range(8):
        if empty["resident_count"] == 0:
            break
        before = empty
        responses = []
        for item in before["shards"]:
            ids = item["resident_ids"]
            if ids:
                responses.append({
                    "shard_id": item["shard_id"],
                    "response": control._cmd_evict_lists(item["shard_id"], ids),
                })
        empty = _compact_layout(control._cmd_get_pool_layout())
        evictions.append({
            "pass_index": pass_index,
            "before_resident_count": before["resident_count"],
            "after_resident_count": empty["resident_count"],
            "responses": responses,
        })
    if empty["resident_count"] != 0:
        raise RuntimeError(
            f"failed to reset pool to empty after {len(evictions)} passes: "
            f"{empty['resident_count']}"
        )

    union_set = set(union_ids)
    loads = []
    for shard_id, owned in enumerate(engine._list_ids_per_shard):
        shard_ids = sorted(union_set & set(int(x) for x in owned))
        response = control._cmd_load_lists(shard_id, shard_ids)
        loads.append({
            "shard_id": shard_id,
            "requested_count": len(shard_ids),
            "requested_digest": _digest_ids(shard_ids),
            "response": response,
        })
    loaded = _compact_layout(control._cmd_get_pool_layout())
    if set(loaded["resident_ids"]) != union_set:
        missing = sorted(union_set - set(loaded["resident_ids"]))
        extra = sorted(set(loaded["resident_ids"]) - union_set)
        raise RuntimeError(
            f"exact union load failed: missing={len(missing)} extra={len(extra)}"
        )
    return {
        "initial": initial,
        "evictions": evictions,
        "empty": empty,
        "loads": loads,
        "loaded": loaded,
    }




def _apply_policy_eviction_quota(
    engine: Any, control: Any, activation: Mapping[str, Any],
    layout: Mapping[str, Any], quota_bytes: int,
) -> dict[str, Any]:
    """Evict at least quota_bytes with the configured list-retention policy."""
    resident = set(int(x) for x in layout["resident_ids"])
    stats: dict[int, dict[str, int]] = {}
    for shard in activation["shards"]:
        for item in shard["stats"]:
            list_id = int(item["list_id"])
            if list_id in resident:
                stats[list_id] = {
                    "probe_count": int(item.get("probe_count", 0)),
                    "load_count": int(item.get("load_count", 0)),
                    "last_probe_ts": int(item.get("last_probe_ts", 0)),
                }
    policy = getattr(engine, "_cluster_policy", None)
    if policy is None:
        raise RuntimeError("configured cluster policy is unavailable")
    list_to_shard = {
        int(list_id): shard_id
        for shard_id, owned in enumerate(engine._list_ids_per_shard)
        for list_id in owned
    }
    protect_ids: set[int] = set()
    for method_name in ("_get_protect_set", "_merged_protect_set"):
        method = getattr(policy, method_name, None)
        if callable(method):
            protect_ids = set(int(x) for x in method())
            break

    evicted: list[dict[str, Any]] = []
    freed = 0
    while freed < int(quota_bytes):
        victim = policy.select_eviction_candidate(stats, set())
        if victim is None:
            raise RuntimeError(
                f"policy exhausted after {freed} of {quota_bytes} requested bytes"
            )
        victim = int(victim)
        shard_id = list_to_shard.get(victim)
        if shard_id is None:
            raise RuntimeError(f"policy returned unowned list {victim}")
        response = control._cmd_evict_lists(shard_id, [victim])
        actual = int(response.get("bytes_evicted", 0))
        if response.get("status") != "success" or actual <= 0:
            raise RuntimeError(
                f"policy eviction failed for list {victim}: {response}"
            )
        estimated = int(layout["resident_bytes_by_id"].get(str(victim), 0))
        evicted.append({
            "order": len(evicted),
            "list_id": victim,
            "shard_id": shard_id,
            "probe_count": stats[victim]["probe_count"],
            "protected_at_start": victim in protect_ids,
            "actual_bytes": actual,
            "layout_bytes": estimated,
        })
        freed += actual
        stats.pop(victim)

    return {
        "applied": True,
        "policy_class": type(policy).__name__,
        "requested_bytes": int(quota_bytes),
        "actual_bytes": int(freed),
        "overshoot_bytes": int(freed - quota_bytes),
        "evicted_count": len(evicted),
        "evicted_ids": [item["list_id"] for item in evicted],
        "evicted_digest": _digest_ids(item["list_id"] for item in evicted),
        "protect_count_at_start": len(protect_ids),
        "protect_digest_at_start": _digest_ids(protect_ids),
        "evictions": evicted,
    }


def _resize_pool_capacity(
    devices: Iterable[int], target_bytes: int, timeout_ms: int = 120000,
) -> dict[str, Any]:
    """Apply one symmetric pool capacity to every device in parallel.

    This deliberately measures the native pool shrink only. The socket
    set_budget command additionally runs a hotness rebalance with a reserve
    derived from the pre-shrink free space; that would make reserve and
    rebalance policy hidden variables in this budget microbenchmark.
    """
    from faiss.gpu_pool_controller import GpuPoolController, ResizeStatus

    device_ids = [int(device) for device in devices]

    def resize(device: int) -> dict[str, Any]:
        with GpuPoolController(device) as ctrl:
            before = ctrl.query(timeout_ms=int(timeout_ms))
            result = ctrl.shrink(int(target_bytes), timeout_ms=int(timeout_ms))
            after = ctrl.read_ctrl_block()
        return {
            "device_id": device,
            "before": {
                "status": int(before["status"]),
                "actual_size_bytes": int(before["actual_size"]),
                "available_bytes": int(before["available"]),
            },
            "result": {
                "status": int(result["status"]),
                "status_name": ResizeStatus(result["status"]).name,
                "actual_size_bytes": int(result["actual_size"]),
                "available_bytes": int(result["available"]),
                "error": str(result.get("error", "")),
            },
            "after": {
                "status": int(after.status),
                "status_name": after.status.name,
                "target_size_bytes": int(after.target_size_bytes),
                "actual_size_bytes": int(after.actual_size_bytes),
                "available_bytes": int(after.available_bytes),
                "error": str(after.error_msg),
            },
        }

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(device_ids), thread_name_prefix="pool-resize"
    ) as executor:
        rows = list(executor.map(resize, device_ids))
    rows.sort(key=lambda row: row["device_id"])
    ok_statuses = {int(ResizeStatus.SUCCESS), int(ResizeStatus.PARTIAL)}
    return {
        "control": "parallel_native_gpu_pool_controller",
        "scope": "capacity_only_no_socket_hotness_rebalance",
        "requested_per_device_bytes": int(target_bytes),
        "devices": rows,
        "n_ok": sum(
            row["result"]["status"] in ok_statuses
            and row["after"]["actual_size_bytes"] == int(target_bytes)
            for row in rows
        ),
    }


def _runtime_identity(config_path: Path, inputs: Path) -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    return {
        "runner_version": RUNNER_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_head": _run_text(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "git_status_sha256": _sha256_json(
            _run_text(["git", "-C", str(root), "status", "--porcelain=v1"])
        ),
        "config_sha256": _sha256_file(config_path),
        "inputs_sha256": _sha256_file(inputs / "workload.json"),
        "embeddings_sha256": _sha256_file(inputs / "embeddings.npz"),
        "gpu_inventory_before": _gpu_inventory(),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config.resolve()
    config = _load_json(config_path)
    inputs = args.inputs.resolve()
    workload = _load_json(inputs / "workload.json")
    run_dir = args.output_dir.resolve() / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "traces").mkdir()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(run_dir / "runner.log"), logging.StreamHandler()],
    )

    aggregate_gib = int(args.budget_aggregate_gib)
    gpu_count = int(config["hardware"]["gpu_count"])
    if aggregate_gib % gpu_count:
        raise ValueError("aggregate budget must divide evenly across GPUs")
    per_device_gib = aggregate_gib // gpu_count
    expected_pairs = dict(zip(
        config["scan"]["aggregate_budget_gib"],
        config["scan"]["per_device_budget_gib"], strict=True,
    ))
    if expected_pairs.get(aggregate_gib) != per_device_gib:
        raise ValueError("budget is outside the frozen scan")
    if args.policy not in {"ours", "naive"}:
        raise ValueError(args.policy)

    data_plane = _install_frozen_data_plane(inputs / "embeddings.npz")
    query_to_embedding = {
        query: data_plane["embeddings"][i]
        for i, query in enumerate(data_plane["queries"])
    }
    target_queries = list(workload["target"]["queries"])
    interference_queries = list(workload["interference"]["queries"])
    target_embeddings = np.stack([query_to_embedding[q] for q in target_queries])
    interference_embeddings = np.stack(
        [query_to_embedding[q] for q in interference_queries]
    )
    union_ids = [int(x) for x in workload["resident_union"]["probe_ids"]]

    runtime_identity = _runtime_identity(config_path, inputs)
    point_config = {
        "run_id": args.run_id,
        "kind": args.kind,
        "policy": args.policy,
        "aggregate_budget_gib": aggregate_gib,
        "per_device_budget_gib": per_device_gib,
        "concurrency": int(args.concurrency),
        "omp_threads_per_shard": int(args.omp_threads),
        "replicate": int(args.replicate),
        "runtime": config["runtime"],
        "policy_config": config[f"{args.policy}_policy"],
    }
    (run_dir / "point_config.json").write_text(
        json.dumps(point_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    import faiss
    from faiss.engine.engine import FaissEngine
    from faiss.engine.faiss_socket_server import FaissSocketServer

    engine = None
    sampler = _SystemSampler(run_dir / "system_samples.jsonl")
    stages: dict[str, Any] = {}
    error = None
    begin_ns = time.monotonic_ns()
    try:
        sampler.set_phase("engine_init")
        sampler.start()
        engine_config = _build_engine_config(
            config, run_dir, policy=args.policy, omp_threads=args.omp_threads
        )
        engine = FaissEngine(engine_config)
        control = FaissSocketServer(engine, component_name=f"bench-{args.run_id}")
        stages["engine"] = {
            "gpu_devices": list(engine._gpu_device_ids),
            "shard_count": len(list(engine._iter_gpu_ivf_shards())),
            "omp_max_threads": int(faiss.omp_get_max_threads()),
            "index_ntotal": int(engine._cpu_index.ntotal),
            "index_nlist": int(engine._cpu_index.nlist),
            "index_dimension": int(engine._cpu_index.d),
            "ours_stats_initial": engine.get_ours_stats(),
        }

        target_probes = _query_probes(engine, target_embeddings, config["runtime"]["nprobe"])
        interference_probes = _query_probes(
            engine, interference_embeddings, config["runtime"]["nprobe"]
        )
        observed_target = sorted(set(x for row in target_probes for x in row))
        observed_union = sorted(
            set(observed_target) | set(x for row in interference_probes for x in row)
        )
        stages["probe_validation"] = {
            "target_per_query": target_probes,
            "interference_per_query": interference_probes,
            "target_unique_count": len(observed_target),
            "target_digest": _digest_ids(observed_target),
            "union_unique_count": len(observed_union),
            "union_digest": _digest_ids(observed_union),
            "frozen_target_digest": workload["target"]["probe_digest"],
            "frozen_union_digest": workload["resident_union"]["probe_digest"],
        }
        if set(observed_union) != set(union_ids):
            raise RuntimeError(
                "four-GPU quantizer probes do not match the frozen resident union"
            )

        sampler.set_phase("exact_union_load")
        stages["exact_union"] = _load_exact_union(engine, control, union_ids)
        preloaded = stages["exact_union"]["loaded"]

        sampler.set_phase("conditioning_target")
        stages["conditioning_target"] = _submit_group(
            engine, target_queries, session_id="conditioning-target-live",
            source_id="conditioning-target",
        )
        sampler.set_phase("conditioning_interference")
        interference_runs = []
        for repetition in range(int(config["workload"]["interference_repetitions"])):
            interference_runs.append(_submit_group(
                engine, interference_queries,
                session_id="conditioning-interference-completed",
                source_id=f"conditioning-interference-{repetition}",
            ))
        stages["conditioning_interference"] = {
            "repetitions": len(interference_runs),
            "request_count": sum(
                item["latency_ms"]["count"] for item in interference_runs
            ),
            "latency_ms": _summary(
                row["latency_ms"]
                for item in interference_runs for row in item["requests"]
            ),
            "result_hashes": sorted(set(
                digest for item in interference_runs
                for digest in item["result_hashes"]
            )),
        }

        sampler.set_phase("pre_budget_snapshot")
        stages["pre_budget"] = {
            "layout": _compact_layout(control._cmd_get_pool_layout()),
            "activation": _activation_snapshot(control, gpu_count),
            "global_stats": control._cmd_get_global_stats(),
        }
        stages["pre_budget"]["combined_fingerprint"] = _sha256_json({
            "layout": stages["pre_budget"]["layout"]["layout_fingerprint"],
            "activation": stages["pre_budget"]["activation"]["fingerprint"],
        })


        policy_quota_bytes = int(
            float(config["scan"]["policy_logical_evict_gib"]) * GIB
        )
        if args.kind == "policy":
            sampler.set_phase("policy_intervention")
            stages["policy_intervention"] = _apply_policy_eviction_quota(
                engine,
                control,
                stages["pre_budget"]["activation"],
                stages["pre_budget"]["layout"],
                policy_quota_bytes,
            )
        else:
            stages["policy_intervention"] = {
                "applied": False,
                "requested_bytes": policy_quota_bytes,
                "reason": "policy-only intervention",
            }

        sampler.set_phase("budget_transition")
        transition_begin_ns = time.monotonic_ns()
        transition = _resize_pool_capacity(
            engine._gpu_device_ids, per_device_gib * GIB, timeout_ms=120000
        )
        transition_end_ns = time.monotonic_ns()
        stages["budget_transition"] = {
            "duration_ms": (transition_end_ns - transition_begin_ns) / 1e6,
            "requested_per_device_bytes": per_device_gib * GIB,
            "requested_aggregate_bytes": aggregate_gib * GIB,
            "response": transition,
        }

        sampler.set_phase("post_budget_snapshot")
        stages["post_budget"] = {
            "layout": _compact_layout(control._cmd_get_pool_layout()),
            "activation": _activation_snapshot(control, gpu_count),
            "global_stats": control._cmd_get_global_stats(),
        }
        stages["hit_metrics"] = _hit_metrics(
            target_probes,
            stages["post_budget"]["layout"]["resident_ids"],
            preloaded["resident_bytes_by_id"],
            preloaded["resident_ids"],
        )

        sampler.set_phase("postcheck")
        stages["postcheck"] = _submit_group(
            engine, target_queries, session_id="postcheck-target",
            source_id="postcheck",
        )
        sampler.set_phase("measurement")
        stages["measurement"] = _measure(
            engine, target_queries, concurrency=int(args.concurrency),
            count=int(config["workload"]["measurement_requests"]),
        )
        sampler.set_phase("final_snapshot")
        stages["final"] = {
            "layout": _compact_layout(control._cmd_get_pool_layout()),
            "activation": _activation_snapshot(control, gpu_count),
            "ours_stats": engine.get_ours_stats(),
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logging.exception("point failed")
        (run_dir / "exception.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
    finally:
        sampler.set_phase("shutdown")
        if engine is not None:
            try:
                engine.shutdown_async(drain=True)
            except Exception:
                logging.exception("async shutdown failed")
        sampler.stop()

    trace_rows = _read_jsonl(sorted((run_dir / "traces").glob("*.jsonl")))
    stages["trace_summary"] = _trace_summary(trace_rows)
    if trace_rows:
        (run_dir / "request_traces_compact.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in trace_rows),
            encoding="utf-8",
        )

    transition_response = stages.get("budget_transition", {}).get("response", {})
    post_layout = stages.get("post_budget", {}).get("layout", {})
    final_layout = stages.get("final", {}).get("layout", {})
    pre_target_hashes = stages.get("conditioning_target", {}).get("result_hashes", [])
    post_target_hashes = stages.get("postcheck", {}).get("result_hashes", [])
    requested_per_device = per_device_gib * GIB
    actual_per_device = post_layout.get("pool_total_per_device_bytes", [])
    gates = {
        "four_gpus_visible_and_used": (
            len(runtime_identity["gpu_inventory_before"]) == 4
            and stages.get("engine", {}).get("gpu_devices") == [0, 1, 2, 3]
            and stages.get("engine", {}).get("shard_count") == 4
        ),
        "omp_applied": stages.get("engine", {}).get("omp_max_threads") == int(args.omp_threads),
        "probe_identity_exact": (
            stages.get("probe_validation", {}).get("target_digest")
            == workload["target"]["probe_digest"]
            and stages.get("probe_validation", {}).get("union_digest")
            == workload["resident_union"]["probe_digest"]
        ),
        "exact_union_loaded": (
            stages.get("exact_union", {}).get("loaded", {}).get("resident_digest")
            == workload["resident_union"]["probe_digest"]
        ),
        "conditioning_complete": (
            stages.get("conditioning_interference", {}).get("repetitions")
            == int(config["workload"]["interference_repetitions"])
        ),
        "pre_budget_fingerprint_complete": bool(
            stages.get("pre_budget", {}).get("combined_fingerprint")
        ),
        "policy_intervention_complete": (
            args.kind != "policy"
            or (
                stages.get("policy_intervention", {}).get("applied") is True
                and int(stages["policy_intervention"]["actual_bytes"])
                >= int(stages["policy_intervention"]["requested_bytes"])
                and int(stages["policy_intervention"]["evicted_count"]) > 0
            )
        ),
        "budget_capacity_transition_complete": (
            transition_response.get("control")
            == "parallel_native_gpu_pool_controller"
            and len(transition_response.get("devices", [])) == 4
            and (
                transition_response.get("n_ok") == 4
                or (
                    aggregate_gib == 0
                    and all(
                        row.get("result", {}).get("status_name")
                        in {"SUCCESS", "PARTIAL"}
                        and row.get("after", {}).get("target_size_bytes") == 0
                        for row in transition_response.get("devices", [])
                    )
                )
            )
        ),
        "budget_target_reached_or_cpu_only_floor_accounted": (
            len(actual_per_device) == 4
            and (
                all(int(x) == requested_per_device for x in actual_per_device)
                or (aggregate_gib == 0 and post_layout.get("resident_count") == 0)
            )
        ),
        "target_results_present": bool(pre_target_hashes)
        and bool(post_target_hashes),
        "measurement_complete": (
            stages.get("measurement", {}).get("request_count")
            == int(config["workload"]["measurement_requests"])
        ),
        "trace_complete": (
            stages.get("trace_summary", {}).get("measurement_trace_count")
            == int(config["workload"]["measurement_requests"])
        ),
        "probe_accounting_complete": (
            stages.get("trace_summary", {}).get("probe_count")
            == int(config["workload"]["measurement_requests"])
            * int(config["runtime"]["nprobe"])
        ),
        "measurement_residency_stable": (
            post_layout.get("resident_digest") == final_layout.get("resident_digest")
        ),
        "zero_budget_is_exact_ivf_cpu_only": (
            aggregate_gib != 0
            or (
                post_layout.get("resident_count") == 0
                and final_layout.get("resident_count") == 0
                and all(
                    row.get("after", {}).get("target_size_bytes") == 0
                    for row in transition_response.get("devices", [])
                )
                and stages.get("hit_metrics", {}).get("gpu_list_hit_rate") == 0.0
                and stages.get("hit_metrics", {}).get("gpu_byte_hit_rate") == 0.0
                and stages.get("trace_summary", {}).get("gpu_probe_count") == 0
                and stages.get("trace_summary", {}).get(
                    "cpu_fallback_probe_count"
                ) == stages.get("trace_summary", {}).get("probe_count")
            )
        ),
    }
    report = {
        "schema_version": "uam.faiss-microbench-point-report.v1",
        "runner_version": RUNNER_VERSION,
        "run_id": args.run_id,
        "kind": args.kind,
        "policy": args.policy,
        "budget": {
            "aggregate_gib": aggregate_gib,
            "per_device_gib": per_device_gib,
            "ivf_residency_mode": (
                "cpu_only" if aggregate_gib == 0 else "hybrid_gpu_cpu"
            ),
            "requested_aggregate_bytes": aggregate_gib * GIB,
            "requested_per_device_bytes": per_device_gib * GIB,
        },
        "concurrency": int(args.concurrency),
        "omp_threads_per_shard": int(args.omp_threads),
        "replicate": int(args.replicate),
        "runtime_identity": runtime_identity,
        "duration_s": (time.monotonic_ns() - begin_ns) / 1e9,
        "stages": stages,
        "gates": gates,
        "valid": error is None and all(gates.values()),
        "error": error,
        "paper_performance_evidence": False,
    }
    report_path = run_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "run_id": args.run_id,
        "report": str(report_path),
        "valid": report["valid"],
        "error": error,
        "qps": stages.get("measurement", {}).get("qps"),
        "gpu_list_hit_rate": stages.get("hit_metrics", {}).get("gpu_list_hit_rate"),
    }, indent=2, sort_keys=True))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path, default=root / "config" / "experiment.json")
    parser.add_argument("--inputs", type=Path, default=root / "inputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--kind", choices=["smoke", "omp", "budget", "policy", "concurrency"], required=True)
    parser.add_argument("--policy", choices=["ours", "naive"], required=True)
    parser.add_argument("--budget-aggregate-gib", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--omp-threads", type=int, required=True)
    parser.add_argument("--replicate", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    raise SystemExit(0 if result["valid"] else 1)

