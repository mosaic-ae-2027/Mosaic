#!/usr/bin/env python3
"""Run one fresh-process retrieval-trace or resize-overhead V2 point."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


V2_ROOT = Path(__file__).resolve().parent
MICROBENCH_ROOT = V2_ROOT.parent
if str(MICROBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(MICROBENCH_ROOT))

from run_point import (  # noqa: E402
    _activation_snapshot,
    _compact_layout,
    _digest_ids,
    _gpu_inventory,
    _install_frozen_data_plane,
    _query_probes,
    _read_jsonl,
    _result_hash,
    _sha256_file,
    _summary,
)


GIB = 1024 ** 3
RUNNER_VERSION = "uam.faiss-trace-resize-point.v2"


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _build_engine_config(config: Mapping[str, Any], run_dir: Path):
    from faiss.engine.engine import FaissEnginConfig

    runtime = config["runtime"]
    return FaissEnginConfig(
        index_type="IVF4096,Flat",
        index_path=os.environ.get("WIKI_INDEX_PATH") or config["artifacts"]["index_path"],
        corpus_path=os.environ.get("WIKI_CORPUS_PATH") or config["artifacts"]["corpus_path"],
        retrieval_method="e5",
        retrieval_model_path=os.environ.get("EMBEDDER_MODEL") or config["artifacts"]["model_path"],
        retrieval_topk=int(runtime["topk"]),
        retrieval_batch_size=int(runtime["retrieval_batch_size"]),
        retrieval_query_max_length=512,
        retrieval_use_fp16=False,
        retrieval_pooling_method="mean",
        return_embedding=False,
        larger_topk=int(runtime["larger_topk"]),
        use_sentence_transformer=True,
        eviction_policy=runtime["eviction_policy"],
        eviction_max_attempts=10000,
        nprobe=int(runtime["nprobe"]),
        gpu_enabled=True,
        gpu_ngpu=4,
        gpu_devices=list(runtime["gpu_devices"]),
        gpu_shard=bool(runtime["gpu_shard"]),
        gpu_shard_type=int(runtime["gpu_shard_type"]),
        gpu_common_ivf_quantizer=bool(runtime["gpu_common_ivf_quantizer"]),
        gpu_pool_size_bytes=int(config["budget"]["high_per_device_gib"]) * GIB,
        gpu_pool_chunk_size_bytes=int(runtime["gpu_pool_chunk_size_bytes"]),
        gpu_temp_memory_bytes=int(runtime["gpu_temp_memory_bytes"]),
        gpu_miss_policy=runtime["gpu_miss_policy"],
        gpu_no_copy_evict=bool(runtime["gpu_no_copy_evict"]),
        gpu_ivf_placement_strategy=runtime["gpu_ivf_placement_strategy"],
        embedding_use_cpu=True,
        embedding_tp_size=1,
        async_enabled=True,
        async_scheduler_type=runtime["async_scheduler_type"],
        async_max_batch_size=int(runtime["async_max_batch_size"]),
        async_max_wait_ms=int(runtime["async_max_wait_ms"]),
        async_step_interval_ms=int(runtime["async_step_interval_ms"]),
        async_queue_size=int(runtime["async_queue_size"]),
        async_idle_sleep_s=float(runtime["async_idle_sleep_s"]),
        async_trace_enabled=True,
        async_trace_output_dir=str(run_dir / "traces"),
        async_trace_basename="request",
        async_trace_buffer_size=16384,
        async_trace_flush_interval_s=0.2,
        schedule_profile_enabled=True,
        schedule_profile_log_path=str(run_dir / "schedule_profile.jsonl"),
        schedule_profile_buffer_size=32768,
        schedule_profile_flush_interval_s=0.2,
        observability_enabled=False,
        socket_server_enabled=False,
        activation_decay_interval=int(runtime["activation_decay_interval"]),
        stable_swap_enabled=False,
        cpu_offload_omp_threads_per_shard=int(runtime["cpu_offload_omp_threads_per_shard"]),
        cpu_offload_shard_threaded=bool(runtime["cpu_offload_shard_threaded"]),
        cpu_offload_fastpath_enabled=bool(runtime["cpu_offload_fastpath_enabled"]),
        cpu_offload_external_parallel_mode=int(runtime["cpu_offload_external_parallel_mode"]),
        cpu_offload_min_gpu_probe_fraction=float(runtime["cpu_offload_min_gpu_probe_fraction"]),
        cpu_offload_compact_mixed_enabled=bool(runtime["cpu_offload_compact_mixed_enabled"]),
        cpu_offload_overlap_mixed_enabled=bool(runtime["cpu_offload_overlap_mixed_enabled"]),
        cpu_offload_scratch_enabled=bool(runtime["cpu_offload_scratch_enabled"]),
        cpu_offload_profiling_enabled=True,
        cpu_offload_profile_log_path=str(run_dir / "cpu_offload_profile.jsonl"),
        scale_profile_enabled=True,
        scale_profile_log_path=str(run_dir / "scale_profile.jsonl"),
        use_rwlock=bool(runtime["use_rwlock"]),
        scheduling_strategy="naive",
        cluster_policy_type="backend_lfu",
        enable_cross_session_hot=False,
        enable_session_clustering=False,
    )


def _flatten_phase(programs: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    """Round-robin Programs while preserving each Program's query/wave order."""
    streams: list[list[dict[str, Any]]] = []
    for program in programs:
        raw = program["phases"][phase]
        rows: list[dict[str, Any]] = []
        if raw and isinstance(raw[0], str):
            for turn_index, query in enumerate(raw):
                rows.append({
                    "program_id": program["program_id"],
                    "session_id": program["session_id"],
                    "turn_index": turn_index,
                    "wave_index": turn_index,
                    "branch_index": 0,
                    "query": query,
                })
        else:
            for wave in raw:
                for branch_index, query in enumerate(wave["queries"]):
                    rows.append({
                        "program_id": program["program_id"],
                        "session_id": program["session_id"],
                        "turn_index": int(wave.get("source_turn_index", wave["wave_index"])),
                        "wave_index": int(wave["wave_index"]),
                        "branch_index": branch_index,
                        "query": query,
                    })
        streams.append(rows)
    interleaved = []
    for offset in range(max((len(rows) for rows in streams), default=0)):
        for rows in streams:
            if offset < len(rows):
                interleaved.append(rows[offset])
    return interleaved


def _phase_batches(programs: list[dict[str, Any]], phase: str) -> list[list[dict[str, Any]]]:
    """Build trace-faithful concurrent waves across active Programs."""
    per_program: list[list[list[dict[str, Any]]]] = []
    for program in programs:
        raw = program["phases"][phase]
        waves: list[list[dict[str, Any]]] = []
        if raw and isinstance(raw[0], str):
            for turn_index, query in enumerate(raw):
                waves.append([{
                    "program_id": program["program_id"],
                    "session_id": program["session_id"],
                    "turn_index": turn_index,
                    "wave_index": turn_index,
                    "branch_index": 0,
                    "query": query,
                }])
        else:
            for wave in raw:
                waves.append([{
                    "program_id": program["program_id"],
                    "session_id": program["session_id"],
                    "turn_index": int(wave.get("source_turn_index", wave["wave_index"])),
                    "wave_index": int(wave["wave_index"]),
                    "branch_index": branch,
                    "query": query,
                } for branch, query in enumerate(wave["queries"])])
        per_program.append(waves)
    batches = []
    for wave_offset in range(max((len(rows) for rows in per_program), default=0)):
        batch = []
        for rows in per_program:
            if wave_offset < len(rows):
                batch.extend(rows[wave_offset])
        if batch:
            batches.append(batch)
    return batches


def _execute_phase(
    engine: Any,
    programs: list[dict[str, Any]],
    phase: str,
    *,
    source_prefix: str,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    request_rows: list[dict[str, Any]] = []
    begin_ns = time.monotonic_ns()
    batches = _phase_batches(programs, phase)
    max_outstanding = 0
    for batch_index, batch in enumerate(batches):
        pending = []
        max_outstanding = max(max_outstanding, len(batch))
        for request in batch:
            row = {
                **{key: value for key, value in request.items() if key != "query"},
                "phase": phase,
                "batch_index": batch_index,
                "query_sha256": hashlib.sha256(request["query"].encode()).hexdigest(),
                "submit_ns": time.monotonic_ns(),
            }
            future = engine.search_async(
                request["query"], num=5, return_score=False,
                source_id=f"{source_prefix}:{phase}",
                session_id=request["session_id"],
            )
            future.add_done_callback(
                lambda _future, target=row: target.update({"complete_ns": time.monotonic_ns()})
            )
            pending.append((future, row))
            request_rows.append(row)
        for future, row in pending:
            result = future.result(timeout=timeout_s)
            row["result_hash"] = _result_hash(result)
            row["latency_ms"] = (row["complete_ns"] - row["submit_ns"]) / 1e6
    end_ns = max((row["complete_ns"] for row in request_rows), default=begin_ns)
    wall_s = (end_ns - begin_ns) / 1e9
    return {
        "phase": phase,
        "program_count": len(programs),
        "batch_count": len(batches),
        "request_count": len(request_rows),
        "max_trace_outstanding": max_outstanding,
        "wall_s": wall_s,
        "qps": len(request_rows) / wall_s if wall_s > 0 else None,
        "latency_ms": _summary(row["latency_ms"] for row in request_rows),
        "requests": request_rows,
    }


def _phase_probe_rows(
    programs: list[dict[str, Any]], phase: str, probe_by_query: Mapping[str, list[int]]
) -> list[list[int]]:
    return [probe_by_query[row["query"]] for row in _flatten_phase(programs, phase)]


def _list_bytes(engine: Any) -> dict[int, int]:
    cpu = engine._cpu_index
    bytes_per_vector = int(cpu.d) * 4 + 8
    return {
        list_id: int(cpu.invlists.list_size(list_id)) * bytes_per_vector
        for list_id in range(int(cpu.nlist))
    }


def _hit(probe_rows: list[list[int]], resident_ids: Iterable[int], bytes_by_id: Mapping[int, int]) -> dict[str, Any]:
    resident = {int(value) for value in resident_ids}
    probes = [int(value) for row in probe_rows for value in row]
    unique = set(probes)
    gpu_count = sum(value in resident for value in probes)
    all_bytes = sum(int(bytes_by_id.get(value, 0)) for value in probes)
    gpu_bytes = sum(int(bytes_by_id.get(value, 0)) for value in probes if value in resident)
    return {
        "request_count": len(probe_rows),
        "probe_occurrences": len(probes),
        "unique_lists": len(unique),
        "resident_unique_lists": len(unique & resident),
        "gpu_probe_occurrences": gpu_count,
        "gpu_list_hit_rate": gpu_count / len(probes) if probes else None,
        "probed_bytes": all_bytes,
        "gpu_probed_bytes": gpu_bytes,
        "gpu_byte_hit_rate": gpu_bytes / all_bytes if all_bytes else None,
    }


def _reset_activation(engine: Any) -> None:
    shards = list(engine._iter_gpu_ivf_shards())
    for shard in shards:
        if not hasattr(shard, "resetActivationStats"):
            raise RuntimeError("native resetActivationStats is unavailable")
        shard.resetActivationStats()


def _wait_resize_idle(engine: Any, timeout_s: float = 120.0) -> dict[str, Any]:
    from faiss import gpu_wrappers

    deadline = time.monotonic() + timeout_s
    last = []
    while time.monotonic() < deadline:
        last = [gpu_wrappers.get_budget_effect_state(shard) for shard in engine._iter_gpu_ivf_shards()]
        if all(
            int(row.get("pending_shrink_bytes", 0)) == 0
            and int(row.get("pending_fetch_bytes", 0)) == 0
            and int(row.get("worker_in_flight", 0)) == 0
            for row in last
        ):
            return {"idle": True, "states": last}
        time.sleep(0.01)
    raise TimeoutError(f"native resize worker did not drain: {last}")


def _capacity_resize(devices: list[int], target_bytes: int, timeout_ms: int = 120000) -> list[dict[str, Any]]:
    from faiss.gpu_pool_controller import GpuPoolController, ResizeStatus

    def one(device: int) -> dict[str, Any]:
        with GpuPoolController(device) as controller:
            before = controller.query(timeout_ms=timeout_ms)
            method = controller.expand if int(target_bytes) > int(before["actual_size"]) else controller.shrink
            start_ns = time.monotonic_ns()
            result = method(int(target_bytes), timeout_ms=timeout_ms)
            end_ns = time.monotonic_ns()
            after = controller.read_ctrl_block()
        return {
            "device_id": device,
            "direction": "expand" if method == controller.expand else "shrink",
            "duration_ms": (end_ns - start_ns) / 1e6,
            "before_actual_bytes": int(before["actual_size"]),
            "before_available_bytes": int(before["available"]),
            "status": int(result["status"]),
            "status_name": ResizeStatus(result["status"]).name,
            "result_actual_bytes": int(result["actual_size"]),
            "result_available_bytes": int(result["available"]),
            "after_actual_bytes": int(after.actual_size_bytes),
            "after_available_bytes": int(after.available_bytes),
            "error": str(result.get("error", "")),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        rows = list(pool.map(one, devices))
    return sorted(rows, key=lambda row: row["device_id"])


def _native_rebalance(engine: Any, target_bytes: int, fill_fraction: float, reserve_bytes: int) -> list[dict[str, Any]]:
    from faiss import gpu_wrappers

    shards = list(engine._iter_gpu_ivf_shards())
    options = {
        "target_gpu_fill_fraction": float(fill_fraction),
        "reserve_bytes": int(reserve_bytes),
        "sort_by_frequency": True,
        "override_pool_total_bytes": int(target_bytes),
    }
    results = gpu_wrappers.rebalance_ivf_shards(
        shards,
        [options for _ in shards],
        include_timing=True,
    )
    return [
        {"shard_id": shard_id, **dict(result)}
        for shard_id, result in enumerate(results)
    ]


def _transition(
    engine: Any,
    control: Any,
    *,
    target_bytes: int,
    migrate_hot: bool,
    fill_fraction: float,
    reserve_bytes: int,
    bytes_by_id: Mapping[int, int],
) -> dict[str, Any]:
    before = _compact_layout(control._cmd_get_pool_layout())
    direction = "expand" if target_bytes > before["pool_total_per_device_bytes"][0] else "shrink"
    begin_ns = time.monotonic_ns()
    lock_begin_ns = time.monotonic_ns()
    with control._maintenance_lock(timeout_s=120.0) as acquired:
        lock_acquired_ns = time.monotonic_ns()
        if not control._maintenance_lock_acquired(acquired):
            raise TimeoutError("maintenance writer lock timed out")
        capacity_begin_ns = time.monotonic_ns()
        capacity = _capacity_resize(list(engine._gpu_device_ids), int(target_bytes))
        capacity_end_ns = time.monotonic_ns()
        drain = _wait_resize_idle(engine)
        drain_end_ns = time.monotonic_ns()
        rebalance = []
        if migrate_hot:
            rebalance = _native_rebalance(
                engine, int(target_bytes), float(fill_fraction), int(reserve_bytes)
            )
        rebalance_end_ns = time.monotonic_ns()
    end_ns = time.monotonic_ns()
    after = _compact_layout(control._cmd_get_pool_layout())
    before_ids = set(before["resident_ids"])
    after_ids = set(after["resident_ids"])
    loaded = after_ids - before_ids
    evicted = before_ids - after_ids
    exact = (
        len(capacity) == len(engine._gpu_device_ids)
        and all(row["after_actual_bytes"] == int(target_bytes) for row in capacity)
        and after["pool_total_per_device_bytes"] == [int(target_bytes)] * len(capacity)
    )
    return {
        "direction": direction,
        "target_per_device_bytes": int(target_bytes),
        "migrate_hot": bool(migrate_hot),
        "begin_ns": begin_ns,
        "end_ns": end_ns,
        "lock_wait_ms": (lock_acquired_ns - lock_begin_ns) / 1e6,
        "capacity_ms": (capacity_end_ns - capacity_begin_ns) / 1e6,
        "worker_drain_ms": (drain_end_ns - capacity_end_ns) / 1e6,
        "rebalance_ms": (rebalance_end_ns - drain_end_ns) / 1e6,
        "total_ms": (end_ns - begin_ns) / 1e6,
        "capacity": capacity,
        "resize_worker": drain,
        "rebalance": rebalance,
        "before_layout": before,
        "after_layout": after,
        "loaded_lists": len(loaded),
        "evicted_lists": len(evicted),
        "loaded_bytes": sum(bytes_by_id[value] for value in loaded),
        "evicted_bytes": sum(bytes_by_id[value] for value in evicted),
        "resident_digest_before": _digest_ids(before_ids),
        "resident_digest_after": _digest_ids(after_ids),
        "capacity_exact": exact,
        "effect_ready": exact,
    }


def _initialize_layout(
    engine: Any,
    control: Any,
    workload: dict[str, Any],
    config: dict[str, Any],
    bytes_by_id: Mapping[int, int],
) -> dict[str, Any]:
    initial = _compact_layout(control._cmd_get_pool_layout())
    warmup = _execute_phase(
        engine, workload["warmup"], "warmup", source_prefix="layout-warmup"
    )
    start_ns = time.monotonic_ns()
    with control._maintenance_lock(timeout_s=120.0) as acquired:
        if not control._maintenance_lock_acquired(acquired):
            raise TimeoutError("initial-layout writer lock timed out")
        rebalance = _native_rebalance(
            engine,
            int(config["budget"]["high_per_device_gib"]) * GIB,
            float(config["budget"]["hot_rebalance_fill_fraction"]),
            int(config["budget"]["hot_rebalance_reserve_bytes"]),
        )
    loaded = _compact_layout(control._cmd_get_pool_layout())
    _reset_activation(engine)
    reset = _activation_snapshot(control, 4)
    if reset["nonzero_probe_lists"] != 0:
        raise RuntimeError("activation reset was incomplete")
    loaded_ids = set(loaded["resident_ids"]) - set(initial["resident_ids"])
    return {
        "initial_layout": initial,
        "warmup": warmup,
        "rebalance": rebalance,
        "rebalance_ms": (time.monotonic_ns() - start_ns) / 1e6,
        "loaded_layout": loaded,
        "loaded_lists": len(loaded_ids),
        "loaded_bytes": sum(bytes_by_id[value] for value in loaded_ids),
        "activation_after_reset": reset,
    }


class _ContinuousLoad:
    def __init__(self, engine: Any, queries: list[str], outstanding: int):
        self.engine = engine
        self.queries = queries
        self.outstanding = outstanding
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        self.threads = [threading.Thread(target=self._worker, args=(slot,), daemon=True) for slot in range(outstanding)]

    def start(self) -> None:
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=310.0)
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError("continuous-load worker did not stop")

    def _worker(self, slot: int) -> None:
        index = slot
        while not self.stop_event.is_set():
            query = self.queries[index % len(self.queries)]
            row: dict[str, Any] = {
                "slot": slot,
                "query_index": index % len(self.queries),
                "submit_ns": time.monotonic_ns(),
            }
            try:
                future = self.engine.search_async(
                    query, num=5, return_score=False,
                    source_id="overhead-running",
                    session_id=f"overhead-program-{slot % 8}",
                )
                result = future.result(timeout=300.0)
                row["complete_ns"] = time.monotonic_ns()
                row["latency_ms"] = (row["complete_ns"] - row["submit_ns"]) / 1e6
                row["result_hash"] = _result_hash(result)
                row["error"] = None
            except Exception as exc:
                row["complete_ns"] = time.monotonic_ns()
                row["latency_ms"] = (row["complete_ns"] - row["submit_ns"]) / 1e6
                row["error"] = f"{type(exc).__name__}: {exc}"
                self.stop_event.set()
            with self.lock:
                self.rows.append(row)
            index += self.outstanding

    def snapshot(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.rows)


def _overhead_request_impact(rows: list[dict[str, Any]], transitions: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        overlaps = [
            index for index, transition in enumerate(transitions)
            if row["submit_ns"] <= transition["end_ns"]
            and row["complete_ns"] >= transition["begin_ns"]
        ]
        row["overlap_transition_indices"] = overlaps
    overlap = [row["latency_ms"] for row in rows if row["overlap_transition_indices"]]
    baseline = [row["latency_ms"] for row in rows if not row["overlap_transition_indices"]]
    for index, transition in enumerate(transitions):
        transition["requests_in_flight_at_start"] = sum(
            row["submit_ns"] <= transition["begin_ns"] <= row["complete_ns"] for row in rows
        )
        transition["requests_overlapping"] = sum(index in row["overlap_transition_indices"] for row in rows)
    return {
        "request_count": len(rows),
        "error_count": sum(row.get("error") is not None for row in rows),
        "overlap_latency_ms": _summary(overlap),
        "nonoverlap_latency_ms": _summary(baseline),
        "mean_stall_delta_ms": (
            float(np.mean(overlap)) - float(np.mean(baseline)) if overlap and baseline else None
        ),
    }


def _run_trace(
    engine: Any,
    control: Any,
    workload: dict[str, Any],
    config: dict[str, Any],
    probe_by_query: Mapping[str, list[int]],
    bytes_by_id: Mapping[int, int],
    arm: str,
) -> dict[str, Any]:
    migrate_hot = arm == "ours"
    low = int(config["budget"]["low_per_device_gib"]) * GIB
    high = int(config["budget"]["high_per_device_gib"]) * GIB
    fill = float(config["budget"]["hot_rebalance_fill_fraction"])
    reserve = int(config["budget"]["hot_rebalance_reserve_bytes"])
    cycles = []
    for cycle in workload["cycles"]:
        programs = cycle["programs"]
        high_phase = _execute_phase(
            engine, programs, "high", source_prefix=f"cycle-{cycle['cycle']}"
        )
        low_probes = _phase_probe_rows(programs, "low", probe_by_query)
        pre_shrink_layout = _compact_layout(control._cmd_get_pool_layout())
        shrink = _transition(
            engine, control, target_bytes=low, migrate_hot=migrate_hot,
            fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
        )
        low_hit = _hit(low_probes, shrink["after_layout"]["resident_ids"], bytes_by_id)
        low_phase = _execute_phase(
            engine, programs, "low", source_prefix=f"cycle-{cycle['cycle']}"
        )
        post_probes = _phase_probe_rows(programs, "post_expand", probe_by_query)
        pre_expand_layout = _compact_layout(control._cmd_get_pool_layout())
        pre_expand_hit = _hit(post_probes, pre_expand_layout["resident_ids"], bytes_by_id)
        expand = _transition(
            engine, control, target_bytes=high, migrate_hot=migrate_hot,
            fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
        )
        post_expand_hit = _hit(post_probes, expand["after_layout"]["resident_ids"], bytes_by_id)
        post_phase = _execute_phase(
            engine, programs, "post_expand", source_prefix=f"cycle-{cycle['cycle']}"
        )
        cycles.append({
            "cycle": int(cycle["cycle"]),
            "program_ids": [row["program_id"] for row in programs],
            "program_count": len(programs),
            "high_phase": high_phase,
            "pre_shrink_layout": pre_shrink_layout,
            "shrink": shrink,
            "low_hit": low_hit,
            "low_phase": low_phase,
            "pre_expand_layout": pre_expand_layout,
            "pre_expand_hit": pre_expand_hit,
            "expand": expand,
            "post_expand_hit": post_expand_hit,
            "post_expand_hit_gain_pp": 100.0 * (
                post_expand_hit["gpu_list_hit_rate"] - pre_expand_hit["gpu_list_hit_rate"]
            ),
            "post_phase": post_phase,
        })
    all_post_hits = [row["post_expand_hit"]["gpu_list_hit_rate"] for row in cycles]
    all_post_byte_hits = [row["post_expand_hit"]["gpu_byte_hit_rate"] for row in cycles]
    all_post_requests = sum(row["post_expand_hit"]["request_count"] for row in cycles)
    weighted_hit = sum(
        row["post_expand_hit"]["gpu_probe_occurrences"] for row in cycles
    ) / sum(row["post_expand_hit"]["probe_occurrences"] for row in cycles)
    weighted_byte_hit = sum(
        row["post_expand_hit"]["gpu_probed_bytes"] for row in cycles
    ) / sum(row["post_expand_hit"]["probed_bytes"] for row in cycles)
    return {
        "cycles": cycles,
        "summary": {
            "cycle_count": len(cycles),
            "post_expand_request_count": all_post_requests,
            "post_expand_list_hit_rate_weighted": weighted_hit,
            "post_expand_byte_hit_rate_weighted": weighted_byte_hit,
            "post_expand_list_hit_rate_across_cycles": _summary(all_post_hits),
            "post_expand_byte_hit_rate_across_cycles": _summary(all_post_byte_hits),
            "expand_loaded_lists": sum(row["expand"]["loaded_lists"] for row in cycles),
            "expand_loaded_bytes": sum(row["expand"]["loaded_bytes"] for row in cycles),
        },
    }


def _run_overhead(
    engine: Any,
    control: Any,
    workload: dict[str, Any],
    config: dict[str, Any],
    bytes_by_id: Mapping[int, int],
    state: str,
) -> dict[str, Any]:
    low = int(config["budget"]["low_per_device_gib"]) * GIB
    high = int(config["budget"]["high_per_device_gib"]) * GIB
    fill = float(config["budget"]["hot_rebalance_fill_fraction"])
    reserve = int(config["budget"]["hot_rebalance_reserve_bytes"])
    overhead = config["overhead"]
    query_rows = []
    for cycle in workload["cycles"]:
        for phase in ("high", "low", "post_expand"):
            query_rows.extend(_flatten_phase(cycle["programs"], phase))
    queries = [row["query"] for row in query_rows]
    transitions = []
    request_rows: list[dict[str, Any]] = []
    if state == "idle":
        for cycle in range(int(overhead["cycles_per_run"])):
            warm_programs = workload["cycles"][cycle % len(workload["cycles"])]["programs"]
            _execute_phase(engine, warm_programs, "high", source_prefix=f"overhead-idle-{cycle}")
            transitions.append(_transition(
                engine, control, target_bytes=low, migrate_hot=True,
                fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
            ))
            _execute_phase(engine, warm_programs, "low", source_prefix=f"overhead-idle-{cycle}")
            transitions.append(_transition(
                engine, control, target_bytes=high, migrate_hot=True,
                fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
            ))
        impact = _overhead_request_impact(request_rows, transitions)
    else:
        load = _ContinuousLoad(engine, queries, int(overhead["running_outstanding"]))
        load.start()
        time.sleep(float(overhead["baseline_seconds"]))
        for _cycle in range(int(overhead["cycles_per_run"])):
            transitions.append(_transition(
                engine, control, target_bytes=low, migrate_hot=True,
                fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
            ))
            time.sleep(float(overhead["settle_seconds"]))
            transitions.append(_transition(
                engine, control, target_bytes=high, migrate_hot=True,
                fill_fraction=fill, reserve_bytes=reserve, bytes_by_id=bytes_by_id,
            ))
            time.sleep(float(overhead["settle_seconds"]))
        time.sleep(float(overhead["baseline_seconds"]))
        load.stop()
        request_rows = load.snapshot()
        impact = _overhead_request_impact(request_rows, transitions)
    by_direction = {}
    for direction in ("shrink", "expand"):
        selected = [row for row in transitions if row["direction"] == direction]
        by_direction[direction] = {
            "count": len(selected),
            "total_ms": _summary(row["total_ms"] for row in selected),
            "lock_wait_ms": _summary(row["lock_wait_ms"] for row in selected),
            "capacity_ms": _summary(row["capacity_ms"] for row in selected),
            "worker_drain_ms": _summary(row["worker_drain_ms"] for row in selected),
            "rebalance_ms": _summary(row["rebalance_ms"] for row in selected),
            "loaded_bytes": _summary(row["loaded_bytes"] for row in selected),
            "evicted_bytes": _summary(row["evicted_bytes"] for row in selected),
        }
    return {
        "state": state,
        "transitions": transitions,
        "by_direction": by_direction,
        "request_impact": impact,
        "requests": request_rows,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["FAISS_RESIZE_WORKER_FETCH_ENABLED"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    config_path = args.config.resolve()
    config = _json(config_path)
    inputs = args.inputs.resolve()
    frozen = _json(inputs / "workloads.json")
    workload = frozen["workloads"][args.workload]
    run_dir = args.output_dir.resolve() / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "traces").mkdir()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(run_dir / "runner.log"), logging.StreamHandler()],
    )
    point_config = {
        "run_id": args.run_id,
        "kind": args.kind,
        "workload": args.workload,
        "arm": args.arm,
        "state": args.state,
        "replicate": args.replicate,
        "config_sha256": _sha256_file(config_path),
        "workloads_sha256": _sha256_file(inputs / "workloads.json"),
        "embeddings_sha256": _sha256_file(inputs / "embeddings.npz"),
    }
    (run_dir / "point_config.json").write_text(
        json.dumps(point_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    data = _install_frozen_data_plane(inputs / "embeddings.npz")
    query_to_embedding = {query: data["embeddings"][i] for i, query in enumerate(data["queries"])}

    import faiss
    from faiss.engine.engine import FaissEngine
    from faiss.engine.faiss_socket_server import FaissSocketServer

    engine = None
    error = None
    stages: dict[str, Any] = {}
    begin_ns = time.monotonic_ns()
    gpu_before = _gpu_inventory()
    try:
        engine = FaissEngine(_build_engine_config(config, run_dir))
        control = FaissSocketServer(engine, component_name=f"v2-{args.run_id}")
        stages["engine"] = {
            "gpu_devices": list(engine._gpu_device_ids),
            "shard_count": len(list(engine._iter_gpu_ivf_shards())),
            "omp_max_threads": int(faiss.omp_get_max_threads()),
            "index_ntotal": int(engine._cpu_index.ntotal),
            "index_nlist": int(engine._cpu_index.nlist),
            "index_dimension": int(engine._cpu_index.d),
            "resize_worker_fetch_enabled_env": os.environ["FAISS_RESIZE_WORKER_FETCH_ENABLED"],
        }
        all_queries = list(query_to_embedding)
        embeddings = np.stack([query_to_embedding[query] for query in all_queries])
        probe_rows = _query_probes(engine, embeddings, int(config["runtime"]["nprobe"]))
        probe_by_query = dict(zip(all_queries, probe_rows, strict=True))
        stages["probe_inventory"] = {
            "query_count": len(all_queries),
            "nprobe": int(config["runtime"]["nprobe"]),
            "probe_digest": _digest_ids(value for row in probe_rows for value in row),
        }
        bytes_by_id = _list_bytes(engine)
        stages["list_payload"] = {
            "list_count": len(bytes_by_id),
            "total_bytes": sum(bytes_by_id.values()),
            "bytes_per_vector": int(engine._cpu_index.d) * 4 + 8,
        }
        stages["initialization"] = _initialize_layout(
            engine, control, workload, config, bytes_by_id
        )
        if args.kind in {"trace", "smoke"}:
            stages["experiment"] = _run_trace(
                engine, control, workload, config, probe_by_query, bytes_by_id, args.arm
            )
        else:
            stages["experiment"] = _run_overhead(
                engine, control, workload, config, bytes_by_id, args.state
            )
        stages["final_layout"] = _compact_layout(control._cmd_get_pool_layout())
        stages["final_activation"] = _activation_snapshot(control, 4)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logging.exception("V2 point failed")
        (run_dir / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if engine is not None:
            try:
                engine.shutdown_async(drain=True)
            except Exception:
                logging.exception("engine shutdown failed")

    trace_rows = _read_jsonl(sorted((run_dir / "traces").glob("*.jsonl")))
    if trace_rows:
        (run_dir / "request_traces_compact.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in trace_rows),
            encoding="utf-8",
        )
    transitions = stages.get("experiment", {}).get("transitions", [])
    if args.kind in {"trace", "smoke"}:
        transitions = [
            transition
            for cycle in stages.get("experiment", {}).get("cycles", [])
            for transition in (cycle.get("shrink", {}), cycle.get("expand", {}))
        ]
    expected_requests = stages.get("initialization", {}).get("warmup", {}).get("request_count", 0)
    if args.kind in {"trace", "smoke"}:
        expected_requests += sum(
            cycle[phase]["request_count"]
            for cycle in stages.get("experiment", {}).get("cycles", [])
            for phase in ("high_phase", "low_phase", "post_phase")
        )
    gates = {
        "four_gpus": len(gpu_before) == 4 and stages.get("engine", {}).get("gpu_devices") == [0, 1, 2, 3],
        "four_shards": stages.get("engine", {}).get("shard_count") == 4,
        "omp_one": stages.get("engine", {}).get("omp_max_threads") == 1,
        "frozen_encoder_complete": stages.get("probe_inventory", {}).get("query_count") == frozen["unique_queries"],
        "initial_layout_nonempty": stages.get("initialization", {}).get("loaded_layout", {}).get("resident_count", 0) > 0,
        "activation_reset": stages.get("initialization", {}).get("activation_after_reset", {}).get("nonzero_probe_lists") == 0,
        "six_exact_transitions": len(transitions) == 6 and all(row.get("capacity_exact") and row.get("effect_ready") for row in transitions),
        "trace_rows_complete": (len(trace_rows) == expected_requests) if args.kind in {"trace", "smoke"} else len(trace_rows) > 0,
        "no_request_errors": stages.get("experiment", {}).get("request_impact", {}).get("error_count", 0) == 0,
    }
    report = {
        "schema_version": "uam.faiss-trace-resize-point-report.v2",
        "runner_version": RUNNER_VERSION,
        "run_id": args.run_id,
        "kind": args.kind,
        "workload": args.workload,
        "arm": args.arm,
        "state": args.state,
        "replicate": args.replicate,
        "retrieval_only": True,
        "gpu_inventory_before": gpu_before,
        "duration_s": (time.monotonic_ns() - begin_ns) / 1e9,
        "stages": stages,
        "request_trace_count": len(trace_rows),
        "expected_request_trace_count": expected_requests,
        "gates": gates,
        "valid": error is None and all(gates.values()),
        "error": error,
        "paper_performance_evidence": False,
    }
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "valid": report["valid"],
        "error": error,
        "duration_s": report["duration_s"],
        "summary": stages.get("experiment", {}).get("summary"),
        "overhead": stages.get("experiment", {}).get("by_direction"),
    }, indent=2, sort_keys=True))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=V2_ROOT / "config" / "experiment.json")
    parser.add_argument("--inputs", type=Path, default=V2_ROOT / "inputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--kind", choices=["smoke", "trace", "overhead"], required=True)
    parser.add_argument("--workload", choices=["search_r1", "deep_research"], required=True)
    parser.add_argument("--arm", choices=["ours", "naive"], default="ours")
    parser.add_argument("--state", choices=["idle", "running"], default="idle")
    parser.add_argument("--replicate", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    outcome = run(parse_args())
    raise SystemExit(0 if outcome["valid"] else 1)
