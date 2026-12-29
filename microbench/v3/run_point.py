#!/usr/bin/env python3
"""Run one fresh-process six-cycle Faiss convergence point."""

from __future__ import annotations

import argparse
import concurrent.futures
import faulthandler
import hashlib
import importlib.util
import json
import logging
import os
import signal
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import program_aware as pa


ROOT = Path(__file__).resolve().parent
V2_RUNNER = ROOT.parent / "v2" / "run_point.py"
GIB = 1024 ** 3
RUNNER_VERSION = (
    "uam.faiss-convergence-point.v3.6-pinned-ivf-atomic-resize"
)


def _load_v2_runner():
    spec = importlib.util.spec_from_file_location("uam_microbench_v2_runner", V2_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load V2 runner from {V2_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v2 = _load_v2_runner()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _digest_ids(values: Iterable[int]) -> str:
    return v2._digest_ids(int(value) for value in values)


def _resident_payload_bytes(layout: Mapping[str, Any]) -> int:
    return sum(int(value) for value in layout.get("resident_bytes_by_id", {}).values())


def _layout_metrics(
    layout: Mapping[str, Any],
    target_fill_fraction: float,
    pinned_ids: Iterable[int] = (),
    list_bytes_by_id: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    chunks = [chunk for shard in layout["shards"] for chunk in shard["chunks"]]
    total = int(layout["pool_total_aggregate_bytes"])
    used = int(layout["pool_used_aggregate_bytes"])
    pinned = {int(value) for value in pinned_ids}
    resident_bytes = {
        int(list_id): int(byte_count)
        for list_id, byte_count in layout.get(
            "resident_bytes_by_id", {}
        ).items()
    }
    elastic_payload = sum(
        byte_count
        for list_id, byte_count in resident_bytes.items()
        if list_id not in pinned
    )
    pinned_payload = sum(
        int((list_bytes_by_id or resident_bytes).get(list_id, 0))
        for list_id in pinned
    )
    total_payload = elastic_payload + pinned_payload
    payload = elastic_payload

    def _domain_metrics(selected: list[Mapping[str, Any]]) -> dict[str, Any]:
        domain_total = sum(int(chunk["total_bytes"]) for chunk in selected)
        domain_free = sum(int(chunk["free_bytes"]) for chunk in selected)
        domain_used = domain_total - domain_free
        max_contiguous = sum(
            int(chunk["max_contiguous_free_bytes"]) for chunk in selected
        )
        empty = [
            chunk for chunk in selected
            if int(chunk["free_bytes"]) == int(chunk["total_bytes"])
        ]
        full = [chunk for chunk in selected if int(chunk["free_bytes"]) == 0]
        partial = [
            chunk for chunk in selected
            if 0 < int(chunk["free_bytes"]) < int(chunk["total_bytes"])
        ]
        # A resident list contributes both data and indices pointers to the
        # chunk attribution stream. Keep one logical payload row per list in a
        # domain instead of double-counting a list whose two allocations land
        # in the same (or different) chunks.
        payload_by_list: dict[int, int] = {}
        for chunk in selected:
            for list_id, byte_count in chunk.get("list_bytes", []):
                list_id = int(list_id)
                payload_by_list[list_id] = max(
                    payload_by_list.get(list_id, 0), int(byte_count)
                )
        domain_payload = sum(payload_by_list.values())
        fragmented = max(0, domain_free - max_contiguous)
        return {
            "pool_total_bytes": domain_total,
            "pool_used_bytes": domain_used,
            "resident_payload_bytes": domain_payload,
            "resident_payload_fraction": (
                domain_payload / domain_total if domain_total else None
            ),
            "useful_fraction_of_allocated": (
                domain_payload / domain_used if domain_used else None
            ),
            "chunk_count": len(selected),
            "empty_chunks": len(empty),
            "partial_chunks": len(partial),
            "full_chunks": len(full),
            "empty_chunk_free_bytes": sum(
                int(chunk["free_bytes"]) for chunk in empty
            ),
            "partial_chunk_free_bytes": sum(
                int(chunk["free_bytes"]) for chunk in partial
            ),
            "fragmented_free_bytes": fragmented,
            "fragmented_fraction_of_domain": (
                fragmented / domain_total if domain_total else 0.0
            ),
            "intra_chunk_fragmentation": (
                fragmented / domain_free if domain_free else 0.0
            ),
            "largest_contiguous_free_bytes": max(
                (
                    int(chunk["max_contiguous_free_bytes"])
                    for chunk in selected
                ),
                default=0,
            ),
            "largest_resident_list_bytes": max(
                (
                    int(byte_count)
                    for chunk in selected
                    for _, byte_count in chunk.get("list_bytes", [])
                ),
                default=0,
            ),
        }

    backing_chunks = [
        chunk for chunk in chunks if not bool(chunk.get("fresh_extent", False))
    ]
    fresh_chunks = [
        chunk for chunk in chunks if bool(chunk.get("fresh_extent", False))
    ]
    aggregate = _domain_metrics(chunks)
    backing = _domain_metrics(backing_chunks)
    fresh = _domain_metrics(fresh_chunks)
    target_payload = float(target_fill_fraction) * total
    return {
        **aggregate,
        "pool_total_bytes": total,
        "pool_used_bytes": used,
        "resident_payload_bytes": payload,
        "total_resident_payload_bytes_including_pinned": total_payload,
        "pinned_resident_payload_bytes": pinned_payload,
        "pinned_resident_lists": len(pinned),
        "elastic_resident_lists": len(set(resident_bytes) - pinned),
        "pool_used_fraction": used / total if total else None,
        "resident_payload_fraction": payload / total if total else None,
        "useful_fraction_of_allocated": payload / used if used else None,
        "target_fill_attainment": payload / target_payload if target_payload else None,
        "resident_lists": int(layout["resident_count"]),
        "total_resident_lists_including_pinned": (
            int(layout["resident_count"])
            + len(pinned - set(resident_bytes))
        ),
        "extent_metadata_complete": all(
            "fresh_extent" in chunk for chunk in chunks
        ),
        "backing_extent": backing,
        "fresh_extent": fresh,
        "layout_fingerprint": layout["layout_fingerprint"],
        "resident_digest": layout["resident_digest"],
    }


def _pin_oversized_lists(
    engine: Any,
    bytes_by_id: Mapping[int, int],
    max_elastic_chunk_bytes: int,
) -> dict[str, Any]:
    """Pin all owned lists that cannot fit one elastic backing chunk.

    The production pin API is normally reached through initial placement.
    V3 deliberately uses placement=none to construct a canonical layout, so it
    must invoke the mandatory fixed-resident step separately.
    """
    shards = list(engine._iter_gpu_ivf_shards())
    devices = list(engine._gpu_device_ids)
    if len(shards) != len(devices):
        raise RuntimeError("oversized pinning shard/device inventory mismatch")

    cache: dict[int, dict[str, Any]] = {}
    rows = []
    for shard_id, shard in enumerate(shards):
        device = int(devices[shard_id])
        pin_api = getattr(shard, "pinOversizedList", None)
        is_pinned = getattr(shard, "isListPinned", None)
        if not callable(pin_api) or not callable(is_pinned):
            raise RuntimeError("oversized IVF pin API is unavailable")

        candidates = []
        for list_id in engine._list_ids_per_shard[shard_id]:
            list_id = int(list_id)
            payload_bytes = int(bytes_by_id.get(list_id, 0))
            gpu_bytes = int(
                engine._estimate_ivf_list_gpu_bytes(shard, payload_bytes)
            )
            if gpu_bytes > int(max_elastic_chunk_bytes):
                candidates.append((list_id, payload_bytes, gpu_bytes))
        candidates.sort(key=lambda item: (-item[2], item[0]))

        pinned_ids = []
        pinned_bytes = 0
        for list_id, _, gpu_bytes in candidates:
            returned_bytes = int(pin_api(list_id))
            if not bool(is_pinned(list_id)):
                raise RuntimeError(
                    f"failed to pin oversized IVF list {list_id} on GPU {device}"
                )
            pinned_ids.append(list_id)
            pinned_bytes += gpu_bytes
            logging.info(
                "[V3 PIN] GPU %d pinned list %d (gpu_est=%.3f MiB, returned=%d)",
                device,
                list_id,
                gpu_bytes / (1024 ** 2),
                returned_bytes,
            )

        cache[device] = {
            "pinned_ids": pinned_ids,
            "pinned_bytes": pinned_bytes,
            "unpinned_ids": [],
            "unpinned_bytes": 0,
        }
        rows.append({
            "shard_id": shard_id,
            "device_id": device,
            "candidate_count": len(candidates),
            "candidate_ids": [item[0] for item in candidates],
            "pinned_count": len(pinned_ids),
            "pinned_ids": pinned_ids,
            "pinned_gpu_bytes": pinned_bytes,
        })

    engine._pinned_oversized_per_device = cache
    pinned_all = {
        list_id for entry in cache.values() for list_id in entry["pinned_ids"]
    }
    return {
        "max_elastic_chunk_bytes": int(max_elastic_chunk_bytes),
        "pinned_count": len(pinned_all),
        "pinned_ids": sorted(pinned_all),
        "pinned_gpu_bytes": sum(
            int(entry["pinned_bytes"]) for entry in cache.values()
        ),
        "shards": rows,
    }


def _jaccard(left: Iterable[int], right: Iterable[int]) -> float:
    a = {int(value) for value in left}
    b = {int(value) for value in right}
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _canonical_selection(
    engine: Any,
    bytes_by_id: Mapping[int, int],
    *,
    seed: str,
    target_bytes_per_shard: int,
    max_allocatable_list_bytes: int,
) -> list[dict[str, Any]]:
    pinned_all = {
        int(value)
        for value in getattr(
            engine, "_all_pinned_list_ids", lambda: set()
        )()
    }
    rows = []
    for shard_id, owned_raw in enumerate(engine._list_ids_per_shard):
        all_nonempty = [
            int(value) for value in owned_raw
            if int(bytes_by_id.get(int(value), 0)) > 0
        ]
        oversized = [
            list_id for list_id in all_nonempty
            if int(bytes_by_id[list_id]) > int(max_allocatable_list_bytes)
        ]
        oversized_set = set(oversized)
        pinned = set(all_nonempty) & pinned_all
        owned = [
            list_id
            for list_id in all_nonempty
            if list_id not in oversized_set and list_id not in pinned
        ]
        ranked = sorted(
            owned,
            key=lambda list_id: hashlib.sha256(
                f"{seed}:{shard_id}:{list_id}".encode("utf-8")
            ).digest(),
        )
        selected = []
        accumulated = 0
        for list_id in ranked:
            size = int(bytes_by_id[list_id])
            if accumulated + size <= int(target_bytes_per_shard):
                selected.append(list_id)
                accumulated += size
        rows.append({
            "shard_id": shard_id,
            "target_bytes": int(target_bytes_per_shard),
            "selected_bytes": accumulated,
            "selected_count": len(selected),
            "selected_digest": _digest_ids(selected),
            "selected_ids": selected,
            "max_allocatable_list_bytes": int(max_allocatable_list_bytes),
            "oversized_excluded_count": len(oversized),
            "oversized_excluded_bytes": sum(int(bytes_by_id[list_id]) for list_id in oversized),
            "oversized_excluded_digest": _digest_ids(oversized),
            "pinned_excluded_count": len(pinned),
            "pinned_excluded_bytes": sum(
                int(bytes_by_id[list_id]) for list_id in pinned
            ),
            "pinned_excluded_digest": _digest_ids(pinned),
        })
    return rows


def _load_canonical_layout(
    engine: Any,
    control: Any,
    selection: list[dict[str, Any]],
    bytes_by_id: Mapping[int, int],
) -> dict[str, Any]:
    from faiss import gpu_wrappers

    before = v2._compact_layout(control._cmd_get_pool_layout())
    shards = list(engine._iter_gpu_ivf_shards())
    pinned = {
        int(value)
        for value in getattr(
            engine, "_all_pinned_list_ids", lambda: set()
        )()
    }
    selected_by_shard = {
        int(row["shard_id"]): [int(value) for value in row["selected_ids"]]
        for row in selection
    }
    begin_ns = time.monotonic_ns()
    with control._maintenance_lock(timeout_s=180.0) as acquired:
        if not control._maintenance_lock_acquired(acquired):
            raise TimeoutError("canonical-layout writer lock timed out")

        def evict_one(shard_id: int) -> dict[str, Any]:
            resident = [
                int(value)
                for value in before["shards"][shard_id]["resident_ids"]
                if int(value) not in pinned
            ]
            freed = 0
            for list_id in resident:
                freed += int(gpu_wrappers.evict_ivf_lists(shards[shard_id], int(list_id)))
            return {"shard_id": shard_id, "count": len(resident), "bytes": freed}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
            evictions = list(pool.map(evict_one, range(len(shards))))

        def load_one(shard_id: int) -> dict[str, Any]:
            # Descending-size load gives the pool allocator a deterministic,
            # low-fragmentation order while preserving the selected set.
            list_ids = sorted(
                selected_by_shard[shard_id],
                key=lambda list_id: (-int(bytes_by_id[list_id]), list_id),
            )
            loaded = 0
            for list_id in list_ids:
                loaded += int(gpu_wrappers.load_ivf_lists(shards[shard_id], int(list_id)))
            return {"shard_id": shard_id, "count": len(list_ids), "bytes": loaded}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
            loads = list(pool.map(load_one, range(len(shards))))

    after = v2._compact_layout(control._cmd_get_pool_layout())
    # Pool layout intentionally excludes bypass-pool pinned allocations.
    # Their residency is validated by _pin_oversized_lists and the C++ pin
    # predicate, while canonical equality here covers only elastic chunks.
    expected = {
        int(value) for row in selection for value in row["selected_ids"]
    }
    actual = {int(value) for value in after["resident_ids"]}
    if actual != expected:
        raise RuntimeError(
            f"canonical exact load mismatch: missing={len(expected - actual)} "
            f"extra={len(actual - expected)}"
        )
    v2._reset_activation(engine)
    activation = v2._activation_snapshot(control, len(shards))
    nonzero_any = sum(
        1 for shard in activation["shards"] for row in shard["stats"]
        if row["probe_count"] or row["load_count"] or row["last_probe_ts"]
    )
    if nonzero_any:
        raise RuntimeError(f"canonical activation reset left {nonzero_any} nonzero rows")
    return {
        "before_layout": before,
        "selection": selection,
        "evictions": sorted(evictions, key=lambda row: row["shard_id"]),
        "loads": sorted(loads, key=lambda row: row["shard_id"]),
        "pinned_ids": sorted(pinned),
        "pinned_count": len(pinned),
        "loaded_layout": after,
        "load_total_ms": (time.monotonic_ns() - begin_ns) / 1e6,
        "activation_after_reset": {
            "fingerprint": activation["fingerprint"],
            "nonzero_probe_lists": activation["nonzero_probe_lists"],
            "nonzero_any_stats": nonzero_any,
        },
    }


def _compact_activation(control: Any, shard_count: int, top_n: int = 32) -> dict[str, Any]:
    snapshot = v2._activation_snapshot(control, shard_count)
    top = []
    nonzero = 0
    total_probe_count = 0
    for shard in snapshot["shards"]:
        rows = [row for row in shard["stats"] if int(row["probe_count"]) > 0]
        nonzero += len(rows)
        total_probe_count += sum(int(row["probe_count"]) for row in rows)
        top.append({
            "shard_id": int(shard["shard_id"]),
            "top": sorted(
                rows,
                key=lambda row: (-int(row["probe_count"]), -int(row["last_probe_ts"]), int(row["list_id"])),
            )[:top_n],
        })
    return {
        "fingerprint": snapshot["fingerprint"],
        "nonzero_probe_lists": nonzero,
        "total_probe_count": total_probe_count,
        "top_by_shard": top,
    }


def _native_rebalance(
    engine: Any,
    target_bytes: int,
    fill_fraction: float,
    reserve_bytes: int,
    *,
    sort_by_frequency: bool,
) -> list[dict[str, Any]]:
    from faiss import gpu_wrappers

    shards = list(engine._iter_gpu_ivf_shards())
    options = {
        "target_gpu_fill_fraction": float(fill_fraction),
        "reserve_bytes": int(reserve_bytes),
        "sort_by_frequency": bool(sort_by_frequency),
        "override_pool_total_bytes": int(target_bytes),
    }
    results = gpu_wrappers.rebalance_ivf_shards(
        shards, [options for _ in shards], include_timing=True
    )
    return [
        {"shard_id": shard_id, **dict(result)}
        for shard_id, result in enumerate(results)
    ]


def _capacity_resize(
    controllers: Mapping[int, Any], target_bytes: int, timeout_ms: int = 120000
) -> list[dict[str, Any]]:
    """Resize through process-lifetime controller mappings.

    The underlying Faiss shared-memory names are device-global. Keeping each
    mmap open for the whole point makes repeated cycles robust if an unrelated
    resource destructor unlinks the pathname; the existing mapping remains
    attached to this engine's live control block.
    """
    from faiss.gpu_pool_controller import ResizeCommand, ResizeStatus

    def request(
        controller: Any,
        command: Any,
        *,
        target_size: int = 0,
        delta: int = 0,
    ) -> dict[str, Any]:
        """Publish one SHM command with version as the release marker.

        GpuPoolController._write_command currently writes version first. The
        C++ poller treats a version change as readiness, so it can consume a
        torn command before targetSizeBytes is updated. Publish payload and
        command first, then version last, matching pollLoop's acquire read.
        """
        current = controller._read_control_block()
        version = int(current[controller._IDX_VERSION]) + 1
        shared = controller._shm
        shared.seek(6 * 4)
        shared.write(struct.pack("=q", int(target_size)))
        shared.write(struct.pack("=q", int(delta)))
        shared.seek(4)
        shared.write(struct.pack("=I", int(command)))
        shared.flush()
        shared.seek(0)
        shared.write(struct.pack("=I", version))
        shared.flush()
        return controller._wait_for_response(timeout_ms)

    def one(item: tuple[int, Any]) -> dict[str, Any]:
        device, controller = item
        before = request(controller, ResizeCommand.QUERY)
        expanding = int(target_bytes) > int(before["actual_size"])
        command = (
            ResizeCommand.EXPAND_TO
            if expanding
            else ResizeCommand.SHRINK_TO
        )
        start_ns = time.monotonic_ns()
        result = request(
            controller,
            command,
            target_size=int(target_bytes),
        )
        end_ns = time.monotonic_ns()
        after = controller.read_ctrl_block()
        return {
            "device_id": int(device),
            "direction": "expand" if expanding else "shrink",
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

    items = sorted(controllers.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:
        rows = list(pool.map(one, items))
    return sorted(rows, key=lambda row: row["device_id"])


def _transition(
    engine: Any,
    control: Any,
    pool_controllers: Mapping[int, Any],
    *,
    target_bytes: int,
    rebalance_mode: str | None,
    fill_fraction: float,
    reserve_bytes: int,
    bytes_by_id: Mapping[int, int],
    active_session_ids: Iterable[str] = (),
    seed_backing_extent: bool = False,
) -> dict[str, Any]:
    before = v2._compact_layout(control._cmd_get_pool_layout())
    direction = "expand" if target_bytes > before["pool_total_per_device_bytes"][0] else "shrink"
    begin_ns = time.monotonic_ns()
    lock_begin_ns = time.monotonic_ns()
    with control._maintenance_lock(timeout_s=180.0) as acquired:
        lock_acquired_ns = time.monotonic_ns()
        if not control._maintenance_lock_acquired(acquired):
            raise TimeoutError("transition writer lock timed out")
        rebalance = []
        program_aware = None
        shrink_desired = None
        rebalance_wall_ns = 0
        backing_extent_prepare = []
        program_modes = {"program_aware", "program_aware_v2"}
        if rebalance_mode in program_modes and direction == "shrink":
            rebalance_begin_ns = time.monotonic_ns()
            if seed_backing_extent:
                resources = list(getattr(engine, "_gpu_resources", None) or [])
                devices = list(getattr(engine, "_gpu_device_ids", None) or [])
                if len(resources) != len(devices) or not resources:
                    raise RuntimeError(
                        "cannot prepare backing extent: resource/device "
                        "inventory is incomplete"
                    )

                def prepare_one(item):
                    shard_id, resource, device = item
                    native = resource.getResources()
                    begin = time.monotonic_ns()
                    ok = bool(native.preparePoolBackingExtent(
                        int(device), int(target_bytes)
                    ))
                    return {
                        "shard_id": int(shard_id),
                        "device_id": int(device),
                        "ready": ok,
                        "duration_ms": (
                            time.monotonic_ns() - begin
                        ) / 1.0e6,
                    }

                items = [
                    (index, resource, devices[index])
                    for index, resource in enumerate(resources)
                ]
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(items)
                ) as pool:
                    backing_extent_prepare = list(pool.map(prepare_one, items))
                if not all(row["ready"] for row in backing_extent_prepare):
                    raise RuntimeError(
                        "pool chunk geometry cannot represent the exact "
                        f"{target_bytes}-byte backing prefix"
                    )
            rebalance, program_aware, shrink_desired = pa.rebalance(
                engine,
                int(target_bytes),
                float(fill_fraction),
                int(reserve_bytes),
                bytes_by_id,
                layout=before,
                digest_ids=_digest_ids,
                force_compact=False,
                allocation_domain="backing",
                active_session_ids=active_session_ids,
                return_desired_ids=True,
            )
            rebalance_wall_ns += time.monotonic_ns() - rebalance_begin_ns

        capacity_begin_ns = time.monotonic_ns()
        capacity = _capacity_resize(pool_controllers, int(target_bytes))
        capacity_end_ns = time.monotonic_ns()
        inexact_capacity = [
            row
            for row in capacity
            if int(row["after_actual_bytes"]) != int(target_bytes)
            or str(row["status_name"]) != "SUCCESS"
        ]
        if inexact_capacity:
            raise RuntimeError(
                "pool capacity transition was not exact before layout "
                f"restore: {inexact_capacity}"
            )
        drain = v2._wait_resize_idle(engine)
        drain_end_ns = time.monotonic_ns()

        if rebalance_mode in program_modes and direction == "shrink":
            if shrink_desired is None or program_aware is None:
                raise RuntimeError(
                    "Program-aware shrink lost its selected target layout"
                )
            rebalance_begin_ns = time.monotonic_ns()
            restored, restore_diagnostic = pa.restore_selected(
                engine,
                shrink_desired,
                bytes_by_id,
                digest_ids=_digest_ids,
            )
            rebalance = pa.merge_shrink_rows(rebalance, restored)
            rebalance_wall_ns += time.monotonic_ns() - rebalance_begin_ns
            prepare_diagnostic = program_aware
            program_aware = {
                **prepare_diagnostic,
                "duration_ms": float(prepare_diagnostic["duration_ms"])
                + float(restore_diagnostic["duration_ms"]),
                "pre_capacity_duration_ms": float(
                    prepare_diagnostic["duration_ms"]
                ),
                "post_capacity_restore_duration_ms": float(
                    restore_diagnostic["duration_ms"]
                ),
                "all_shards_exact": all(
                    bool(row["final_exact"]) for row in rebalance
                ),
                "compaction_fallback_shards": sum(
                    bool(row["compaction_fallback"])
                    for row in rebalance
                ),
                "shrink_strategy": (
                    "prefix_targeted_promotion"
                    if seed_backing_extent
                    else "delta_capacity_restore"
                ),
                "backing_extent_seeded": bool(seed_backing_extent),
                "backing_extent_prepare": backing_extent_prepare,
                "capacity_restore": restore_diagnostic,
            }
        elif rebalance_mode in program_modes and direction == "expand":
            rebalance_begin_ns = time.monotonic_ns()
            # Preserve the low-budget resident set in its retained backing
            # extent and route only expansion delta lists into freshly added
            # chunks. A later shrink can then release the fresh extent without
            # moving hot lists; the allocator safely falls back to global
            # best-fit if the preferred extent cannot fit an allocation.
            # With an all-CPU source layout there is no retained chunk from
            # which the selector can infer the maximum allocatable list size.
            # The zero-recovery allocator rebuilds the exact 64 MiB backing
            # quantum, so provide that geometry without recursively acquiring
            # the maintenance writer lock merely to take another snapshot.
            expanded_layout = before
            if not any(row["chunks"] for row in before["shards"]):
                expanded_layout = {
                    **before,
                    "shards": [
                        {**row, "chunks": [{"total_bytes": 64 * 1024 * 1024}]}
                        for row in before["shards"]
                    ],
                }
            rebalance, program_aware = pa.rebalance(
                engine,
                int(target_bytes),
                float(fill_fraction),
                int(reserve_bytes),
                bytes_by_id,
                layout=expanded_layout,
                digest_ids=_digest_ids,
                force_compact=False,
                allocation_domain="fresh",
                active_session_ids=active_session_ids,
            )
            rebalance_wall_ns += time.monotonic_ns() - rebalance_begin_ns
        elif rebalance_mode not in ({None} | program_modes):
            rebalance_begin_ns = time.monotonic_ns()
            rebalance = _native_rebalance(
                engine,
                int(target_bytes),
                float(fill_fraction),
                int(reserve_bytes),
                sort_by_frequency=rebalance_mode == "lfu",
            )
            rebalance_wall_ns += time.monotonic_ns() - rebalance_begin_ns
        rebalance_end_ns = time.monotonic_ns()
    end_ns = time.monotonic_ns()
    after = v2._compact_layout(control._cmd_get_pool_layout())
    before_ids = {int(value) for value in before["resident_ids"]}
    after_ids = {int(value) for value in after["resident_ids"]}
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
        "rebalance_mode": rebalance_mode,
        "begin_ns": begin_ns,
        "end_ns": end_ns,
        "lock_wait_ms": (lock_acquired_ns - lock_begin_ns) / 1e6,
        "capacity_ms": (capacity_end_ns - capacity_begin_ns) / 1e6,
        "worker_drain_ms": (drain_end_ns - capacity_end_ns) / 1e6,
        "rebalance_ms": rebalance_wall_ns / 1e6,
        "total_ms": (end_ns - begin_ns) / 1e6,
        "capacity": capacity,
        "resize_worker": drain,
        "rebalance": rebalance,
        "program_aware": program_aware,
        "before_layout": before,
        "after_layout": after,
        "loaded_lists": len(loaded),
        "evicted_lists": len(evicted),
        "loaded_bytes": sum(int(bytes_by_id[value]) for value in loaded),
        "evicted_bytes": sum(int(bytes_by_id[value]) for value in evicted),
        "resident_digest_before": _digest_ids(before_ids),
        "resident_digest_after": _digest_ids(after_ids),
        "capacity_exact": exact,
        "effect_ready": exact and (
            program_aware is None or bool(program_aware["all_shards_exact"])
        ),
    }


def _arm_mode(arm: str) -> str | None:
    return {
        "ours_program_aware": "program_aware",
        "ours_program_aware_v2": "program_aware_v2",
        "ours_lfu": "lfu",
        "naive_lru": "lru",
        "resize_only": None,
    }[arm]


def _convergence_status(
    points: list[dict[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    delta_limit = float(config["convergence"]["coverage_delta_pp"])
    jaccard_limit = float(config["convergence"]["layout_jaccard"])
    required = int(config["convergence"]["required_consecutive_intervals"])
    intervals = []
    streak = 0
    first_cycle = None
    for previous, current in zip(points, points[1:]):
        delta_pp = 100.0 * (
            float(current["heldout_hit"]["gpu_list_hit_rate"])
            - float(previous["heldout_hit"]["gpu_list_hit_rate"])
        )
        stable = abs(delta_pp) < delta_limit and float(current["layout_jaccard_from_previous_high"]) > jaccard_limit
        streak = streak + 1 if stable else 0
        if streak >= required and first_cycle is None:
            first_cycle = int(current["cycle"])
        intervals.append({
            "from_cycle": int(previous["cycle"]),
            "to_cycle": int(current["cycle"]),
            "coverage_delta_pp": delta_pp,
            "layout_jaccard": float(current["layout_jaccard_from_previous_high"]),
            "stable": stable,
        })
    return {
        "coverage_delta_pp_threshold": delta_limit,
        "layout_jaccard_threshold": jaccard_limit,
        "required_consecutive_intervals": required,
        "converged_within_window": first_cycle is not None,
        "first_converged_cycle": first_cycle,
        "intervals": intervals,
    }


def _run_convergence(
    engine: Any,
    control: Any,
    pool_controllers: Mapping[int, Any],
    workload: dict[str, Any],
    config: dict[str, Any],
    probe_by_query: Mapping[str, list[int]],
    bytes_by_id: Mapping[int, int],
    arm: str,
    initial_layout: Mapping[str, Any],
    max_cycles: int,
    pinned_ids: Iterable[int] = (),
) -> dict[str, Any]:
    low = int(float(config["budget"]["low_per_device_gib"]) * GIB)
    high = int(float(config["budget"]["high_per_device_gib"]) * GIB)
    fill = float(config["budget"]["rebalance_fill_fraction"])
    reserve = int(config["budget"]["rebalance_reserve_bytes"])
    mode = _arm_mode(arm)
    pinned = {int(value) for value in pinned_ids}
    heldout_probes = [probe_by_query[query] for query in workload["heldout_queries"]]
    previous_high_ids = list(initial_layout["resident_ids"])
    cumulative_requests = 0
    points = [{
        "cycle": 0,
        "source_cohort": None,
        "replay_epoch": None,
        "cumulative_training_requests_at_evaluation": 0,
        "heldout_hit": v2._hit(
            heldout_probes,
            set(previous_high_ids) | pinned,
            bytes_by_id,
        ),
        "high_layout": initial_layout,
        "high_layout_metrics": _layout_metrics(
            initial_layout, fill, pinned_ids, bytes_by_id
        ),
        "layout_jaccard_from_previous_high": 1.0,
        "resident_lists_added": 0,
        "resident_lists_removed": 0,
    }]
    cycles = []
    selected_cycles = workload["cycles"][:max_cycles]
    for cycle_index, cycle_spec in enumerate(selected_cycles):
        programs = cycle_spec["programs"]
        active_session_ids = [
            str(program["session_id"])
            for program in programs
        ]
        high_phase = v2._execute_phase(
            engine, programs, "high", source_prefix=f"v3-cycle-{cycle_spec['cycle']}"
        )
        cumulative_requests += int(high_phase["request_count"])
        shrink = _transition(
            engine,
            control,
            pool_controllers,
            target_bytes=low,
            rebalance_mode=mode,
            fill_fraction=fill,
            reserve_bytes=reserve,
            bytes_by_id=bytes_by_id,
            active_session_ids=active_session_ids,
            seed_backing_extent=cycle_index == 0,
        )
        low_probes = v2._phase_probe_rows(programs, "low", probe_by_query)
        low_hit = v2._hit(
            low_probes,
            {
                int(value)
                for value in shrink["after_layout"]["resident_ids"]
            } | pinned,
            bytes_by_id,
        )
        low_phase = v2._execute_phase(
            engine, programs, "low", source_prefix=f"v3-cycle-{cycle_spec['cycle']}"
        )
        cumulative_requests += int(low_phase["request_count"])
        activation_before_expand = _compact_activation(control, len(list(engine._iter_gpu_ivf_shards())))
        expand = _transition(
            engine,
            control,
            pool_controllers,
            target_bytes=high,
            rebalance_mode=mode,
            fill_fraction=fill,
            reserve_bytes=reserve,
            bytes_by_id=bytes_by_id,
            active_session_ids=active_session_ids,
        )
        high_layout = expand["after_layout"]
        high_ids = {int(value) for value in high_layout["resident_ids"]}
        previous_ids = {int(value) for value in previous_high_ids}
        point = {
            "cycle": int(cycle_spec["cycle"]) + 1,
            "source_cohort": int(cycle_spec["source_cohort"]),
            "replay_epoch": int(cycle_spec["replay_epoch"]),
            "cumulative_training_requests_at_evaluation": cumulative_requests,
            "heldout_hit": v2._hit(
                heldout_probes, high_ids | pinned, bytes_by_id
            ),
            "high_layout": high_layout,
            "high_layout_metrics": _layout_metrics(
                high_layout, fill, pinned_ids, bytes_by_id
            ),
            "layout_jaccard_from_previous_high": _jaccard(previous_ids, high_ids),
            "resident_lists_added": len(high_ids - previous_ids),
            "resident_lists_removed": len(previous_ids - high_ids),
        }
        points.append(point)
        post_probes = v2._phase_probe_rows(programs, "post_expand", probe_by_query)
        online_post_hit = v2._hit(
            post_probes, high_ids | pinned, bytes_by_id
        )
        post_phase = v2._execute_phase(
            engine,
            programs,
            "post_expand",
            source_prefix=f"v3-cycle-{cycle_spec['cycle']}",
        )
        cumulative_requests += int(post_phase["request_count"])
        cycles.append({
            "cycle": int(cycle_spec["cycle"]),
            "source_cohort": int(cycle_spec["source_cohort"]),
            "replay_epoch": int(cycle_spec["replay_epoch"]),
            "program_ids": [row["program_id"] for row in programs],
            "high_phase": high_phase,
            "shrink": shrink,
            "low_hit": low_hit,
            "low_phase": low_phase,
            "activation_before_expand": activation_before_expand,
            "expand": expand,
            "fixed_evaluation": point,
            "online_post_hit": online_post_hit,
            "post_phase": post_phase,
            "cumulative_training_requests_after_cycle": cumulative_requests,
        })
        previous_high_ids = list(high_ids)
    return {
        "arm_mode": mode,
        "heldout_program_ids": [row["program_id"] for row in workload["heldout_programs"]],
        "heldout_query_count": len(workload["heldout_queries"]),
        "heldout_query_digest": workload["heldout_query_digest"],
        "cycles": cycles,
        "convergence_points": points,
        "convergence": _convergence_status(points, config),
        "summary": {
            "cycle_count": len(cycles),
            "total_training_requests": cumulative_requests,
            "initial_heldout_list_hit_rate": points[0]["heldout_hit"]["gpu_list_hit_rate"],
            "final_heldout_list_hit_rate": points[-1]["heldout_hit"]["gpu_list_hit_rate"],
            "final_heldout_byte_hit_rate": points[-1]["heldout_hit"]["gpu_byte_hit_rate"],
            "final_resident_payload_fraction": points[-1]["high_layout_metrics"]["resident_payload_fraction"],
            "final_intra_chunk_fragmentation": points[-1]["high_layout_metrics"]["intra_chunk_fragmentation"],
            "final_backing_fragmented_fraction_of_domain": points[-1]["high_layout_metrics"]["backing_extent"]["fragmented_fraction_of_domain"],
            "final_fresh_extent_fragmentation": points[-1]["high_layout_metrics"]["fresh_extent"]["intra_chunk_fragmentation"],
            "final_useful_fraction_of_allocated": points[-1]["high_layout_metrics"]["useful_fraction_of_allocated"],
        },
    }

class _ContinuousProgramLoad:
    """Keep trace-native Program requests outstanding during resize."""

    def __init__(self, engine: Any, requests: list[dict[str, Any]], outstanding: int) -> None:
        if not requests:
            raise ValueError("continuous Program load requires requests")
        self.engine = engine
        self.requests = requests
        self.outstanding = int(outstanding)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        self.threads = [
            threading.Thread(
                target=self._worker,
                args=(slot,),
                daemon=True,
                name=f"v3-overhead-{slot}",
            )
            for slot in range(self.outstanding)
        ]

    def start(self) -> None:
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=310.0)
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError("continuous Program load did not stop")

    def _worker(self, slot: int) -> None:
        index = slot
        while not self.stop_event.is_set():
            request = self.requests[index % len(self.requests)]
            row: dict[str, Any] = {
                "slot": slot,
                "request_index": index % len(self.requests),
                "program_id": request["program_id"],
                "session_id": request["session_id"],
                "submit_ns": time.monotonic_ns(),
            }
            try:
                future = self.engine.search_async(
                    request["query"],
                    num=5,
                    return_score=False,
                    source_id="v3-overhead-running",
                    session_id=request["session_id"],
                )
                result = future.result(timeout=300.0)
                row["complete_ns"] = time.monotonic_ns()
                row["latency_ms"] = (
                    row["complete_ns"] - row["submit_ns"]
                ) / 1e6
                row["result_hash"] = v2._result_hash(result)
                row["error"] = None
            except Exception as exc:
                row["complete_ns"] = time.monotonic_ns()
                row["latency_ms"] = (
                    row["complete_ns"] - row["submit_ns"]
                ) / 1e6
                row["error"] = f"{type(exc).__name__}: {exc}"
                self.stop_event.set()
            with self.lock:
                self.rows.append(row)
            index += self.outstanding

    def snapshot(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.rows)


def _run_overhead(
    engine: Any,
    control: Any,
    pool_controllers: Mapping[int, Any],
    workload: dict[str, Any],
    config: dict[str, Any],
    bytes_by_id: Mapping[int, int],
    arm: str,
    state: str,
    max_cycles: int,
    running_outstanding: int,
) -> dict[str, Any]:
    low = int(float(config["budget"]["low_per_device_gib"]) * GIB)
    high = int(float(config["budget"]["high_per_device_gib"]) * GIB)
    fill = float(config["budget"]["rebalance_fill_fraction"])
    reserve = int(config["budget"]["rebalance_reserve_bytes"])
    mode = _arm_mode(arm)
    selected_cycles = workload["cycles"][:max_cycles]
    requests = [
        request
        for cycle in selected_cycles
        for phase in ("high", "low", "post_expand")
        for request in v2._flatten_phase(cycle["programs"], phase)
    ]
    transitions: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    if state == "idle":
        for cycle_index, cycle_spec in enumerate(selected_cycles):
            programs = cycle_spec["programs"]
            active_session_ids = [
                str(program["session_id"]) for program in programs
            ]
            phase_rows.append(v2._execute_phase(
                engine,
                programs,
                "high",
                source_prefix=f"v3-overhead-idle-{cycle_index}",
            ))
            shrink = _transition(
                engine, control, pool_controllers,
                target_bytes=low, rebalance_mode=mode,
                fill_fraction=fill, reserve_bytes=reserve,
                bytes_by_id=bytes_by_id,
                active_session_ids=active_session_ids,
                seed_backing_extent=cycle_index == 0,
            )
            shrink["cycle"] = cycle_index
            transitions.append(shrink)
            phase_rows.append(v2._execute_phase(
                engine,
                programs,
                "low",
                source_prefix=f"v3-overhead-idle-{cycle_index}",
            ))
            expand = _transition(
                engine, control, pool_controllers,
                target_bytes=high, rebalance_mode=mode,
                fill_fraction=fill, reserve_bytes=reserve,
                bytes_by_id=bytes_by_id,
                active_session_ids=active_session_ids,
            )
            expand["cycle"] = cycle_index
            transitions.append(expand)
            phase_rows.append(v2._execute_phase(
                engine,
                programs,
                "post_expand",
                source_prefix=f"v3-overhead-idle-{cycle_index}",
            ))
        impact = v2._overhead_request_impact(request_rows, transitions)
    else:
        active_session_ids = sorted({
            str(program["session_id"])
            for cycle_spec in selected_cycles
            for program in cycle_spec["programs"]
        })
        phase_rows.append(v2._execute_phase(
            engine,
            selected_cycles[0]["programs"],
            "high",
            source_prefix="v3-overhead-running-bootstrap",
        ))
        load = _ContinuousProgramLoad(engine, requests, int(running_outstanding))
        load.start()
        time.sleep(1.0)
        for cycle_index in range(max_cycles):
            shrink = _transition(
                engine, control, pool_controllers,
                target_bytes=low, rebalance_mode=mode,
                fill_fraction=fill, reserve_bytes=reserve,
                bytes_by_id=bytes_by_id,
                active_session_ids=active_session_ids,
                seed_backing_extent=cycle_index == 0,
            )
            shrink["cycle"] = cycle_index
            transitions.append(shrink)
            time.sleep(0.05)
            expand = _transition(
                engine, control, pool_controllers,
                target_bytes=high, rebalance_mode=mode,
                fill_fraction=fill, reserve_bytes=reserve,
                bytes_by_id=bytes_by_id,
                active_session_ids=active_session_ids,
            )
            expand["cycle"] = cycle_index
            transitions.append(expand)
            time.sleep(0.05)
        time.sleep(1.0)
        load.stop()
        request_rows = load.snapshot()
        impact = v2._overhead_request_impact(request_rows, transitions)

    by_direction = {}
    for direction in ("shrink", "expand"):
        selected = [
            row for row in transitions if row["direction"] == direction
        ]
        by_direction[direction] = {
            "count": len(selected),
            "total_ms": v2._summary(row["total_ms"] for row in selected),
            "lock_wait_ms": v2._summary(
                row["lock_wait_ms"] for row in selected
            ),
            "capacity_ms": v2._summary(
                row["capacity_ms"] for row in selected
            ),
            "worker_drain_ms": v2._summary(
                row["worker_drain_ms"] for row in selected
            ),
            "rebalance_ms": v2._summary(
                row["rebalance_ms"] for row in selected
            ),
            "loaded_bytes": v2._summary(
                row["loaded_bytes"] for row in selected
            ),
            "evicted_bytes": v2._summary(
                row["evicted_bytes"] for row in selected
            ),
        }
    phase_request_count = sum(
        int(row["request_count"]) for row in phase_rows
    )
    return {
        "state": state,
        "arm_mode": mode,
        "cycles": max_cycles,
        "running_outstanding": (
            int(running_outstanding) if state == "running" else 0
        ),
        "trace_native_programs": len({
            request["program_id"] for request in requests
        }),
        "phase_requests": phase_request_count,
        "expected_request_count": phase_request_count + len(request_rows),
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
    if args.low_aggregate_gib is not None:
        gpu_count = int(config["hardware"]["gpu_count"])
        low_aggregate_gib = float(args.low_aggregate_gib)
        high_aggregate_gib = float(
            config["budget"]["high_aggregate_gib"]
        )
        if not 0.0 <= low_aggregate_gib <= high_aggregate_gib:
            raise ValueError(
                "--low-aggregate-gib must be non-negative and no greater than "
                f"the {high_aggregate_gib:g} GiB high budget"
            )
        config["budget"] = dict(config["budget"])
        config["budget"]["low_aggregate_gib"] = low_aggregate_gib
        config["budget"]["low_per_device_gib"] = (
            low_aggregate_gib / gpu_count
        )
    inputs = args.inputs.resolve()
    frozen = _json(inputs / "workloads.json")
    workload = frozen["workloads"][args.workload]
    configured_cycles = int(config["trace_selection"]["cycles"])
    max_cycles = configured_cycles if args.max_cycles is None else int(args.max_cycles)
    if max_cycles <= 0 or max_cycles > configured_cycles:
        raise ValueError(f"max-cycles must be in [1, {configured_cycles}]")
    run_dir = args.output_dir.resolve() / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "traces").mkdir()
    stack_dump_handle = (run_dir / "stack_dumps.log").open(
        "a", encoding="utf-8"
    )
    faulthandler.register(
        signal.SIGUSR1, file=stack_dump_handle, all_threads=True
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(run_dir / "runner.log"), logging.StreamHandler()],
    )
    point_config = {
        "run_id": args.run_id,
        "kind": args.kind,
        "low_aggregate_gib_override": args.low_aggregate_gib,
        "effective_budget": config["budget"],
        "workload": args.workload,
        "arm": args.arm,
        "state": args.state,
        "replicate": args.replicate,
        "max_cycles": max_cycles,
        "running_outstanding": args.running_outstanding,
        "config_sha256": v2._sha256_file(config_path),
        "workloads_sha256": v2._sha256_file(inputs / "workloads.json"),
        "embeddings_sha256": v2._sha256_file(inputs / "embeddings.npz"),
        "effective_policy_config": pa.effective_policy_config(config, args.arm),
    }
    (run_dir / "point_config.json").write_text(
        json.dumps(point_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    data = v2._install_frozen_data_plane(inputs / "embeddings.npz")
    query_to_embedding = {
        query: data["embeddings"][index] for index, query in enumerate(data["queries"])
    }

    import faiss
    from faiss.engine.engine import FaissEngine
    from faiss.engine.faiss_socket_server import FaissSocketServer

    engine = None
    pool_controllers: dict[int, Any] = {}
    error = None
    stages: dict[str, Any] = {}
    pinned_ids: set[int] = set()
    begin_ns = time.monotonic_ns()
    gpu_before = v2._gpu_inventory()
    try:
        engine_config, effective_policy = pa.build_engine_config(
            v2, config, run_dir, args.arm
        )
        engine = FaissEngine(engine_config)
        control = FaissSocketServer(engine, component_name=f"v3-{args.run_id}")
        from faiss.gpu_pool_controller import GpuPoolController

        pool_controllers = {
            int(device): GpuPoolController(int(device))
            for device in engine._gpu_device_ids
        }
        shards = list(engine._iter_gpu_ivf_shards())
        stages["engine"] = {
            "gpu_devices": list(engine._gpu_device_ids),
            "shard_count": len(shards),
            "omp_max_threads": int(faiss.omp_get_max_threads()),
            "index_ntotal": int(engine._cpu_index.ntotal),
            "index_nlist": int(engine._cpu_index.nlist),
            "index_dimension": int(engine._cpu_index.d),
            "resize_worker_fetch_enabled_env": os.environ["FAISS_RESIZE_WORKER_FETCH_ENABLED"],
            "persistent_pool_controller_devices": sorted(pool_controllers),
            "scheduling_strategy": str(engine.config.scheduling_strategy),
            "cluster_policy_type": str(engine.config.cluster_policy_type),
            "cluster_policy_class": type(
                getattr(engine, "_cluster_policy", None)
            ).__name__,
            "enable_cross_session_hot": bool(
                engine.config.enable_cross_session_hot
            ),
            "enable_session_clustering": bool(
                engine.config.enable_session_clustering
            ),
            "effective_policy_config": effective_policy,
        }
        all_queries = list(query_to_embedding)
        embeddings = np.stack([query_to_embedding[query] for query in all_queries])
        probe_rows = v2._query_probes(engine, embeddings, int(config["runtime"]["nprobe"]))
        probe_by_query = dict(zip(all_queries, probe_rows, strict=True))
        stages["probe_inventory"] = {
            "query_count": len(all_queries),
            "nprobe": int(config["runtime"]["nprobe"]),
            "probe_digest": _digest_ids(value for row in probe_rows for value in row),
        }
        bytes_by_id = v2._list_bytes(engine)
        stages["list_payload"] = {
            "list_count": len(bytes_by_id),
            "total_bytes": sum(bytes_by_id.values()),
            "bytes_per_vector": int(engine._cpu_index.d) * 4 + 8,
        }
        initial_cfg = config["initial_layout"]
        high_bytes = int(
            float(config["budget"]["high_per_device_gib"]) * GIB
        )
        with control._maintenance_lock(timeout_s=180.0) as acquired:
            if not control._maintenance_lock_acquired(acquired):
                raise TimeoutError("initial budget reset writer lock timed out")
            reset_rows = _capacity_resize(pool_controllers, high_bytes)
            reset_drain = v2._wait_resize_idle(engine)
        reset_layout = v2._compact_layout(control._cmd_get_pool_layout())
        reset_exact = (
            len(reset_rows) == len(engine._gpu_device_ids)
            and all(
                row["after_actual_bytes"] == high_bytes
                for row in reset_rows
            )
            and reset_layout["pool_total_per_device_bytes"]
            == [high_bytes] * len(reset_rows)
        )
        stages["initial_budget_reset"] = {
            "target_per_device_bytes": high_bytes,
            "capacity": reset_rows,
            "resize_worker": reset_drain,
            "layout": reset_layout,
            "exact": reset_exact,
        }
        if not reset_exact:
            raise RuntimeError(
                "failed to restore all GPU pools to canonical high budget"
            )
        empty_layout = reset_layout
        max_allocatable_list_bytes = max(
            int(chunk["total_bytes"])
            for shard in empty_layout["shards"]
            for chunk in shard["chunks"]
        )
        stages["oversized_pinning"] = _pin_oversized_lists(
            engine,
            bytes_by_id,
            max_allocatable_list_bytes,
        )
        pinned_ids = {
            int(value)
            for value in stages["oversized_pinning"]["pinned_ids"]
        }
        selection = _canonical_selection(
            engine,
            bytes_by_id,
            seed=str(initial_cfg["seed"]),
            target_bytes_per_shard=int(high_bytes * float(initial_cfg["fill_fraction"])),
            max_allocatable_list_bytes=max_allocatable_list_bytes,
        )
        stages["initialization"] = _load_canonical_layout(
            engine, control, selection, bytes_by_id
        )
        initial_layout = stages["initialization"]["loaded_layout"]
        stages["initialization"]["layout_metrics"] = _layout_metrics(
            initial_layout,
            float(initial_cfg["fill_fraction"]),
            pinned_ids,
            bytes_by_id,
        )
        if args.kind == "convergence":
            stages["experiment"] = _run_convergence(
                engine,
                control,
                pool_controllers,
                workload,
                config,
                probe_by_query,
                bytes_by_id,
                args.arm,
                initial_layout,
                max_cycles,
                pinned_ids,
            )
        else:
            stages["experiment"] = _run_overhead(
                engine,
                control,
                pool_controllers,
                workload,
                config,
                bytes_by_id,
                args.arm,
                args.state,
                max_cycles,
                args.running_outstanding,
            )
        stages["final_layout"] = v2._compact_layout(control._cmd_get_pool_layout())
        stages["final_activation"] = _compact_activation(control, len(shards))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logging.exception("V3 point failed")
        (run_dir / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for controller in pool_controllers.values():
            try:
                controller.close()
            except Exception:
                logging.exception("pool controller close failed")
        if engine is not None:
            try:
                engine.shutdown_async(drain=True)
            except Exception:
                logging.exception("engine shutdown failed")
        try:
            faulthandler.unregister(signal.SIGUSR1)
            stack_dump_handle.close()
        except Exception:
            logging.exception("stack dump handle close failed")

    trace_rows = v2._read_jsonl(sorted((run_dir / "traces").glob("*.jsonl")))
    if trace_rows:
        (run_dir / "request_traces_compact.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in trace_rows),
            encoding="utf-8",
        )
    experiment = stages.get("experiment", {})
    if args.kind == "convergence":
        cycles = experiment.get("cycles", [])
        transitions = [
            transition
            for cycle in cycles
            for transition in (
                cycle.get("shrink", {}),
                cycle.get("expand", {}),
            )
        ]
        expected_requests = sum(
            int(cycle[phase]["request_count"])
            for cycle in cycles
            for phase in ("high_phase", "low_phase", "post_phase")
        )
        equal_fill_cycles = [
            cycle.get("fixed_evaluation", {})
            .get("high_layout_metrics", {})
            .get("resident_payload_fraction")
            for cycle in cycles
        ]
    else:
        cycles = []
        transitions = experiment.get("transitions", [])
        expected_requests = int(experiment.get("expected_request_count", 0))
        equal_fill_cycles = []

    initial_metrics = stages.get("initialization", {}).get(
        "layout_metrics", {}
    )
    equal_fill_required = args.arm in {
        "ours_program_aware", "ours_program_aware_v2", "ours_lfu", "naive_lru"
    }
    program_aware_required = args.arm in {
        "ours_program_aware", "ours_program_aware_v2"
    }
    program_aware_v2_required = args.arm == "ours_program_aware_v2"
    program_aware_rows = [
        row.get("program_aware")
        for row in transitions
        if row.get("program_aware") is not None
    ]
    engine_stage = stages.get("engine", {})
    if program_aware_v2_required:
        expected_core_fraction = float(
            config["program_aware_v2_policy"]
            ["active_program_score_params"]
            ["global_core_fraction"]
        )
        program_policy_gate = (
            engine_stage.get("scheduling_strategy") == "ours"
            and engine_stage.get("cluster_policy_type")
            == "active_program_soft_score"
            and engine_stage.get("cluster_policy_class")
            == "_ActiveProgramSoftScorePolicy"
            and engine_stage.get("enable_cross_session_hot") is False
            and engine_stage.get("enable_session_clustering") is False
        )
        program_signal_gate = (
            len(program_aware_rows) == 2 * max_cycles
            and all(
                row.get("selector") == "active_program_soft_score"
                and row.get("all_shards_exact")
                and row.get("program_signal", {}).get("protect_count", -1) == 0
                and row.get("program_signal", {}).get(
                    "active_session_count", 0
                ) > 0
                and row.get("program_signal", {}).get(
                    "active_program_scored_lists", 0
                ) > 0
                and row.get("program_signal", {}).get(
                    "active_program_score_max", 0.0
                ) > 0.0
                and row.get("program_signal", {}).get(
                    "session_footprint_sessions", 0
                ) > 0
                and abs(
                    float(row.get("program_signal", {}).get(
                        "global_core_fraction", 0.0
                    )) - expected_core_fraction
                ) < 1e-9
                for row in program_aware_rows
            )
        )
        program_budget_guardrail_gate = (
            len(transitions) == 2 * max_cycles
            and all(transition.get("rebalance") for transition in transitions)
            and all(
                shard.get("selection_strategy")
                == "active_program_soft_score_budget_guardrail"
                and (
                    shard.get("target_payload_bytes", 0) == 0
                    or shard.get("global_core_bytes", 0) > 0
                )
                and shard.get("program_only_bytes_vs_lfu", 0)
                <= 0.15 * shard.get("target_payload_bytes", 0)
                for transition in transitions
                for shard in transition.get("rebalance", [])
            )
            and all(
                transition.get("target_per_device_bytes", 0) == 0
                or sum(
                    shard.get("selected_active_program_scored_count", 0)
                    for shard in transition.get("rebalance", [])
                ) > 0
                for transition in transitions
            )
        )
    elif program_aware_required:
        program_policy_gate = (
            engine_stage.get("scheduling_strategy") == "ours"
            and engine_stage.get("cluster_policy_type")
            == "session_aware_unified_score"
            and engine_stage.get("cluster_policy_class")
            == "_SessionAwareUnifiedScorePolicy"
            and engine_stage.get("enable_cross_session_hot") is True
            and engine_stage.get("enable_session_clustering") is True
        )
        program_signal_gate = (
            len(program_aware_rows) == 2 * max_cycles
            and all(
                row.get("selector") == "session_aware_unified_score"
                and row.get("all_shards_exact")
                and row.get("program_signal", {}).get("protect_count", 0) > 0
                and row.get("program_signal", {}).get(
                    "session_footprint_sessions", 0
                ) > 0
                and row.get("program_signal", {}).get(
                    "session_cluster_sessions", 0
                ) > 0
                for row in program_aware_rows
            )
        )
        program_budget_guardrail_gate = True
    else:
        program_policy_gate = True
        program_signal_gate = True
        program_budget_guardrail_gate = True
    gates = {
        "four_gpus": (
            len(gpu_before) == 4
            and stages.get("engine", {}).get("gpu_devices") == [0, 1, 2, 3]
        ),
        "four_shards": stages.get("engine", {}).get("shard_count") == 4,
        "omp_one": stages.get("engine", {}).get("omp_max_threads") == 1,
        "initial_budget_reset_exact": (
            stages.get("initial_budget_reset", {}).get("exact") is True
        ),
        "frozen_encoder_complete": (
            stages.get("probe_inventory", {}).get("query_count")
            == frozen["unique_queries"]
        ),
        "canonical_layout_exact": (
            bool(stages.get("initialization"))
            and stages.get("initialization", {})
            .get("loaded_layout", {})
            .get("resident_count", 0)
            == sum(
                row.get("selected_count", 0)
                for row in stages.get("initialization", {}).get(
                    "selection", []
                )
            )
        ),
        "oversized_lists_pinned": (
            stages.get("oversized_pinning", {}).get("pinned_count", 0)
            == sum(
                row.get("candidate_count", 0)
                for row in stages.get("oversized_pinning", {}).get(
                    "shards", []
                )
            )
            and stages.get("oversized_pinning", {}).get(
                "pinned_count", 0
            ) > 0
        ),
        "canonical_fill_target": (
            initial_metrics.get("resident_payload_fraction") is not None
            and abs(
                float(initial_metrics.get("resident_payload_fraction", 0.0))
                - float(config["initial_layout"]["fill_fraction"])
            )
            <= 0.01
        ),
        "activation_reset": (
            stages.get("initialization", {})
            .get("activation_after_reset", {})
            .get("nonzero_any_stats")
            == 0
        ),
        "all_transitions_exact": (
            len(transitions) == 2 * max_cycles
            and all(
                row.get("capacity_exact") and row.get("effect_ready")
                for row in transitions
            )
        ),
        "trace_rows_complete": len(trace_rows) == expected_requests,
        "program_aware_policy_if_required": program_policy_gate,
        "program_signals_consumed_if_required": program_signal_gate,
        "program_aware_v2_budget_guardrail_if_required": (
            program_budget_guardrail_gate
        ),
    }
    if args.kind == "convergence":
        gates.update({
            "cycle_count": len(cycles) == max_cycles,
            "heldout_nonempty": experiment.get(
                "heldout_query_count", 0
            ) > 0,
            "fixed_evaluation_count": len(
                experiment.get("convergence_points", [])
            ) == max_cycles + 1,
            "equal_fill_if_required": (
                all(
                    value is not None
                    and abs(
                        float(value)
                        - float(
                            config["budget"]["rebalance_fill_fraction"]
                        )
                    )
                    <= 0.01
                    for value in equal_fill_cycles
                )
                if equal_fill_required else True
            ),
        })
    else:
        impact = experiment.get("request_impact", {})
        final_layout = stages.get("final_layout", {})
        final_metrics = (
            _layout_metrics(
                final_layout,
                float(config["budget"]["rebalance_fill_fraction"]),
                pinned_ids,
                bytes_by_id,
            )
            if final_layout else {}
        )
        gates.update({
            "overhead_cycle_count": (
                experiment.get("cycles") == max_cycles
            ),
            "trace_native_programs": (
                experiment.get("trace_native_programs", 0) > 1
            ),
            "request_errors_zero": impact.get("error_count", 0) == 0,
            "running_requests_in_flight": (
                all(
                    int(row.get("requests_in_flight_at_start", 0))
                    == int(args.running_outstanding)
                    for row in transitions
                )
                if args.state == "running"
                else all(
                    int(row.get("requests_in_flight_at_start", 0)) == 0
                    for row in transitions
                )
            ),
            "running_requests_overlap": (
                all(
                    int(row.get("requests_overlapping", 0)) > 0
                    for row in transitions
                )
                if args.state == "running" else True
            ),
            "running_baseline_and_overlap_samples": (
                impact.get("overlap_latency_ms", {}).get("count", 0) > 0
                and impact.get("nonoverlap_latency_ms", {}).get(
                    "count", 0
                ) > 0
                if args.state == "running" else True
            ),
            "final_high_fill": (
                final_metrics.get("resident_payload_fraction") is not None
                and abs(
                    float(final_metrics["resident_payload_fraction"])
                    - float(
                        config["budget"]["rebalance_fill_fraction"]
                    )
                )
                <= 0.01
            ),
            # The fresh extent must be completely releasable on the next
            # shrink. Backing holes do not block capacity release, but are
            # still bounded to 1% of the retained extent so that extent
            # isolation cannot hide poor effective-memory utilization.
            "extent_metadata_complete": bool(
                final_metrics.get("extent_metadata_complete", False)
            ),
            "final_extent_partition_exact": (
                final_metrics.get("backing_extent", {}).get(
                    "pool_total_bytes"
                )
                == int(
                    float(config["budget"]["low_per_device_gib"]) * GIB
                ) * len(final_layout.get("shards", []))
                and final_metrics.get("fresh_extent", {}).get(
                    "pool_total_bytes"
                )
                == (
                    int(
                        float(config["budget"]["high_per_device_gib"]) * GIB
                    )
                    - int(
                        float(config["budget"]["low_per_device_gib"]) * GIB
                    )
                ) * len(final_layout.get("shards", []))
            ),
            "final_releasable_extent_fragmentation_negligible": (
                final_metrics.get("fresh_extent", {}).get(
                    "intra_chunk_fragmentation"
                ) is not None
                and float(final_metrics["fresh_extent"][
                    "intra_chunk_fragmentation"
                ])
                <= float(config["budget"][
                    "negligible_fragmentation_fraction"
                ])
            ),
            "final_backing_fragmentation_bounded": (
                final_metrics.get("backing_extent", {}).get(
                    "fragmented_fraction_of_domain"
                ) is not None
                and float(final_metrics["backing_extent"][
                    "fragmented_fraction_of_domain"
                ]) <= 0.01
            ),
            # Compatibility key: now represents fragmentation that affects
            # capacity reclamation plus the explicit backing-space bound.
            "final_fragmentation_negligible": (
                final_metrics.get("fresh_extent", {}).get(
                    "intra_chunk_fragmentation"
                ) is not None
                and float(final_metrics["fresh_extent"][
                    "intra_chunk_fragmentation"
                ])
                <= float(config["budget"][
                    "negligible_fragmentation_fraction"
                ])
                and final_metrics.get("backing_extent", {}).get(
                    "fragmented_fraction_of_domain"
                ) is not None
                and float(final_metrics["backing_extent"][
                    "fragmented_fraction_of_domain"
                ]) <= 0.01
            ),
        })
    report = {
        "schema_version": "uam.faiss-program-aware-point-report.v3",
        "runner_version": RUNNER_VERSION,
        "run_id": args.run_id,
        "kind": args.kind,
        "workload": args.workload,
        "arm": args.arm,
        "state": args.state if args.kind == "overhead" else None,
        "replicate": args.replicate,
        "max_cycles": max_cycles,
        "effective_budget": config["budget"],
        "retrieval_only": True,
        "stationary_replay": True,
        "fixed_evaluation_non_perturbing": True,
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
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "valid": report["valid"],
        "error": error,
        "duration_s": report["duration_s"],
        "gates": gates,
        "summary": stages.get("experiment", {}).get("summary"),
        "convergence": stages.get("experiment", {}).get("convergence"),
    }, indent=2, sort_keys=True))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "experiment.json")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workload", choices=["search_r1", "deep_research"], required=True)
    parser.add_argument(
        "--arm",
        choices=[
            "ours_program_aware", "ours_program_aware_v2", "ours_lfu",
            "naive_lru", "resize_only"
        ],
        required=True,
    )
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--max-cycles", type=int)
    parser.add_argument("--low-aggregate-gib", type=float)
    parser.add_argument(
        "--kind",
        choices=["convergence", "overhead"],
        default="convergence",
    )
    parser.add_argument(
        "--state",
        choices=["idle", "running"],
        default="idle",
    )
    parser.add_argument("--running-outstanding", type=int, default=32)
    args = parser.parse_args()
    if args.kind == "overhead" and args.arm not in {
        "ours_program_aware", "ours_program_aware_v2"
    }:
        parser.error("overhead mode requires a Program-aware arm")
    if args.running_outstanding <= 0:
        parser.error("--running-outstanding must be positive")
    return args


if __name__ == "__main__":
    outcome = run(parse_args())
    raise SystemExit(0 if outcome["valid"] else 1)
