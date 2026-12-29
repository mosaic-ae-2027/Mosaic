"""Program-aware configuration, retention selection, and equal-fill IVF migration."""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


def effective_policy_config(
    config: Mapping[str, Any], arm: str
) -> dict[str, Any]:
    if arm == "ours_program_aware":
        return dict(config["program_aware_policy"])
    if arm == "ours_program_aware_v2":
        return dict(config["program_aware_v2_policy"])
    return {
        "scheduling_strategy": "naive",
        "cluster_policy_type": "backend_lfu",
        "enable_cross_session_hot": False,
        "enable_session_clustering": False,
    }


def build_engine_config(
    v2: Any, config: Mapping[str, Any], run_dir: Path, arm: str
) -> tuple[Any, dict[str, Any]]:
    engine_config = v2._build_engine_config(config, run_dir)
    policy_config = effective_policy_config(config, arm)
    for key, value in policy_config.items():
        setattr(engine_config, key, value)
    return engine_config, policy_config


def _protect_set(policy: Any) -> set[int]:
    for method_name in ("_get_protect_set", "_merged_protect_set"):
        method = getattr(policy, method_name, None)
        if callable(method):
            return {int(value) for value in method()}
    return set()


def _signal_snapshot(
    engine: Any, policy: Any, digest_ids: Callable[[Iterable[int]], str]
) -> dict[str, Any]:
    protect = _protect_set(policy)
    footprint = getattr(engine, "_session_footprint", None)
    popularity = getattr(engine, "_global_popularity", None)
    registry = getattr(engine, "_session_cluster_registry", None)
    hint_weight = getattr(engine, "_hint_weight", None) or {}
    sessions_per_cluster = (
        registry.sessions_per_cluster() if registry is not None else {}
    )
    active_sessions = (
        policy.active_sessions()
        if callable(getattr(policy, "active_sessions", None)) else frozenset()
    )
    program_scores = (
        policy.program_score_snapshot()
        if callable(getattr(policy, "program_score_snapshot", None)) else {}
    )
    return {
        "policy_class": type(policy).__name__,
        "selector": (
            "active_program_soft_score"
            if type(policy).__name__ == "_ActiveProgramSoftScorePolicy"
            else "session_aware_unified_score"
        ),
        "protect_count": len(protect),
        "protect_digest": digest_ids(protect),
        "active_session_count": len(active_sessions),
        "active_session_ids": sorted(active_sessions),
        "active_program_scored_lists": len(program_scores),
        "active_program_score_max": max(program_scores.values(), default=0.0),
        "session_footprint_sessions": (
            int(footprint.session_count()) if footprint is not None else 0
        ),
        "global_popularity_queries": (
            int(popularity.query_count()) if popularity is not None else 0
        ),
        "global_popularity_tracked": (
            int(popularity.total_tracked()) if popularity is not None else 0
        ),
        "global_hot_count": int(popularity.size()) if popularity is not None else 0,
        "session_cluster_count": (
            int(registry.cluster_count()) if registry is not None else 0
        ),
        "session_cluster_sessions": (
            int(registry.session_count()) if registry is not None else 0
        ),
        "sessions_per_cluster": {
            str(key): int(value) for key, value in sessions_per_cluster.items()
        },
        "hint_weight_nonzero": sum(
            float(value) != 0.0 for value in hint_weight.values()
        ),
        "alpha_lfu": float(
            getattr(policy, "_alpha", getattr(policy, "_lfu_weight", 0.0))
        ),
        "beta_protect": float(
            getattr(policy, "_beta", getattr(policy, "_program_weight", 0.0))
        ),
        "gamma_hint": float(
            getattr(
                policy, "_gamma", getattr(policy, "_predictive_hint_weight", 0.0)
            )
        ),
        "global_core_fraction": float(
            getattr(policy, "_global_core_fraction", 0.0)
        ),
    }


def _selection(
    engine: Any,
    bytes_by_id: Mapping[int, int],
    *,
    target_payload_bytes_per_shard: int,
    max_allocatable_list_bytes: int,
    digest_ids: Callable[[Iterable[int]], str],
    active_session_ids: Iterable[str] = (),
    resident_ids_by_shard: Mapping[int, Iterable[int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    policy = getattr(engine, "_cluster_policy", None)
    policy_name = type(policy).__name__ if policy is not None else None
    supported = {
        "_SessionAwareUnifiedScorePolicy",
        "_ActiveProgramSoftScorePolicy",
    }
    if policy_name not in supported:
        raise RuntimeError(
            "Program-aware rebalance requires a supported Program policy, "
            f"got {policy_name}"
        )
    soft_active = policy_name == "_ActiveProgramSoftScorePolicy"
    if soft_active:
        policy.set_active_sessions(active_session_ids)
    engine._refresh_cluster_stats(force=True)
    stats_snapshot = dict(
        getattr(engine, "_cluster_stats_last_snapshot", {}) or {}
    )
    signal = _signal_snapshot(engine, policy, digest_ids)
    protect = _protect_set(policy)
    pinned_all = {
        int(value)
        for value in getattr(engine, "_all_pinned_list_ids", lambda: set())()
    }

    def greedy_select(
        ranked_ids: Iterable[int], budget: int, selected: set[int]
    ) -> tuple[set[int], int]:
        used = sum(int(bytes_by_id[list_id]) for list_id in selected)
        for list_id in ranked_ids:
            if list_id in selected:
                continue
            size = int(bytes_by_id[list_id])
            if used + size <= int(budget):
                selected.add(list_id)
                used += size
        return selected, used

    selections = []
    for shard_id, owned_raw in enumerate(engine._list_ids_per_shard):
        owned = {int(value) for value in owned_raw}
        pinned = owned & pinned_all
        resident_ids = {
            int(value)
            for value in (resident_ids_by_shard or {}).get(shard_id, ())
        }
        eligible = [
            int(list_id)
            for list_id in owned_raw
            if 0
            < int(bytes_by_id.get(int(list_id), 0))
            <= int(max_allocatable_list_bytes)
            and int(list_id) not in pinned
        ]
        stats = {
            list_id: {
                "probe_count": int(
                    stats_snapshot.get(list_id, {}).get("probe_count", 0)
                ),
                "load_count": int(
                    stats_snapshot.get(list_id, {}).get("load_count", 0)
                ),
                "last_probe_ts": int(
                    stats_snapshot.get(list_id, {}).get("last_probe_ts", 0)
                ),
            }
            for list_id in eligible
        }
        lfu_ranked = sorted(
            eligible,
            key=lambda list_id: (
                int(stats[list_id]["probe_count"]),
                list_id in resident_ids,
                -int(list_id),
            ),
            reverse=True,
        )
        lfu_full, _ = greedy_select(
            lfu_ranked, int(target_payload_bytes_per_shard), set()
        )

        if soft_active:
            scores, components = policy.score_snapshot(stats)
            soft_key = lambda list_id: (
                float(scores[list_id]),
                int(stats[list_id]["probe_count"]),
                list_id in resident_ids,
                -int(list_id),
            )
            ranked = sorted(eligible, key=soft_key, reverse=True)
            core_budget = int(
                int(target_payload_bytes_per_shard)
                * float(policy._global_core_fraction)
            )
            desired, core_bytes = greedy_select(lfu_ranked, core_budget, set())
            core_ids = set(desired)
            desired, retained_bytes = greedy_select(
                ranked, int(target_payload_bytes_per_shard), desired
            )
            program_only = desired - lfu_full
            selection_strategy = "active_program_soft_score_budget_guardrail"
            eviction_order = sorted(
                (list_id for list_id in eligible if list_id not in desired),
                key=soft_key,
            )
        else:
            protect_snapshot = frozenset(protect)
            score = getattr(policy, "_score", None)
            if not callable(score):
                raise RuntimeError(
                    "Program-aware policy does not expose unified score"
                )

            def retention_key(list_id: int) -> tuple[int, float, int, int]:
                return (
                    1 if list_id in protect_snapshot else 0,
                    float(score(list_id, stats[list_id], protect_snapshot)),
                    int(stats[list_id]["probe_count"]),
                    -int(list_id),
                )

            ranked = sorted(eligible, key=retention_key, reverse=True)
            desired, retained_bytes = greedy_select(
                ranked, int(target_payload_bytes_per_shard), set()
            )
            core_ids = set()
            core_bytes = 0
            program_only = set()
            components = {}
            selection_strategy = "three_tier_unified_score_snapshot"
            eviction_order = sorted(
                (list_id for list_id in eligible if list_id not in desired),
                key=retention_key,
            )
        elastic_desired = set(desired)
        desired |= pinned
        selections.append(
            {
                "shard_id": shard_id,
                "eligible_count": len(eligible),
                "nonzero_probe_count": sum(
                    int(
                        stats_snapshot.get(list_id, {}).get("probe_count", 0)
                    )
                    > 0
                    for list_id in eligible
                ),
                "target_payload_bytes": int(target_payload_bytes_per_shard),
                "selected_count": len(desired),
                "selected_bytes": retained_bytes,
                "elastic_selected_count": len(elastic_desired),
                "pinned_count": len(pinned),
                "pinned_bytes": sum(
                    int(bytes_by_id[list_id]) for list_id in pinned
                ),
                "pinned_ids": sorted(pinned),
                "total_selected_bytes_including_pinned": (
                    retained_bytes
                    + sum(int(bytes_by_id[list_id]) for list_id in pinned)
                ),
                "target_fill_attainment": (
                    retained_bytes / int(target_payload_bytes_per_shard)
                    if target_payload_bytes_per_shard
                    else None
                ),
                "selected_digest": digest_ids(desired),
                "selected_protected_count": len(desired & protect),
                "eligible_protected_count": len(set(eligible) & protect),
                "selection_strategy": selection_strategy,
                "ranked_candidates": len(ranked),
                "coldest_evicted_head": eviction_order[:32],
                "global_core_count": len(core_ids),
                "global_core_bytes": core_bytes,
                "global_core_fraction_of_target": (
                    core_bytes / int(target_payload_bytes_per_shard)
                    if target_payload_bytes_per_shard else 0.0
                ),
                "program_only_count_vs_lfu": len(program_only),
                "program_only_bytes_vs_lfu": sum(
                    int(bytes_by_id[list_id]) for list_id in program_only
                ),
                "selected_active_program_scored_count": sum(
                    components.get(list_id, {}).get("active_program", 0.0) > 0.0
                    for list_id in elastic_desired
                ),
                "selected_ids": sorted(desired),
            }
        )
    return selections, signal


def rebalance(
    engine: Any,
    target_bytes: int,
    fill_fraction: float,
    reserve_bytes: int,
    bytes_by_id: Mapping[int, int],
    *,
    layout: Mapping[str, Any],
    digest_ids: Callable[[Iterable[int]], str],
    force_compact: bool = False,
    allocation_domain: str | None = None,
    active_session_ids: Iterable[str] = (),
    return_desired_ids: bool = False,
) -> (
    tuple[list[dict[str, Any]], dict[str, Any]]
    | tuple[
        list[dict[str, Any]],
        dict[str, Any],
        dict[int, set[int]],
    ]
):
    """Apply the engine's Program-aware policy to shrink and refill selection."""
    from faiss import gpu_wrappers
    chunks = [
        chunk for shard in layout["shards"] for chunk in shard["chunks"]
    ]
    if not chunks:
        raise RuntimeError("Program-aware rebalance cannot find pool chunks")
    if allocation_domain == "backing":
        domain_chunks = [
            chunk for chunk in chunks
            if not bool(chunk.get("fresh_extent", False))
        ]
    elif allocation_domain == "fresh":
        domain_chunks = [
            chunk for chunk in chunks
            if bool(chunk.get("fresh_extent", False))
        ]
    else:
        domain_chunks = chunks
    if not domain_chunks:
        domain_chunks = chunks
    max_allocatable = max(
        int(chunk["total_bytes"])
        for chunk in domain_chunks
    )
    target_payload = max(
        0,
        int(int(target_bytes) * float(fill_fraction)) - int(reserve_bytes),
    )
    before_by_shard = {
        int(row["shard_id"]): {
            int(value) for value in row["resident_ids"]
        }
        for row in layout["shards"]
    }
    selection, signal = _selection(
        engine,
        bytes_by_id,
        target_payload_bytes_per_shard=target_payload,
        max_allocatable_list_bytes=max_allocatable,
        digest_ids=digest_ids,
        active_session_ids=active_session_ids,
        resident_ids_by_shard=before_by_shard,
    )
    shards = list(engine._iter_gpu_ivf_shards())

    def resident_ids(shard: Any) -> set[int]:
        return {
            int(row["list_id"])
            for row in gpu_wrappers.get_resident_list_ptrs(shard)
        }

    def apply_one(row: Mapping[str, Any]) -> dict[str, Any]:
        shard_id = int(row["shard_id"])
        shard = shards[shard_id]
        desired = {int(value) for value in row["selected_ids"]}
        before_ids = before_by_shard[shard_id]
        evict_ops = []
        load_ops = []

        def ordered(list_ids: Iterable[int]) -> list[int]:
            return sorted(
                {int(value) for value in list_ids},
                key=lambda value: (-int(bytes_by_id[value]), value),
            )

        def result_values(raw: Any, expected: int) -> list[int]:
            if hasattr(raw, "tolist"):
                values = [int(value) for value in raw.tolist()]
            elif isinstance(raw, (list, tuple)):
                values = [int(value) for value in raw]
            else:
                values = [int(raw)]
            if len(values) != expected:
                raise RuntimeError(
                    f"batch migration returned {len(values)} values, "
                    f"expected {expected}"
                )
            return values

        def evict_many(list_ids: Iterable[int], phase: str) -> None:
            ids = ordered(list_ids)
            if not ids:
                return
            values = result_values(
                gpu_wrappers.evict_ivf_lists(shard, ids), len(ids)
            )
            evict_ops.extend(
                {"list_id": list_id, "bytes": actual, "phase": phase}
                for list_id, actual in zip(ids, values)
            )

        def load_many(list_ids: Iterable[int], phase: str) -> None:
            ids = ordered(list_ids)
            if not ids:
                return
            values = result_values(
                gpu_wrappers.load_ivf_lists(
                    shard, ids, allocation_domain=allocation_domain
                ),
                len(ids),
            )
            load_ops.extend(
                {"list_id": list_id, "bytes": actual, "phase": phase}
                for list_id, actual in zip(ids, values)
            )

        if force_compact:
            # Before shrink, repack the selected hot region from an empty shard
            # so the pool can release whole chunks without callback eviction.
            evict_many(before_ids, "compact")
            load_many(desired, "compact")
            after_delta = resident_ids(shard)
            compaction_fallback = False
        else:
            evict_many(before_ids - desired, "delta")
            load_many(desired - before_ids, "delta")
            after_delta = resident_ids(shard)
            compaction_fallback = after_delta != desired
            if compaction_fallback:
                # A delta load can fail despite sufficient aggregate bytes when
                # free space is fragmented. Repack in deterministic size order.
                evict_many(after_delta, "compact")
                load_many(desired, "compact")

        backing_promoted_count = 0
        backing_promoted_bytes = 0
        if allocation_domain == "backing" and desired:
            ids = ordered(desired)
            values = result_values(
                gpu_wrappers.move_ivf_lists_to_backing_extent(shard, ids),
                len(ids),
            )
            for list_id, actual in zip(ids, values):
                if actual <= 0:
                    continue
                backing_promoted_count += 1
                backing_promoted_bytes += actual
                evict_ops.append({
                    "list_id": list_id,
                    "bytes": actual,
                    "phase": "promote_backing",
                })
                load_ops.append({
                    "list_id": list_id,
                    "bytes": actual,
                    "phase": "promote_backing",
                })
        final_ids = resident_ids(shard)
        if final_ids != desired:
            raise RuntimeError(
                f"Program-aware exact layout failed on shard {shard_id}: "
                f"missing={len(desired - final_ids)} "
                f"extra={len(final_ids - desired)}"
            )
        return {
            **{
                key: value
                for key, value in row.items()
                if key != "selected_ids"
            },
            "selector": signal["selector"],
            "before_count": len(before_ids),
            "before_digest": digest_ids(before_ids),
            "logical_evicted_count": len(before_ids - desired),
            "logical_loaded_count": len(desired - before_ids),
            "physical_evict_operations": len(evict_ops),
            "physical_load_operations": len(load_ops),
            "physical_evicted_bytes": sum(
                item["bytes"] for item in evict_ops
            ),
            "physical_loaded_bytes": sum(
                item["bytes"] for item in load_ops
            ),
            "compaction_forced": bool(force_compact),
            "compaction_fallback": compaction_fallback,
            "allocation_domain": allocation_domain,
            "backing_promoted_count": backing_promoted_count,
            "backing_promoted_bytes": backing_promoted_bytes,
            "final_count": len(final_ids),
            "final_digest": digest_ids(final_ids),
            "final_exact": final_ids == desired,
        }

    start_ns = time.monotonic_ns()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(shards)
    ) as pool:
        rows = list(pool.map(apply_one, selection))
    diagnostic = {
        "selector": signal["selector"],
        "duration_ms": (time.monotonic_ns() - start_ns) / 1e6,
        "program_signal": signal,
        "all_shards_exact": all(row["final_exact"] for row in rows),
        "compaction_forced_shards": sum(
            row["compaction_forced"] for row in rows
        ),
        "compaction_fallback_shards": sum(
            row["compaction_fallback"] for row in rows
        ),
        "allocation_domain": allocation_domain,
        "backing_promoted_count": sum(
            row["backing_promoted_count"] for row in rows
        ),
        "backing_promoted_bytes": sum(
            row["backing_promoted_bytes"] for row in rows
        ),
    }
    sorted_rows = sorted(rows, key=lambda row: row["shard_id"])
    if return_desired_ids:
        desired_ids = {
            int(row["shard_id"]): {
                int(value) for value in row["selected_ids"]
            }
            for row in selection
        }
        return sorted_rows, diagnostic, desired_ids
    return sorted_rows, diagnostic


def restore_selected(
    engine: Any,
    desired_ids_by_shard: Mapping[int, Iterable[int]],
    bytes_by_id: Mapping[int, int],
    *,
    digest_ids: Callable[[Iterable[int]], str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Restore the exact preselected layout after pool capacity shrink.

    Capacity shrink may reclaim chunks that still contain selected hot lists.
    Restore only those lists. If the reduced pool is fragmented, repack inside
    the already reduced physical capacity as a correctness fallback.
    """
    from faiss import gpu_wrappers

    shards = list(engine._iter_gpu_ivf_shards())
    expected_shards = set(range(len(shards)))
    supplied_shards = {int(value) for value in desired_ids_by_shard}
    if supplied_shards != expected_shards:
        raise RuntimeError(
            "Program-aware restore shard mismatch: "
            f"expected={sorted(expected_shards)} "
            f"supplied={sorted(supplied_shards)}"
        )

    def resident_ids(shard: Any) -> set[int]:
        return {
            int(row["list_id"])
            for row in gpu_wrappers.get_resident_list_ptrs(shard)
        }

    def apply_one(shard_id: int) -> dict[str, Any]:
        shard = shards[shard_id]
        desired = {
            int(value) for value in desired_ids_by_shard[shard_id]
        }
        before_ids = resident_ids(shard)
        evict_ops = []
        load_ops = []

        def ordered(list_ids: Iterable[int]) -> list[int]:
            return sorted(
                {int(value) for value in list_ids},
                key=lambda value: (-int(bytes_by_id[value]), value),
            )

        def result_values(raw: Any, expected: int) -> list[int]:
            if hasattr(raw, "tolist"):
                values = [int(value) for value in raw.tolist()]
            elif isinstance(raw, (list, tuple)):
                values = [int(value) for value in raw]
            else:
                values = [int(raw)]
            if len(values) != expected:
                raise RuntimeError(
                    f"batch migration returned {len(values)} values, "
                    f"expected {expected}"
                )
            return values

        def evict_many(list_ids: Iterable[int], phase: str) -> None:
            ids = ordered(list_ids)
            if not ids:
                return
            values = result_values(
                gpu_wrappers.evict_ivf_lists(shard, ids), len(ids)
            )
            evict_ops.extend(
                {"list_id": list_id, "bytes": actual, "phase": phase}
                for list_id, actual in zip(ids, values)
            )

        def load_many(list_ids: Iterable[int], phase: str) -> None:
            ids = ordered(list_ids)
            if not ids:
                return
            values = result_values(
                gpu_wrappers.load_ivf_lists(shard, ids), len(ids)
            )
            load_ops.extend(
                {"list_id": list_id, "bytes": actual, "phase": phase}
                for list_id, actual in zip(ids, values)
            )

        evict_many(before_ids - desired, "capacity_delta")
        load_many(desired - before_ids, "capacity_delta")
        after_delta = resident_ids(shard)
        compaction_fallback = after_delta != desired
        if compaction_fallback:
            evict_many(after_delta, "capacity_compact")
            load_many(desired, "capacity_compact")
        final_ids = resident_ids(shard)
        if final_ids != desired:
            raise RuntimeError(
                f"Program-aware capacity restore failed on shard {shard_id}: "
                f"missing={len(desired - final_ids)} "
                f"extra={len(final_ids - desired)}"
            )
        return {
            "shard_id": shard_id,
            "desired_count": len(desired),
            "desired_digest": digest_ids(desired),
            "before_count": len(before_ids),
            "before_digest": digest_ids(before_ids),
            "logical_evicted_count": len(before_ids - desired),
            "logical_loaded_count": len(desired - before_ids),
            "physical_evict_operations": len(evict_ops),
            "physical_load_operations": len(load_ops),
            "physical_evicted_bytes": sum(
                item["bytes"] for item in evict_ops
            ),
            "physical_loaded_bytes": sum(
                item["bytes"] for item in load_ops
            ),
            "compaction_fallback": compaction_fallback,
            "final_count": len(final_ids),
            "final_digest": digest_ids(final_ids),
            "final_exact": final_ids == desired,
        }

    start_ns = time.monotonic_ns()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(shards)
    ) as pool:
        rows = list(pool.map(apply_one, range(len(shards))))
    diagnostic = {
        "duration_ms": (time.monotonic_ns() - start_ns) / 1e6,
        "all_shards_exact": all(row["final_exact"] for row in rows),
        "compaction_fallback_shards": sum(
            row["compaction_fallback"] for row in rows
        ),
        "physical_evicted_bytes": sum(
            row["physical_evicted_bytes"] for row in rows
        ),
        "physical_loaded_bytes": sum(
            row["physical_loaded_bytes"] for row in rows
        ),
    }
    return sorted(rows, key=lambda row: row["shard_id"]), diagnostic


def merge_shrink_rows(
    prepared_rows: Iterable[Mapping[str, Any]],
    restored_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Combine pre-capacity eviction and post-capacity restore accounting."""
    prepared = {int(row["shard_id"]): row for row in prepared_rows}
    restored = {int(row["shard_id"]): row for row in restored_rows}
    if set(prepared) != set(restored):
        raise RuntimeError(
            "Program-aware shrink accounting shard mismatch: "
            f"prepared={sorted(prepared)} restored={sorted(restored)}"
        )
    merged = []
    for shard_id in sorted(prepared):
        before = prepared[shard_id]
        after = restored[shard_id]
        if str(before["final_digest"]) != str(after["desired_digest"]):
            raise RuntimeError(
                "Program-aware selected layout changed across capacity resize "
                f"on shard {shard_id}"
            )
        exact = bool(before["final_exact"] and after["final_exact"])
        row = dict(before)
        row.update(
            {
                "physical_evict_operations": int(
                    before["physical_evict_operations"]
                )
                + int(after["physical_evict_operations"]),
                "physical_load_operations": int(
                    before["physical_load_operations"]
                )
                + int(after["physical_load_operations"]),
                "physical_evicted_bytes": int(
                    before["physical_evicted_bytes"]
                )
                + int(after["physical_evicted_bytes"]),
                "physical_loaded_bytes": int(
                    before["physical_loaded_bytes"]
                )
                + int(after["physical_loaded_bytes"]),
                "compaction_fallback": bool(
                    before["compaction_fallback"]
                    or after["compaction_fallback"]
                ),
                "capacity_restore_before_count": int(
                    after["before_count"]
                ),
                "capacity_restore_loaded_count": int(
                    after["logical_loaded_count"]
                ),
                "capacity_restore_loaded_bytes": int(
                    after["physical_loaded_bytes"]
                ),
                "capacity_restore_compaction_fallback": bool(
                    after["compaction_fallback"]
                ),
                "final_count": int(after["final_count"]),
                "final_digest": str(after["final_digest"]),
                "final_exact": exact,
                "shrink_strategy": "delta_capacity_restore",
            }
        )
        if not exact:
            raise RuntimeError(
                f"Program-aware merged shrink is not exact on shard {shard_id}"
            )
        merged.append(row)
    return merged
