#!/usr/bin/env python3
"""Build a minimal runtime contract from two live model configurations.

The contract binds the component-opaque online controllers. It
contains only deployment identities, live page-group geometry, the current
pool vector, and the workload engine-config path. It is deliberately not a
performance calibration: recovery and transition calibrations are supplied
separately when they have been measured for this exact model pair.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from orchestration.initialize_pool import (  # noqa: E402
    DEFAULT_KV_BUFFERS,
    DEFAULT_TENSOR_PAGE_BYTES,
    _initial_vector,
    model_geometry,
)


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "model-pair"


def build(
    *,
    parent_model: Path,
    child_model: Path,
    parent_ipc: str,
    child_ipc: str,
    parent_component_id: str,
    child_component_id: str,
    engine_config: Path,
    pool_budget_bytes: int,
    reserve_bytes: int,
    output: Path,
    parent_tp: int = 1,
    child_tp: int = 1,
    tensor_page_bytes: int = DEFAULT_TENSOR_PAGE_BYTES,
    kv_buffers: int = DEFAULT_KV_BUFFERS,
    pool_roles: dict[str, int] | None = None,
    pool_reserve_bytes: int | None = None,
) -> dict[str, Any]:
    parent = model_geometry(
        parent_model,
        role="parent",
        tensor_page_bytes=tensor_page_bytes,
        kv_buffers=kv_buffers,
        tensor_parallel_size=parent_tp,
    )
    child = model_geometry(
        child_model,
        role="child",
        tensor_page_bytes=tensor_page_bytes,
        kv_buffers=kv_buffers,
        tensor_parallel_size=child_tp,
    )
    if pool_roles is None:
        vector, effective_reserve, _ = _initial_vector(
            parent_geometry=parent,
            child_geometry=child,
            pool_bytes=pool_budget_bytes,
            reserve_bytes=reserve_bytes,
        )
        pool_roles = {
            parent_component_id: vector["parent_budget_bytes"],
            child_component_id: vector["child_budget_bytes"],
        }
    else:
        effective_reserve = (
            int(pool_reserve_bytes)
            if pool_reserve_bytes is not None
            else int(reserve_bytes)
        )
        if sum(pool_roles.values()) + effective_reserve != pool_budget_bytes:
            raise ValueError("pool roles do not conserve pool bytes")
    vector = {
        "parent_budget_bytes": int(pool_roles[parent_component_id]),
        "child_budget_bytes": int(pool_roles[child_component_id]),
    }
    parent_unit = int(parent["page_group_bytes"])
    child_unit = int(child["page_group_bytes"])
    # Bootstrap candidates grow the receiver by one receiver-local page
    # group. Existing reserve is consumed first; only the remaining deficit
    # is funded by releasing whole donor-local groups. Any over-release stays
    # in the global reserve. Heterogeneous components therefore never need an
    # LCM-sized "lossless exchange"; the only global invariant is that
    # component budgets plus reserve do not exceed the pool limit.
    def directed_candidate(
        *, receiver: str, receiver_unit: int, donor: str, donor_unit: int
    ) -> dict[str, int]:
        current = dict(vector)
        reserve = int(effective_reserve)
        deficit = max(0, int(receiver_unit) - reserve)
        donor_release_units = (
            0 if deficit == 0 else (deficit + int(donor_unit) - 1) // int(donor_unit)
        )
        donor_release = donor_release_units * int(donor_unit)
        if current[donor] - donor_release <= 0:
            raise ValueError("pool is too small for a bidirectional bootstrap domain")
        current[receiver] += int(receiver_unit)
        current[donor] -= donor_release
        candidate_reserve = reserve + donor_release - int(receiver_unit)
        if sum(current.values()) + candidate_reserve > pool_budget_bytes:
            raise ValueError("bootstrap candidate exceeds the global pool")
        return {**current, "reserve_bytes": candidate_reserve}

    parentward = directed_candidate(
        receiver="parent_budget_bytes",
        receiver_unit=parent_unit,
        donor="child_budget_bytes",
        donor_unit=child_unit,
    )
    childward = directed_candidate(
        receiver="child_budget_bytes",
        receiver_unit=child_unit,
        donor="parent_budget_bytes",
        donor_unit=parent_unit,
    )
    calibration = {
        "fixed_total_bytes": int(pool_budget_bytes),
        "tensor_tokens_per_page_group": int(parent["tokens_per_page_group"]),
        "initialization": vector,
        "reserve_aware_directed_candidates": {
            "parentward": {
                **parentward,
            },
            "childward": {
                **childward,
            },
        },
        "exact_bracket_for_later_use_only": {
            "parentward": {
                "parent_budget_bytes": parentward["parent_budget_bytes"],
                "child_budget_bytes": parentward["child_budget_bytes"],
            },
            "childward": {
                "parent_budget_bytes": childward["parent_budget_bytes"],
                "child_budget_bytes": childward["child_budget_bytes"],
            },
        },
    }
    value = {
        "schema_version": "ame.runtime-model-pair-contract.v1",
        "contract_id": (
            f"runtime-{_safe_id(Path(parent_model).name)}-"
            f"{_safe_id(Path(child_model).name)}"
        ),
        "status": "RUNTIME_GEOMETRY_ONLY",
        "evidence_class": "LIVE_GEOMETRY_AND_COMPONENT_OPAQUE_POLICY_ADAPTER",
        "deployment": {
            "gpu_scope": "one_shared_GPU",
            "tensor_parallelism": {"parent": parent_tp, "child": child_tp},
            "dtype": parent["dtype"],
            "parent": {
                "role": "lead",
                "model": str(parent_model.resolve()),
                "model_config_sha256": parent["model_config_sha256"],
                "endpoint": "http://127.0.0.1:8000",
                "component_instance_id": parent_component_id,
            },
            "child": {
                "roles": ["investigator", "patch-planner", "reviewer"],
                "model": str(child_model.resolve()),
                "model_config_sha256": child["model_config_sha256"],
                "endpoint": "http://127.0.0.1:8001",
                "component_instance_id": child_component_id,
            },
        },
        "budget_geometry": {
            "authority": "live_model_config_plus_kvcached_page_definition",
            "tensor_page_bytes": tensor_page_bytes,
            "kv_buffers_per_layer": kv_buffers,
            "parent": {
                "page_group_bytes": parent_unit,
                "tokens_per_page_group": parent["tokens_per_page_group"],
            },
            "child": {
                "page_group_bytes": child_unit,
                "tokens_per_page_group": child["tokens_per_page_group"],
            },
        },
        "phase_0_live_geometry_preflight": {
            "parent": {
                "ipc_name": parent_ipc,
                "component_instance_id": parent_component_id,
            },
            "child": {
                "ipc_name": child_ipc,
                "component_instance_id": child_component_id,
            },
        },
        "phase_0_initialization_calibration": calibration,
        "phase_0_no_action_workload": {
            "engine_config": str(engine_config.resolve()),
        },
        "runtime_pool": {
            "pool_budget_bytes": int(pool_budget_bytes),
            "reserve_bytes": int(effective_reserve),
            "component_budgets": {str(k): int(v) for k, v in pool_roles.items()},
        },
        "claim_boundary": {
            "recovery_calibration_required_for_cost_claims": True,
            "transition_calibration_required_for_latency_claims": True,
            "component_native_state_exposed_to_gmm": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-model", type=Path, required=True)
    parser.add_argument("--child-model", type=Path, required=True)
    parser.add_argument("--parent-ipc", required=True)
    parser.add_argument("--child-ipc", required=True)
    parser.add_argument("--parent-component-id", required=True)
    parser.add_argument("--child-component-id", required=True)
    parser.add_argument("--engine-config", type=Path, required=True)
    parser.add_argument("--pool-budget-bytes", type=int, required=True)
    parser.add_argument("--reserve-bytes", type=int, default=0)
    parser.add_argument("--pool-parent-budget-bytes", type=int)
    parser.add_argument("--pool-child-budget-bytes", type=int)
    parser.add_argument("--pool-reserve-bytes", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent-tp", type=int, default=1)
    parser.add_argument("--child-tp", type=int, default=1)
    parser.add_argument("--tensor-page-bytes", type=int, default=DEFAULT_TENSOR_PAGE_BYTES)
    parser.add_argument("--kv-buffers", type=int, default=DEFAULT_KV_BUFFERS)
    args = parser.parse_args()
    roles = None
    if args.pool_parent_budget_bytes is not None or args.pool_child_budget_bytes is not None:
        if args.pool_parent_budget_bytes is None or args.pool_child_budget_bytes is None:
            parser.error("both pool component budgets are required together")
        roles = {
            args.parent_component_id: args.pool_parent_budget_bytes,
            args.child_component_id: args.pool_child_budget_bytes,
        }
    result = build(
        parent_model=args.parent_model,
        child_model=args.child_model,
        parent_ipc=args.parent_ipc,
        child_ipc=args.child_ipc,
        parent_component_id=args.parent_component_id,
        child_component_id=args.child_component_id,
        engine_config=args.engine_config,
        pool_budget_bytes=args.pool_budget_bytes,
        reserve_bytes=args.reserve_bytes,
        output=args.output,
        parent_tp=args.parent_tp,
        child_tp=args.child_tp,
        tensor_page_bytes=args.tensor_page_bytes,
        kv_buffers=args.kv_buffers,
        pool_roles=roles,
        pool_reserve_bytes=args.pool_reserve_bytes,
    )
    print(json.dumps({"output": str(args.output.resolve()), "contract_id": result["contract_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
