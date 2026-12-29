"""Load and bind a two-component online deployment contract."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Mapping

import yaml


from gmm.online.candidates import (  # noqa: E402
    ComponentBudgetLattice,
    RESERVE_ACCOUNT,
    bounded_geometric_growth_units,
    compile_minimal_directed_domain,
    compile_multiscale_directed_domain,
)
from gmm.registry import ComponentRegistry  # noqa: E402
from gmm.runtime_scaling import RuntimeBudgetVector  # noqa: E402
from gmm.types import (  # noqa: E402
    ComponentType,
    CompositeIpcConfig,
    LLMBackendType,
    MemoryConfig,
)


class ModelPairConfigError(RuntimeError):
    pass


def _reachable_lattice_bounds(
    *, current: int, lower: int, upper: int, unit: int
) -> tuple[int, int]:
    """Snap public byte bounds inward to points reachable from ``current``.

    A component's allocation quantum defines *budget deltas*.  A generic
    public floor such as 8 GiB need not share the current budget's lattice
    residue, so using that floor as the lattice origin can reject an otherwise
    valid live attachment.  Preserve the live budget as the origin and move
    each public bound inward by whole component-local quanta.
    """

    if unit <= 0 or not lower <= current <= upper:
        raise ModelPairConfigError("invalid current budget or public bounds")
    reachable_lower = current - ((current - lower) // unit) * unit
    reachable_upper = current + ((upper - current) // unit) * unit
    return reachable_lower, reachable_upper


def _load_contract(path: Path) -> Mapping[str, Any]:
    return yaml.safe_load(path.resolve().read_text(encoding="utf-8"))


def experiment_components(
    contract: Mapping[str, Any], mode: str, run_id: str
) -> Mapping[str, Mapping[str, Any]]:
    live = contract["phase_0_live_geometry_preflight"]
    deployment = contract.get("deployment") or {}
    tensor_parallelism = deployment.get("tensor_parallelism") or {}
    # IPC identities are deployment bindings, never policy defaults.  They
    # must come from the live contract or an explicit launcher override.
    parent_ipc = os.getenv("AME_PARENT_IPC") or live["parent"].get("ipc_name")
    child_ipc = os.getenv("AME_CHILD_IPC") or live["child"].get("ipc_name")
    if not parent_ipc or not child_ipc:
        raise ModelPairConfigError(
            "both component IPC identities are required by the live contract"
        )
    parent_id = os.getenv("AME_PARENT_COMPONENT_ID") or str(
        live["parent"]["component_instance_id"]
    )
    child_id = os.getenv("AME_CHILD_COMPONENT_ID") or str(
        live["child"]["component_instance_id"]
    )
    return {
        "parent": {
            "component_id": parent_id,
            "ipc_name": parent_ipc,
            "tensor_parallel_size": int(tensor_parallelism.get("parent", 1)),
        },
        "child": {
            "component_id": child_id,
            "ipc_name": child_ipc,
            "tensor_parallel_size": int(tensor_parallelism.get("child", 1)),
        },
    }


def experiment_candidates(
    contract: Mapping[str, Any],
    components: Mapping[str, Mapping[str, Any]],
    candidate_domain: str = "minimal",
    runtime_pool: Mapping[str, Any] | None = None,
    minimum_budget_bytes_by_component: Mapping[str, int] | None = None,
) -> tuple[RuntimeBudgetVector, ...]:
    calibration = contract["phase_0_initialization_calibration"]
    control = calibration["initialization"]
    bracket = calibration.get(
        "dynamic_candidate_bounds",
        calibration["exact_bracket_for_later_use_only"],
    )
    directed = calibration["reserve_aware_directed_candidates"]
    geometry = contract["budget_geometry"]
    parent = str(components["parent"]["component_id"])
    child = str(components["child"]["component_id"])
    # Runtime attach mode derives the candidate neighborhood from the live
    # pool journal. The historical calibration is evidence for geometry, not
    # an online resource limit. Each candidate uses component-local page
    # units, while the reserve account absorbs heterogeneous rounding.
    runtime_mode = runtime_pool is not None
    public_floors = {
        str(component): int(budget)
        for component, budget in (minimum_budget_bytes_by_component or {}).items()
    }
    if runtime_mode:
        pool_budget = int(runtime_pool["pool_budget_bytes"])
        live_budgets = dict(runtime_pool.get("component_budgets") or {})
        if set(live_budgets) != {parent, child}:
            raise ModelPairConfigError(
                "runtime pool component ids do not match attached engines"
            )
        control_parent = int(live_budgets[parent])
        control_child = int(live_budgets[child])
        parent_unit = int(geometry["parent"]["page_group_bytes"])
        child_unit = int(geometry["child"]["page_group_bytes"])
        # Keep a bounded, reversible neighborhood while allowing geometric
        # actions to reach either side of the current allocation.
        # The lower bounds are a public CMM admission capability.  They are
        # deliberately expressed in component bytes and consumed here only
        # to compile a safe global candidate domain; no native KV state is
        # inspected by the allocator.  Raising the donor lower bound also
        # makes the geometric endpoint land immediately above the floor,
        # instead of jumping from q128 to a point that would strand the donor
        # at a few MiB and then being rejected by the final admission guard.
        public_parent_lower = max(
            parent_unit, public_floors.get(parent, parent_unit)
        )
        public_child_lower = max(
            child_unit, public_floors.get(child, child_unit)
        )
        if (
            public_parent_lower > control_parent
            or public_child_lower > control_child
        ):
            raise ModelPairConfigError(
                "public component admission floor exceeds current live budget"
            )
        parent_lower, parent_upper = _reachable_lattice_bounds(
            current=control_parent,
            lower=public_parent_lower,
            upper=pool_budget - public_child_lower,
            unit=parent_unit,
        )
        child_lower, child_upper = _reachable_lattice_bounds(
            current=control_child,
            lower=public_child_lower,
            upper=pool_budget - public_parent_lower,
            unit=child_unit,
        )
        control = {
            "parent_budget_bytes": control_parent,
            "child_budget_bytes": control_child,
        }
    else:
        pool_budget = int(calibration["fixed_total_bytes"])
        parent_lower = int(bracket["childward"]["parent_budget_bytes"])
        parent_upper = int(bracket["parentward"]["parent_budget_bytes"])
        child_lower = int(bracket["parentward"]["child_budget_bytes"])
        child_upper = int(bracket["childward"]["child_budget_bytes"])
    lattices = (
        ComponentBudgetLattice(
            component_id=parent,
            current_budget_bytes=int(control["parent_budget_bytes"]),
            lower_bound_bytes=parent_lower,
            upper_bound_bytes=parent_upper,
            allocation_unit_bytes=int(
                geometry["parent"]["page_group_bytes"]
            ),
        ),
        ComponentBudgetLattice(
            component_id=child,
            current_budget_bytes=int(control["child_budget_bytes"]),
            lower_bound_bytes=child_lower,
            upper_bound_bytes=child_upper,
            allocation_unit_bytes=int(
                geometry["child"]["page_group_bytes"]
            ),
        ),
    )
    if candidate_domain == "minimal":
        compiled = compile_minimal_directed_domain(
            lattices,
            pool_budget_bytes=pool_budget,
            candidate_aliases={
                (child, parent): "parentward",
                (parent, child): "childward",
            },
        )
    elif candidate_domain == "geometric":
        # A receding runtime neighborhood can legitimately reach one public
        # admission boundary (e.g. the pressured child has consumed all
        # available headroom).  The old code passed zero to
        # ``bounded_geometric_growth_units`` and turned that normal terminal
        # state into a sidecar-wide TICK_ERROR.  Keep that receiver's ladder
        # empty; the opposite direction, or the incumbent-only domain, still
        # remains a valid public candidate surface.
        growth_ladders = {}
        for item in lattices:
            maximum_units = (
                int(item.upper_bound_bytes) - int(item.current_budget_bytes)
            ) // int(item.allocation_unit_bytes)
            growth_ladders[item.component_id] = (
                bounded_geometric_growth_units(maximum_units)
                if maximum_units > 0
                else ()
            )
        if public_floors:
            # Heterogeneous page groups can make the largest geometric
            # endpoint overshoot the donor floor because the compiler rounds
            # donor release up to a whole local unit.  Add the largest
            # *actually safe* receiver growth as a public-floor boundary and
            # discard any rounded endpoint below that boundary.  The trial
            # compilation uses only byte vectors and the public lattice; it
            # does not inspect component-native state.
            lower_by_component = {
                item.component_id: int(item.lower_bound_bytes)
                for item in lattices
            }
            for receiver in lattices:
                if not growth_ladders[receiver.component_id]:
                    continue
                maximum = max(growth_ladders[receiver.component_id])
                for units in range(maximum, 0, -1):
                    trial = compile_multiscale_directed_domain(
                        lattices,
                        pool_budget_bytes=pool_budget,
                        growth_units_by_receiver={
                            receiver.component_id: (units,)
                        },
                    )
                    safe = any(
                        item.receiver_component_id == receiver.component_id
                        and all(
                            int(item.by_component[name]) >= floor
                            for name, floor in lower_by_component.items()
                        )
                        for item in trial
                    )
                    if safe:
                        growth_ladders[receiver.component_id] = tuple(
                            sorted(set(growth_ladders[receiver.component_id]) | {units})
                        )
                        break
        aliases = {
            **{
                (parent, child, units): (
                    "childward" if units == 1 else f"childward_q{units}"
                )
                for units in growth_ladders[child]
            },
            **{
                (child, parent, units): (
                    "parentward" if units == 1 else f"parentward_q{units}"
                )
                for units in growth_ladders[parent]
            },
            **{
                (RESERVE_ACCOUNT, child, units): (
                    "childward" if units == 1 else f"childward_q{units}"
                )
                for units in growth_ladders[child]
            },
            **{
                (RESERVE_ACCOUNT, parent, units): (
                    "parentward" if units == 1 else f"parentward_q{units}"
                )
                for units in growth_ladders[parent]
            },
        }
        compiled = compile_multiscale_directed_domain(
            lattices,
            pool_budget_bytes=pool_budget,
            growth_units_by_receiver=growth_ladders,
            candidate_aliases=aliases,
        )
        if public_floors:
            lower_by_component = {
                item.component_id: int(item.lower_bound_bytes)
                for item in lattices
            }
            compiled = tuple(
                item
                for item in compiled
                if all(
                    int(item.by_component[name]) >= floor
                    for name, floor in lower_by_component.items()
                )
            )
    else:
        raise ModelPairConfigError(
            f"unexpected candidate domain: {candidate_domain}"
        )
    by_id = {item.candidate_id: item for item in compiled}
    expected_ids = ("control", "parentward", "childward")
    # Bootstrap contracts require both directions.  At runtime, however, a
    # component can sit exactly on its public floor/ceiling, so one direction
    # may be physically unavailable.  Requiring both directions here would
    # recreate the same false TICK_ERROR at a legitimate boundary.  The
    # controller can safely rank the incumbent plus whichever direction is
    # still advertised by the public lattice.
    if (
        "control" not in by_id
        or (not runtime_mode and not set(expected_ids).issubset(by_id))
        or (candidate_domain == "minimal" and set(by_id) != set(expected_ids))
    ):
        raise ModelPairConfigError(
            "compiled model-pair candidate domain does not contain both directions"
        )
    for candidate_id in ("parentward", "childward"):
        if runtime_mode:
            continue
        expected = directed[candidate_id]
        candidate = by_id[candidate_id]
        if (
            candidate.by_component[parent]
            != int(expected["parent_budget_bytes"])
            or candidate.by_component[child]
            != int(expected["child_budget_bytes"])
            or candidate.reserve_bytes != int(expected.get("reserve_bytes") or 0)
        ):
            raise ModelPairConfigError(
                f"compiled candidate drifted from contract: {candidate_id}"
            )
    if candidate_domain == "geometric" and not runtime_mode:
        endpoint_vectors = {
            (
                item.by_component[parent],
                item.by_component[child],
                item.reserve_bytes,
            )
            for item in compiled
        }
        for direction in ("parentward", "childward"):
            endpoint = bracket[direction]
            expected_vector = (
                int(endpoint["parent_budget_bytes"]),
                int(endpoint["child_budget_bytes"]),
                0,
            )
            if expected_vector not in endpoint_vectors:
                raise ModelPairConfigError(
                    f"geometric domain omitted bounded endpoint: {direction}"
                )
    return tuple(item.runtime_vector() for item in compiled)


def _connect_registry(
    contract: Mapping[str, Any],
    components: Mapping[str, Mapping[str, Any]],
    *,
    deadline: float,
    retry_s: float,
    serving_sample_interval_ms: int,
    runtime_pool: Mapping[str, Any] | None = None,
) -> ComponentRegistry:
    calibration = contract["phase_0_initialization_calibration"]
    bracket = calibration.get(
        "dynamic_candidate_bounds",
        calibration["exact_bracket_for_later_use_only"],
    )
    if runtime_pool is None:
        bounds = {
            "parent": (
                int(bracket["childward"]["parent_budget_bytes"]),
                int(bracket["parentward"]["parent_budget_bytes"]),
            ),
            "child": (
                int(bracket["parentward"]["child_budget_bytes"]),
                int(bracket["childward"]["child_budget_bytes"]),
            ),
        }
    else:
        pool_budget = int(runtime_pool["pool_budget_bytes"])
        geometry = contract["budget_geometry"]
        parent_unit = int(geometry["parent"]["page_group_bytes"])
        child_unit = int(geometry["child"]["page_group_bytes"])
        bounds = {
            "parent": (parent_unit, pool_budget - child_unit),
            "child": (child_unit, pool_budget - parent_unit),
        }
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        required_paths = [
            Path("/dev/shm") / str(item["ipc_name"])
            for item in components.values()
        ] + [
            Path("/dev/shm")
            / f"kvcached_serving_info_{item['ipc_name']}"
            for item in components.values()
        ]
        if not all(path.is_file() for path in required_paths):
            time.sleep(retry_s)
            continue
        registry = ComponentRegistry()
        try:
            for role in ("parent", "child"):
                item = components[role]
                handle = registry.register_component(
                    name=str(item["component_id"]),
                    kind="kvcached",
                    component_type=ComponentType.KVCACHED,
                    ipc_config=CompositeIpcConfig(
                        backend=LLMBackendType.SGLANG,
                        device_ids=[0],
                        tp_size=int(item.get("tensor_parallel_size", 1)),
                        timeout_ms=2000,
                        ipc_name=str(item["ipc_name"]),
                    ),
                    memory_config=MemoryConfig(
                        min_guarantee=bounds[role][0],
                        max_limit=bounds[role][1],
                    ),
                    metadata={"experiment_role": role},
                )
            for handle in registry.list_components():
                handle.connector.set_serving_control(
                    True, sample_interval_ms=serving_sample_interval_ms
                )
            return registry
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            for handle in list(registry.list_components()):
                try:
                    registry.unregister(handle.name, force=True)
                except Exception:
                    pass
            time.sleep(retry_s)
    raise ModelPairConfigError(
        f"timed out waiting for both KVCached IPC endpoints: {last_error}"
    )
