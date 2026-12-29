#!/usr/bin/env python3
"""Register split retrieval CMMs from their self-published byte domains.

This is deployment bootstrap, not GMM policy.  It translates component-owned
SHM layouts into the open connector registration schema; no model name, IVF
layout, or workload-specific budget is encoded here.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from embedder.offload.gmm_register import (
    read_budget_domain as read_embedder_domain,
    read_symmetric_budget_domain,
)
from gmm.cli.client import GMMClient
from kvcached.cmm_adapter.domain import (
    CapturedKVCachedBudgetDomain,
    capture_kvcached_budget_domain,
)
from kvcached.integration.sglang.ame_budget_terminal import (
    commit_budget_command,
    read_budget_command,
    read_budget_terminal,
)


def wait_for_healthy(url: str, *, timeout_seconds: float) -> None:
    """Require the engine's final health barrier, not mere port readiness."""

    # Component health is a control-plane endpoint.  It must be reached
    # directly: inheriting HTTP_PROXY can silently route a loopback health
    # barrier through an external proxy and make registration appear hung.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + float(timeout_seconds)
    last = "no response"
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=2.0) as response:
                if int(response.status) == 200:
                    return
                last = f"HTTP {response.status}"
        except (OSError, urllib.error.URLError) as exc:
            last = str(exc)
        time.sleep(1.0)
    raise TimeoutError(f"component health barrier did not open: {url}; last={last}")


def bootstrap_execution_budget(
    captured: CapturedKVCachedBudgetDomain,
    *,
    ipc_name: str,
    timeout_seconds: float,
    target_budget_bytes: int | None = None,
) -> Mapping[str, Any]:
    """Preserve/align the live budget and establish the strong action journal.

    The CMM has already lowered its native geometry to a byte lattice.  This
    bootstrap consumes only that lattice and the ordinary strong-terminal
    protocol; no native page or token field crosses into GMM registration.
    It never expands to the domain maximum implicitly, because peer CMMs may
    already occupy the physical device when registration runs.
    """

    component = captured.component_instance_id
    domain = captured.domain
    if target_budget_bytes is None:
        source = min(
            int(domain.maximum_bytes),
            max(int(domain.minimum_bytes), int(captured.source_budget_bytes)),
        )
        if domain.is_discrete:
            target = max(
                value
                for value in domain.discrete_points_bytes
                if int(value) <= source
            )
        else:
            target = int(domain.minimum_bytes) + (
                (source - int(domain.minimum_bytes))
                // int(domain.quantum_bytes)
            ) * int(domain.quantum_bytes)
    else:
        target = int(target_budget_bytes)
    if not domain.contains(target):
        raise ValueError("execution bootstrap target is outside its byte domain")
    prior = read_budget_terminal(ipc_name) or {}
    prior_command = read_budget_command(ipc_name)
    # An IPC name may be reused after an unclean experiment teardown.  The
    # new component boot must advance beyond both the last committed command
    # and every generation named by its terminal, even when the old target was
    # outside the newly published domain and therefore never became applied.
    # Reusing only ``applied_budget_generation + 1`` can otherwise collide
    # with a stale pending command and make safe bootstrap impossible.
    generation = 1 + max(
        int(prior.get("applied_budget_generation") or 0),
        int(prior.get("budget_generation") or 0),
        0 if prior_command is None else int(prior_command.budget_generation),
    )
    deadline = time.monotonic() + float(timeout_seconds)
    terminal: Mapping[str, Any] = {}
    for attempt in range(2):
        command = commit_budget_command(
            ipc_name,
            component_instance_id=component,
            decision_id=f"heterogeneous-registration:{time.monotonic_ns()}",
            semantic_epoch=0,
            budget_generation=generation,
            requested_total_bytes=target,
        )
        terminal = {}
        while time.monotonic() < deadline:
            observed = read_budget_terminal(ipc_name)
            if (
                isinstance(observed, Mapping)
                and observed.get("command_digest") == command.command_digest
            ):
                terminal = observed
                if observed.get("terminal_status") in {"CONVERGED", "FAILED"}:
                    break
            time.sleep(0.01)
        if (
            terminal.get("terminal_status") == "CONVERGED"
            and terminal.get("strong_terminal") is True
            and int(terminal.get("requested_total_bytes", -1)) == target
        ):
            return terminal
        # A stale command adopted during process startup may be superseded by
        # the first new-boot command even after the new target was physically
        # applied.  One fresh generation closes that single-flight handoff and
        # yields the strong terminal required by registration.  Do not retry
        # any other failure reason.
        if not (
            attempt == 0
            and terminal.get("terminal_status") == "FAILED"
            and terminal.get("reason") == "SINGLE_FLIGHT_COMMAND_SUPERSEDED"
        ):
            break
        generation = 1 + max(
            generation,
            int(terminal.get("applied_budget_generation") or 0),
            int(terminal.get("budget_generation") or 0),
        )
    raise RuntimeError(
        "execution CMM did not establish an aligned strong terminal: "
        f"status={terminal.get('terminal_status')!r} "
        f"reason={terminal.get('reason')!r}"
    )


def aligned_execution_budget(
    captured: CapturedKVCachedBudgetDomain,
    *,
    pool_budget_bytes: int,
    peer_budget_bytes: Sequence[int],
) -> int:
    """Choose the largest execution-CMM point that fits the elastic pool.

    The deployment layer knows the physical pool and the initial budgets it
    assigned to peer CMMs.  It does not know pages, tokens, model sizes, or any
    other execution-component detail: alignment is performed solely against
    the CMM-published byte domain.
    """

    available = int(pool_budget_bytes) - sum(int(value) for value in peer_budget_bytes)
    domain = captured.domain
    if available < int(domain.minimum_bytes):
        raise ValueError("elastic pool cannot satisfy the execution CMM minimum")
    ceiling = min(int(domain.maximum_bytes), available)
    if domain.is_discrete:
        feasible = [
            int(value)
            for value in domain.discrete_points_bytes
            if int(value) <= ceiling
        ]
        if not feasible:
            raise ValueError("elastic pool contains no execution CMM budget point")
        return max(feasible)
    return int(domain.minimum_bytes) + (
        (ceiling - int(domain.minimum_bytes)) // int(domain.quantum_bytes)
    ) * int(domain.quantum_bytes)


def converge_registered_budget(
    client: GMMClient,
    *,
    component_id: str,
    target_budget_bytes: int,
    timeout_seconds: float,
    poll_interval_seconds: float = 0.05,
) -> Mapping[str, Any]:
    """Apply one component-owned byte budget and wait for MOCI convergence."""

    target = int(target_budget_bytes)
    client.set_memory_budget(component_id, target)
    deadline = time.monotonic() + float(timeout_seconds)
    last: Mapping[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get_memory_stats(component_id)
        desired = int(
            last.get(
                "allocation_desired_budget_bytes",
                last.get("desired_budget_bytes", last.get("total_bytes", -1)),
            )
        )
        actual = int(
            last.get(
                "allocation_actual_budget_bytes",
                last.get("actual_budget_bytes", desired),
            )
        )
        used = int(last.get("used_bytes", 0))
        prealloc = int(last.get("prealloc_bytes", 0))
        if desired == target and actual == target and used + prealloc <= target:
            return last
        time.sleep(float(poll_interval_seconds))
    raise TimeoutError(
        f"component budget did not converge: {component_id} target={target} last={last}"
    )


def read_faiss_domain(device_ids: Sequence[int]) -> tuple[int, int, int]:
    """Read the intersection of per-device CMM-published feasible domains."""

    rows = []
    for device_id in device_ids:
        path = f"/dev/shm/faiss_gpu_pool_meminfo_{int(device_id)}"
        fd = os.open(path, os.O_RDONLY)
        try:
            if os.fstat(fd).st_size < 80:
                raise RuntimeError(
                    f"Faiss MemInfo does not publish a budget domain: {path}; "
                    "rebuild the in-tree Faiss extension"
                )
            view = mmap.mmap(fd, 80, access=mmap.ACCESS_READ)
            try:
                view.seek(56)
                lower, upper, quantum = struct.unpack("=qqq", view.read(24))
            finally:
                view.close()
        finally:
            os.close(fd)
        if lower < 0 or upper <= 0 or upper < lower or quantum <= 0:
            raise RuntimeError(
                f"Faiss CMM budget domain is not ready on device {device_id}: "
                f"{(lower, upper, quantum)}"
            )
        rows.append((int(lower), int(upper), int(quantum)))
    if not rows:
        raise RuntimeError("at least one Faiss device is required")
    quantums = {row[2] for row in rows}
    if len(quantums) != 1:
        raise RuntimeError(f"Faiss devices publish different quantums: {sorted(quantums)}")
    lower = max(row[0] for row in rows)
    upper = min(row[1] for row in rows)
    if upper < lower:
        raise RuntimeError("Faiss per-device budget domains do not intersect")
    return lower, upper, next(iter(quantums))


def registration_specs(
    *,
    device_ids: Sequence[int],
    embedder_device_id: int,
    embedder_device_ids: Sequence[int] = (),
    embedder_name: str,
    index_name: str,
    execution_domain: CapturedKVCachedBudgetDomain | None = None,
    execution_ipc_name: str | None = None,
    execution_device_ids: Sequence[int] = (),
    execution_tp_size: int = 1,
) -> tuple[dict, ...]:
    embedder_devices = tuple(int(value) for value in embedder_device_ids) or (
        int(embedder_device_id),
    )
    embedder_lower, embedder_upper = (
        read_embedder_domain(embedder_devices[0])
        if len(embedder_devices) == 1
        else read_symmetric_budget_domain(embedder_devices)
    )
    index_lower, index_upper, index_quantum = read_faiss_domain(device_ids)
    common = {
        "priority_tier": 2,
        "preemption_enabled": True,
    }
    embedder = {
        "name": embedder_name,
        "type": "custom",
        "kind": "embedding",
        "ipc_config": {
            "type": "shm",
            "params": {
                "device_ids": list(embedder_devices),
                "shm_prefix": "/embedder_meminfo",
            },
        },
        "memory_config": {
            **common,
            "min_guarantee": embedder_lower,
            "max_limit": embedder_upper,
        },
        "published_budget_domain": {
            "minimum_bytes": embedder_lower,
            "maximum_bytes": embedder_upper,
            "discrete_points_bytes": [embedder_lower, embedder_upper],
        },
    }
    index = {
        "name": index_name,
        "type": "faiss",
        "kind": "faiss",
        "ipc_config": {
            "type": "shm",
            "params": {
                "device_ids": [int(value) for value in device_ids],
                "shm_prefix": "/faiss_gpu_pool",
            },
        },
        "memory_config": {
            **common,
            "min_guarantee": index_lower,
            "max_limit": index_upper,
        },
        "published_budget_domain": {
            "minimum_bytes": index_lower,
            "maximum_bytes": index_upper,
            "quantum_bytes": index_quantum,
        },
    }
    result = [embedder, index]
    if execution_domain is not None:
        if not execution_ipc_name or not execution_device_ids:
            raise ValueError(
                "execution IPC name and device ids are required with its domain"
            )
        domain = execution_domain.domain
        result.insert(
            0,
            {
                "name": execution_domain.component_instance_id,
                "type": "kvcached",
                "kind": "kvcached",
                "ipc_config": {
                    "type": "composite",
                    "params": {
                        "backend": "SGLang",
                        "device_ids": [int(value) for value in execution_device_ids],
                        "tp_size": int(execution_tp_size),
                        "ipc_name": str(execution_ipc_name),
                        "budget_quantum_bytes": int(domain.quantum_bytes),
                    },
                },
                "memory_config": {
                    **common,
                    "min_guarantee": int(domain.minimum_bytes),
                    "max_limit": int(domain.maximum_bytes),
                },
                "published_budget_domain": {
                    "minimum_bytes": int(domain.minimum_bytes),
                    "maximum_bytes": int(domain.maximum_bytes),
                    "quantum_bytes": int(domain.quantum_bytes),
                },
            },
        )
    return tuple(result)


def _rpc_spec(value: dict) -> dict:
    result = dict(value)
    result.pop("published_budget_domain", None)
    return result


def validate_pool_receiver_endpoint(
    specs: Sequence[Mapping[str, Any]],
    *,
    receiver_component_id: str,
    pool_budget_bytes: int,
) -> Mapping[str, Any]:
    """Validate that one declared receiver can absorb all peer release.

    This is a deployment-contract check over public byte domains.  It neither
    identifies component implementations nor changes GMM policy: the caller
    declares the receiver role, and the check only proves that the intended
    global endpoint is representable by the CMM lattices.
    """

    by_name = {str(row.get("name") or ""): row for row in specs}
    if not receiver_component_id or receiver_component_id not in by_name:
        raise ValueError("pool receiver is absent from the component domain")
    if len(by_name) != len(tuple(specs)):
        raise ValueError("component domain contains duplicate identities")
    pool = int(pool_budget_bytes)
    if pool <= 0:
        raise ValueError("elastic pool budget must be positive")
    peer_minimum = 0
    for name, row in by_name.items():
        if name == receiver_component_id:
            continue
        memory = row.get("memory_config")
        if not isinstance(memory, Mapping):
            raise ValueError(f"component memory domain is absent: {name}")
        peer_minimum += int(memory["min_guarantee"])
    receiver_memory = by_name[receiver_component_id].get("memory_config")
    if not isinstance(receiver_memory, Mapping):
        raise ValueError("pool receiver memory domain is absent")
    required = max(0, pool - peer_minimum)
    published = int(receiver_memory["max_limit"])
    if published < required:
        raise ValueError(
            "pool receiver CMM domain truncates the intended global endpoint: "
            f"component={receiver_component_id}, required={required}, "
            f"published_maximum={published}"
        )
    return {
        "receiver_component_id": receiver_component_id,
        "required_maximum_bytes": required,
        "published_maximum_bytes": published,
        "peer_minimum_budget_bytes": peer_minimum,
        "representable": True,
        "native_component_state_exposed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default="/tmp/gmm/gmm.sock")
    parser.add_argument("--device-ids", default="0")
    parser.add_argument("--embedder-device-id", type=int, default=0)
    parser.add_argument(
        "--embedder-device-ids",
        default="",
        help="comma-separated logical devices; overrides --embedder-device-id",
    )
    parser.add_argument("--embedder-name", default="embedder")
    parser.add_argument("--index-name", default="vector-index")
    parser.add_argument("--execution-ipc-name")
    parser.add_argument("--execution-component-id")
    parser.add_argument("--execution-device-ids", default="0")
    parser.add_argument("--execution-tp-size", type=int, default=1)
    parser.add_argument("--execution-minimum-units", type=int, default=1)
    parser.add_argument("--execution-health-url")
    parser.add_argument("--execution-health-timeout", type=float, default=600.0)
    parser.add_argument("--execution-capture-timeout", type=float, default=30.0)
    parser.add_argument("--execution-initial-budget-bytes", type=int)
    parser.add_argument(
        "--execution-maximum-budget-bytes",
        type=int,
        help=(
            "optional deployment ceiling that may tighten, but never enlarge, "
            "the execution CMM's native byte domain"
        ),
    )
    parser.add_argument(
        "--elastic-pool-budget-bytes",
        type=int,
        help=(
            "derive the initial execution budget from this pool after assigning "
            "the two component-owned initial weight budgets"
        ),
    )
    parser.add_argument("--embedder-initial-budget-bytes", type=int)
    parser.add_argument("--index-initial-budget-bytes", type=int)
    parser.add_argument(
        "--require-execution-pool-endpoint",
        action="store_true",
        help=(
            "fail startup unless the execution CMM can absorb the pool after "
            "all peer CMMs move to their public minimum budgets"
        ),
    )
    parser.add_argument("--serving-sample-interval-ms", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    devices = tuple(
        int(value) for value in args.device_ids.split(",") if value.strip()
    )
    execution_requested = any(
        value is not None
        for value in (
            args.execution_ipc_name,
            args.execution_component_id,
            args.execution_health_url,
        )
    )
    execution_domain = None
    embedder_devices = tuple(
        int(value)
        for value in args.embedder_device_ids.split(",")
        if value.strip()
    )
    execution_devices = tuple(
        int(value)
        for value in args.execution_device_ids.split(",")
        if value.strip()
    )
    if execution_requested:
        if not all(
            (
                args.execution_ipc_name,
                args.execution_component_id,
                args.execution_health_url,
            )
        ):
            raise ValueError(
                "execution IPC, component id, and health URL must be set together"
            )
        wait_for_healthy(
            args.execution_health_url,
            timeout_seconds=args.execution_health_timeout,
        )
        # The CMM state stamp supplies the native virtual-address ceiling.
        # An explicit value can only tighten it.  The elastic pool is a global
        # conservation constraint and therefore does not belong in this local
        # component domain.
        execution_domain = capture_kvcached_budget_domain(
            ipc_name=args.execution_ipc_name,
            component_instance_id=args.execution_component_id,
            timeout_seconds=args.execution_capture_timeout,
            maximum_budget_bytes=args.execution_maximum_budget_bytes,
            minimum_page_groups=args.execution_minimum_units,
        )
    if args.elastic_pool_budget_bytes is not None:
        if args.execution_initial_budget_bytes is not None:
            raise ValueError(
                "execution initial budget and elastic-pool derivation are exclusive"
            )
        if (
            args.embedder_initial_budget_bytes is None
            or args.index_initial_budget_bytes is None
        ):
            raise ValueError(
                "elastic-pool derivation requires both initial weight budgets"
            )
    specs = registration_specs(
        device_ids=devices,
        embedder_device_id=args.embedder_device_id,
        embedder_device_ids=embedder_devices,
        embedder_name=args.embedder_name,
        index_name=args.index_name,
        execution_domain=execution_domain,
        execution_ipc_name=args.execution_ipc_name,
        execution_device_ids=execution_devices,
        execution_tp_size=args.execution_tp_size,
    )
    pool_endpoint_validation = None
    if args.require_execution_pool_endpoint:
        if execution_domain is None or args.elastic_pool_budget_bytes is None:
            raise ValueError(
                "execution pool-endpoint validation requires execution and pool domains"
            )
        pool_endpoint_validation = validate_pool_receiver_endpoint(
            specs,
            receiver_component_id=execution_domain.component_instance_id,
            pool_budget_bytes=int(args.elastic_pool_budget_bytes),
        )
    if args.dry_run:
        print(json.dumps({"components": specs}, indent=2, sort_keys=True))
        return 0
    client = GMMClient(args.socket)
    existing = {str(row["name"]) for row in client.list_components()}
    results = []
    for spec in specs:
        if spec["name"] in existing:
            result = {"name": spec["name"], "status": "already_registered"}
        else:
            result = {
                **client.register_component(_rpc_spec(spec)),
                "status": "registered",
            }
        result["serving_control"] = client.set_serving_control(
            spec["name"],
            enabled=True,
            sample_interval_ms=int(args.serving_sample_interval_ms),
        )
        results.append(result)
    bootstrap: dict[str, Any] = {}
    for component, target in (
        (args.embedder_name, args.embedder_initial_budget_bytes),
        (args.index_name, args.index_initial_budget_bytes),
    ):
        if target is not None:
            bootstrap[component] = converge_registered_budget(
                client,
                component_id=component,
                target_budget_bytes=int(target),
                timeout_seconds=args.execution_capture_timeout,
            )
    if execution_domain is not None:
        execution_target = args.execution_initial_budget_bytes
        if args.elastic_pool_budget_bytes is not None:
            execution_target = aligned_execution_budget(
                execution_domain,
                pool_budget_bytes=int(args.elastic_pool_budget_bytes),
                peer_budget_bytes=(
                    int(args.embedder_initial_budget_bytes),
                    int(args.index_initial_budget_bytes),
                ),
            )
        terminal = bootstrap_execution_budget(
            execution_domain,
            ipc_name=args.execution_ipc_name,
            timeout_seconds=args.execution_capture_timeout,
            target_budget_bytes=execution_target,
        )
        bootstrap[execution_domain.component_instance_id] = terminal
        if args.elastic_pool_budget_bytes is not None:
            assigned = (
                int(execution_target)
                + int(args.embedder_initial_budget_bytes)
                + int(args.index_initial_budget_bytes)
            )
            if assigned > int(args.elastic_pool_budget_bytes):
                raise RuntimeError("initial component budgets overcommit the elastic pool")
    execution_domain_mapping = (
        None
        if execution_domain is None
        else {
            "component_instance_id": execution_domain.component_instance_id,
            "source_budget_bytes": execution_domain.source_budget_bytes,
            "minimum_bytes": execution_domain.domain.minimum_bytes,
            "maximum_bytes": execution_domain.domain.maximum_bytes,
            "quantum_bytes": execution_domain.domain.quantum_bytes,
            "native_component_state_exposed": False,
        }
    )
    print(
        json.dumps(
            {
                "components": results,
                "execution_budget_domain": execution_domain_mapping,
                "initial_budget_terminals": bootstrap,
                "pool_endpoint_validation": pool_endpoint_validation,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
