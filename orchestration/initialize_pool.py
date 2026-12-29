#!/usr/bin/env python3
"""Initialize/verify a shared KV pool for an arbitrary two-model pair.

This is the model-neutral admission path used by the online GMM launcher.
The GMM still receives only component-opaque byte quotes; model configuration
is consumed here solely to derive each component's local page-group lattice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gmm.online.pool import (  # noqa: E402
    ACTIVE,
    initialize_runtime_pool,
    read_runtime_pool,
)
from kvcached.integration.sglang.ame_budget_terminal import (  # noqa: E402
    commit_budget_command,
    read_budget_terminal,
)
from kvcached.integration.sglang.ame_cmm_state_stamp import (  # noqa: E402
    commit_cmm_state_request,
    wait_cmm_state_terminal,
)


MIB = 1024**2
DEFAULT_TENSOR_PAGE_BYTES = 2 * MIB
DEFAULT_KV_BUFFERS = 2


class PoolAdmissionError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _dtype_bytes(dtype: str) -> int:
    try:
        return {"bfloat16": 2, "float16": 2, "float32": 4}[str(dtype).lower()]
    except KeyError as exc:
        raise PoolAdmissionError(f"unsupported model dtype: {dtype}") from exc


def model_geometry(
    model_dir: Path,
    *,
    role: str,
    tensor_page_bytes: int = DEFAULT_TENSOR_PAGE_BYTES,
    kv_buffers: int = DEFAULT_KV_BUFFERS,
    tensor_parallel_size: int = 1,
) -> dict[str, Any]:
    config_path = model_dir.resolve() / "config.json"
    if not config_path.is_file():
        raise PoolAdmissionError(f"model config does not exist: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    layers = int(config["num_hidden_layers"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim") or (
        int(config["hidden_size"]) // int(config["num_attention_heads"])
    ))
    if tensor_parallel_size <= 0 or kv_heads % tensor_parallel_size:
        raise PoolAdmissionError(f"{role} KV heads are not TP-divisible")
    if tensor_page_bytes <= 0 or tensor_page_bytes % (2 * MIB):
        raise PoolAdmissionError("tensor page must be a positive 2-MiB multiple")
    kv_heads_per_rank = kv_heads // tensor_parallel_size
    token_block_bytes = (
        kv_heads_per_rank * head_dim * _dtype_bytes(config.get("torch_dtype", "bfloat16"))
    )
    if tensor_page_bytes % token_block_bytes:
        raise PoolAdmissionError(
            f"{role} tensor page is not integral in token blocks: "
            f"page={tensor_page_bytes}, token_block={token_block_bytes}"
        )
    group_bytes = tensor_page_bytes * layers * kv_buffers
    return {
        "role": role,
        "model": str(model_dir.resolve()),
        "model_config_sha256": _sha256(config_path),
        "num_hidden_layers": layers,
        "num_key_value_heads_per_rank": kv_heads_per_rank,
        "head_dim": head_dim,
        "dtype": str(config.get("torch_dtype", "bfloat16")),
        "kv_buffers": kv_buffers,
        "token_block_bytes_per_layer_buffer": token_block_bytes,
        "tokens_per_page_group": tensor_page_bytes // token_block_bytes,
        "per_token_kv_bytes": token_block_bytes * layers * kv_buffers,
        "tensor_page_bytes": tensor_page_bytes,
        "page_group_bytes": group_bytes,
        "page_group_mib": group_bytes / MIB,
    }


def _wait_budget_terminal(
    ipc_name: str, *, command_digest: str, timeout_s: float
) -> Mapping[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: Mapping[str, Any] | None = None
    while time.monotonic() < deadline:
        last = read_budget_terminal(ipc_name)
        if last is not None and last.get("command_digest") == command_digest:
            if last.get("terminal_status") == "FAILED":
                raise PoolAdmissionError(f"component rejected budget command: {last}")
            if (
                last.get("terminal_status") == "CONVERGED"
                and last.get("strong_terminal") is True
            ):
                return last
        time.sleep(0.1)
    raise PoolAdmissionError(f"budget terminal timed out: {ipc_name}; last={last}")


def _capture_budget(
    *, ipc_name: str, component_id: str, capture_id: str, timeout_s: float
) -> Mapping[str, Any]:
    commit_cmm_state_request(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_id,
    )
    terminal = wait_cmm_state_terminal(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_id,
        timeout_s=timeout_s,
    )
    if terminal.get("status") != "OBSERVED":
        raise PoolAdmissionError(f"state capture failed: {component_id}")
    return terminal


def _strong_terminal(
    terminal: Mapping[str, Any] | None, *, component_id: str, target: int
) -> bool:
    if not isinstance(terminal, Mapping):
        return False
    physical = terminal.get("physical_state") or {}
    used = int(physical.get("used_bytes", target + 1))
    prealloc = int(physical.get("prealloc_bytes", 0))
    return bool(
        terminal.get("component_instance_id") == component_id
        and terminal.get("terminal_status") == "CONVERGED"
        and terminal.get("strong_terminal") is True
        and int(terminal.get("requested_total_bytes", -1)) == target
        and int(physical.get("desired_total_bytes", -1)) == target
        and int(physical.get("applied_total_bytes", -1)) == target
        and physical.get("in_shrink") is False
        and physical.get("target_total_bytes") is None
        and used + prealloc <= target
    )


def _initial_vector(
    *,
    parent_geometry: Mapping[str, Any],
    child_geometry: Mapping[str, Any],
    pool_bytes: int,
    reserve_bytes: int,
    parent_budget_cap_bytes: int | None = None,
    child_budget_cap_bytes: int | None = None,
) -> tuple[dict[str, int], int, dict[str, int]]:
    if pool_bytes <= reserve_bytes:
        raise PoolAdmissionError("pool budget must exceed startup reserve")
    if (parent_budget_cap_bytes is None) != (child_budget_cap_bytes is None):
        raise PoolAdmissionError(
            "parent and child initial budget caps must be provided together"
        )
    parent_group_bytes = int(parent_geometry["page_group_bytes"])
    child_group_bytes = int(child_geometry["page_group_bytes"])

    if parent_budget_cap_bytes is not None and child_budget_cap_bytes is not None:
        parent_cap = int(parent_budget_cap_bytes)
        child_cap = int(child_budget_cap_bytes)
        if parent_cap <= 0 or child_cap <= 0:
            raise PoolAdmissionError("component initial budget caps must be positive")
        # User-facing budgets are byte ceilings, not page counts. KVCached can
        # expose only complete cross-layer K/V page groups, so derive the
        # largest executable allocation below each ceiling. The unallocatable
        # tails (plus any explicit pool headroom) remain visible in the global
        # reserve instead of being lost or charged to either component.
        parent_groups = parent_cap // parent_group_bytes
        child_groups = child_cap // child_group_bytes
        if parent_groups <= 0 or child_groups <= 0:
            raise PoolAdmissionError(
                "each component budget must contain at least one complete page group"
            )
        vector = {
            "parent_budget_bytes": parent_groups * parent_group_bytes,
            "child_budget_bytes": child_groups * child_group_bytes,
        }
        if sum(vector.values()) + reserve_bytes > pool_bytes:
            raise PoolAdmissionError(
                "allocatable component pages and startup reserve exceed the pool"
            )
        effective_reserve = pool_bytes - sum(vector.values())
        counts = {
            "parent_page_groups": parent_groups,
            "child_page_groups": child_groups,
            "parent_requested_budget_cap_bytes": parent_cap,
            "child_requested_budget_cap_bytes": child_cap,
            "parent_unallocatable_tail_bytes": parent_cap
            - vector["parent_budget_bytes"],
            "child_unallocatable_tail_bytes": child_cap
            - vector["child_budget_bytes"],
        }
        return vector, effective_reserve, counts

    pair_bytes = int(parent_geometry["page_group_bytes"]) + int(
        child_geometry["page_group_bytes"]
    )
    assigned = pool_bytes - reserve_bytes
    groups = assigned // pair_bytes
    if groups <= 0:
        raise PoolAdmissionError("pool has no complete parent/child page-group pair")
    # Preserve the requested pool ceiling, but expose any alignment slack as
    # an explicit global reserve instead of silently over-allocating a model.
    alignment_slack = assigned % pair_bytes
    effective_reserve = reserve_bytes + alignment_slack
    vector = {
        "parent_budget_bytes": groups * parent_group_bytes,
        "child_budget_bytes": groups * child_group_bytes,
    }
    counts = {
        "parent_page_groups": groups,
        "child_page_groups": groups,
        "parent_requested_budget_cap_bytes": vector["parent_budget_bytes"],
        "child_requested_budget_cap_bytes": vector["child_budget_bytes"],
        "parent_unallocatable_tail_bytes": 0,
        "child_unallocatable_tail_bytes": 0,
    }
    return vector, effective_reserve, counts


def initialize(
    *,
    parent_model: Path,
    child_model: Path,
    parent_ipc: str,
    child_ipc: str,
    parent_component_id: str,
    child_component_id: str,
    pool_journal_path: Path,
    output_path: Path,
    run_id: str,
    timeout_s: float,
    pool_budget_bytes: int,
    reserve_bytes: int = 0,
    parent_tp: int = 1,
    child_tp: int = 1,
    tensor_page_bytes: int = DEFAULT_TENSOR_PAGE_BYTES,
    kv_buffers: int = DEFAULT_KV_BUFFERS,
    parent_budget_cap_bytes: int | None = None,
    child_budget_cap_bytes: int | None = None,
) -> Mapping[str, Any]:
    parent_geometry = model_geometry(
        parent_model,
        role="parent",
        tensor_page_bytes=tensor_page_bytes,
        kv_buffers=kv_buffers,
        tensor_parallel_size=parent_tp,
    )
    child_geometry = model_geometry(
        child_model,
        role="child",
        tensor_page_bytes=tensor_page_bytes,
        kv_buffers=kv_buffers,
        tensor_parallel_size=child_tp,
    )
    vector, effective_reserve, page_counts = _initial_vector(
        parent_geometry=parent_geometry,
        child_geometry=child_geometry,
        pool_bytes=pool_budget_bytes,
        reserve_bytes=reserve_bytes,
        parent_budget_cap_bytes=parent_budget_cap_bytes,
        child_budget_cap_bytes=child_budget_cap_bytes,
    )
    roles = {
        "parent": {
            "ipc_name": parent_ipc,
            "component_id": parent_component_id,
            "budget_bytes": vector["parent_budget_bytes"],
            "budget_cap_bytes": page_counts[
                "parent_requested_budget_cap_bytes"
            ],
            "page_groups": page_counts["parent_page_groups"],
            "unallocatable_tail_bytes": page_counts[
                "parent_unallocatable_tail_bytes"
            ],
            "model": str(parent_model.resolve()),
        },
        "child": {
            "ipc_name": child_ipc,
            "component_id": child_component_id,
            "budget_bytes": vector["child_budget_bytes"],
            "budget_cap_bytes": page_counts[
                "child_requested_budget_cap_bytes"
            ],
            "page_groups": page_counts["child_page_groups"],
            "unallocatable_tail_bytes": page_counts[
                "child_unallocatable_tail_bytes"
            ],
            "model": str(child_model.resolve()),
        },
    }
    commands: dict[str, Any] = {}
    terminals: dict[str, Any] = {}
    captures: dict[str, Any] = {}
    for role, item in roles.items():
        prior = read_budget_terminal(str(item["ipc_name"])) or {}
        generation = max(1, int(prior.get("applied_budget_generation") or 0) + 1)
        command = commit_budget_command(
            str(item["ipc_name"]),
            component_instance_id=str(item["component_id"]),
            decision_id=f"pre-admission:{run_id}:{role}",
            semantic_epoch=0,
            budget_generation=generation,
            requested_total_bytes=int(item["budget_bytes"]),
        )
        commands[role] = command.to_mapping()
        terminal = _wait_budget_terminal(
            str(item["ipc_name"]),
            command_digest=command.command_digest,
            timeout_s=timeout_s,
        )
        if not _strong_terminal(
            terminal,
            component_id=str(item["component_id"]),
            target=int(item["budget_bytes"]),
        ):
            raise PoolAdmissionError(f"weak initialization terminal: {role}")
        terminals[role] = terminal
    for role, item in roles.items():
        capture = _capture_budget(
            ipc_name=str(item["ipc_name"]),
            component_id=str(item["component_id"]),
            capture_id=f"pre-admission:{run_id}:verify:{role}",
            timeout_s=timeout_s,
        )
        physical = ((capture.get("state_stamp") or {}).get("physical_state") or {})
        budget = physical.get("budget") or {}
        if int(budget.get("desired_bytes", -1)) != int(item["budget_bytes"]):
            raise PoolAdmissionError(f"post-terminal budget drift: {role}")
        captures[role] = capture

    component_budgets = {
        str(item["component_id"]): int(item["budget_bytes"])
        for item in roles.values()
    }
    pool = initialize_runtime_pool(
        pool_journal_path.resolve(),
        pool_id=f"model-pair:{run_id}",
        pool_budget_bytes=pool_budget_bytes,
        component_budgets=component_budgets,
        reserve_bytes=effective_reserve,
    )
    report = {
        "schema_version": "ame.pre-admission-model-pair-kv-pool.v1",
        "valid": True,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pool_journal_path": str(pool_journal_path.resolve()),
        "pool": pool.to_mapping(),
        "roles": roles,
        "commands": commands,
        "terminals": terminals,
        "captures": captures,
        "geometry": {"parent": parent_geometry, "child": child_geometry},
        "initialization_vector": {
            **page_counts,
            "input_mode": (
                "component_budget_caps"
                if parent_budget_cap_bytes is not None
                else "balanced_page_groups"
            ),
            "total_page_groups": page_counts["parent_page_groups"]
            + page_counts["child_page_groups"],
            "parent_budget_bytes": vector["parent_budget_bytes"],
            "child_budget_bytes": vector["child_budget_bytes"],
            "requested_pool_budget_bytes": pool_budget_bytes,
            "effective_reserve_bytes": effective_reserve,
            "alignment_slack_bytes": effective_reserve - reserve_bytes,
        },
        "admission_gate": "OPEN",
        "root_cohort_started": False,
    }
    _atomic_write(output_path.resolve(), report)
    return report


def verify(report_path: Path) -> Mapping[str, Any]:
    report = json.loads(report_path.resolve().read_text(encoding="utf-8"))
    if (
        report.get("schema_version") != "ame.pre-admission-model-pair-kv-pool.v1"
        or report.get("valid") is not True
        or report.get("admission_gate") != "OPEN"
    ):
        raise PoolAdmissionError("model-pair admission receipt is not valid and open")
    pool = read_runtime_pool(Path(str(report["pool_journal_path"])), require_active=True)
    if pool.status != ACTIVE or pool.to_mapping() != report.get("pool"):
        raise PoolAdmissionError("runtime pool journal drifted before admission")
    expected = dict(pool.component_budgets or ())
    roles = report.get("roles") or {}
    checked = {}
    for role in ("parent", "child"):
        item = roles.get(role) or {}
        component_id = str(item.get("component_id") or "")
        target = int(item.get("budget_bytes", -1))
        if expected.get(component_id) != target:
            raise PoolAdmissionError(f"pool/component mismatch: {role}")
        terminal = read_budget_terminal(str(item.get("ipc_name") or ""))
        if not _strong_terminal(terminal, component_id=component_id, target=target):
            raise PoolAdmissionError(f"component is not admission-safe: {role}")
        checked[role] = {
            "component_id": component_id,
            "budget_bytes": target,
            "budget_generation": terminal.get("applied_budget_generation"),
        }
    return {
        "valid": True,
        "admission_report": str(report_path.resolve()),
        "pool_budget_bytes": pool.pool_budget_bytes,
        "reserve_bytes": pool.reserve_bytes,
        "components": checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-report", type=Path)
    parser.add_argument("--parent-model", type=Path, required=False)
    parser.add_argument("--child-model", type=Path, required=False)
    parser.add_argument("--parent-ipc", required=False)
    parser.add_argument("--child-ipc", required=False)
    parser.add_argument("--parent-component-id", required=False)
    parser.add_argument("--child-component-id", required=False)
    parser.add_argument("--parent-tp", type=int, default=1)
    parser.add_argument("--child-tp", type=int, default=1)
    parser.add_argument("--tensor-page-bytes", type=int, default=DEFAULT_TENSOR_PAGE_BYTES)
    parser.add_argument("--kv-buffers", type=int, default=DEFAULT_KV_BUFFERS)
    parser.add_argument("--pool-journal", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id", default="manual")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--pool-gib", type=float, required=False)
    parser.add_argument("--reserve-gib", type=float, default=0.0)
    parser.add_argument("--parent-budget-gib", type=float)
    parser.add_argument("--child-budget-gib", type=float)
    args = parser.parse_args()
    if args.verify_report is not None:
        result = verify(args.verify_report)
    else:
        required = (
            args.parent_model,
            args.child_model,
            args.parent_ipc,
            args.child_ipc,
            args.parent_component_id,
            args.child_component_id,
            args.pool_journal,
            args.output,
        )
        if any(item is None for item in required):
            parser.error(
                "initialization requires both model paths, IPC/component ids, "
                "--pool-journal, and --output"
            )
        if (args.parent_budget_gib is None) != (args.child_budget_gib is None):
            parser.error("both component initial budgets are required together")
        if args.pool_gib is None and args.parent_budget_gib is None:
            parser.error(
                "set --pool-gib, or set both component initial budgets so the pool "
                "can be derived from their sum"
            )
        reserve_bytes = int(round(args.reserve_gib * (1024**3)))
        parent_budget_cap_bytes = (
            None
            if args.parent_budget_gib is None
            else int(round(args.parent_budget_gib * (1024**3)))
        )
        child_budget_cap_bytes = (
            None
            if args.child_budget_gib is None
            else int(round(args.child_budget_gib * (1024**3)))
        )
        pool_budget_bytes = (
            int(round(args.pool_gib * (1024**3)))
            if args.pool_gib is not None
            else int(parent_budget_cap_bytes)
            + int(child_budget_cap_bytes)
            + reserve_bytes
        )
        result = initialize(
            parent_model=args.parent_model,
            child_model=args.child_model,
            parent_ipc=args.parent_ipc,
            child_ipc=args.child_ipc,
            parent_component_id=args.parent_component_id,
            child_component_id=args.child_component_id,
            pool_journal_path=args.pool_journal,
            output_path=args.output,
            run_id=args.run_id,
            timeout_s=args.timeout_s,
            pool_budget_bytes=pool_budget_bytes,
            reserve_bytes=reserve_bytes,
            parent_tp=args.parent_tp,
            child_tp=args.child_tp,
            tensor_page_bytes=args.tensor_page_bytes,
            kv_buffers=args.kv_buffers,
            parent_budget_cap_bytes=parent_budget_cap_bytes,
            child_budget_cap_bytes=child_budget_cap_bytes,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
