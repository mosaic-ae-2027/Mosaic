#!/usr/bin/env python3
"""Run the existing Ours-OS/Ours-Full allocator over generic CMM providers.

This module is a mechanism-level controller shell.  It does not define a new
allocation policy: candidate ranking is delegated to the same
``evaluate_component_quote_providers`` entry used by the multi-LLM path, and
actuation uses the existing exact donor-first transaction protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cmm.moci_runtime import MOCIProviderRuntimeAdapter  # noqa: E402
from cmm.composite_runtime import CompositeRuntimeTransactionAdapter  # noqa: E402
from cmm.gmm_rpc_connector import GMMRPCConnector  # noqa: E402
from cmm.weight_deployment import create_shared_weight_runtimes  # noqa: E402
from ams.call_demand import read_component_demand_summary_or_empty  # noqa: E402
from ams.beacon import read_semantic_generation  # noqa: E402
from ams.journal import AppendOnlyOnlineSemanticEpochJournal  # noqa: E402
from cmm.quote import PrivateInterval  # noqa: E402
from gmm.cli.client import GMMClient  # noqa: E402
from gmm.online.envelope import compile_physical_memory_envelope  # noqa: E402
from gmm.online.policy import (  # noqa: E402
    CONFIDENCE_BOUNDED_BYTE_PROBE,
    FULL_GLOBAL_MINIMIZER,
    RecedingExpectedCostPolicy,
)
from gmm.online.projection import compile_projected_budget_transaction  # noqa: E402
from gmm.online.transaction import execute_budget_transaction  # noqa: E402
from orchestration.component_quote_domain import (  # noqa: E402
    compile_component_provider_domain,
)
from orchestration.io import atomic_write_json  # noqa: E402
from orchestration.semantic.frontier import compile_runtime_frontier  # noqa: E402
from orchestration.semantic.residency import (  # noqa: E402
    compile_frontier_residency_intents,
)
from orchestration.online_quote_controller import (  # noqa: E402
    evaluate_component_quote_providers,
)
from kvcached.cmm_adapter.provider import (  # noqa: E402
    KVCachedExecutionCMMRuntime,
    KVCachedExecutionRuntimeConfig,
    KVCachedExecutionSemanticContext,
)
from kvcached.cmm_adapter.runtime import (  # noqa: E402
    KVCachedComponentBinding,
    KVCachedRuntimeAdapter,
)
from kvcached.cmm_adapter.retention import (  # noqa: E402
    lower_live_cmm_semantic_retention_plan,
)
from kvcached.integration.sglang.ame_semantic_retention import (  # noqa: E402
    component_plan_filename,
    read_private_retention_plan,
)


class ComponentProviderControllerError(RuntimeError):
    pass


def _execution_semantic_context(
    program_demand_path: str | Path,
    component_instance_id: str,
) -> KVCachedExecutionSemanticContext:
    """Lower an anonymous AMS route cut for one execution-state CMM.

    A root already materialized at this component is left to the OS backlog.
    A still-live root outside the component is a possible serialized successor.
    Its hit probability is learned causally from completed program routes with
    a Beta(1,1) prior.  Component-native reservation geometry is intentionally
    absent here and is added only inside the receiving CMM adapter.
    """

    row = read_component_demand_summary_or_empty(
        program_demand_path, component_instance_id
    )
    reachable = int(row.get("reachable_root_count", 0))
    materialized = int(row.get("successor_root_count", 0))
    route_hits = int(row.get("route_hit_root_count", 0))
    route_completions = int(row.get("route_completed_root_count", 0))
    completed_hits = int(row.get("route_completed_hit_root_count", 0))
    if min(
        reachable,
        materialized,
        route_hits,
        route_completions,
        completed_hits,
    ) < 0 or completed_hits > route_completions:
        raise ComponentProviderControllerError(
            "AMS execution demand counters are invalid"
        )
    successors = max(0, reachable - materialized)
    alpha = 1.0 + float(route_hits)
    beta = 1.0 + float(route_completions - completed_hits)
    probability = alpha / (alpha + beta)
    expected = float(successors) * probability
    variance = (
        float(successors)
        * alpha
        * beta
        * (alpha + beta + float(successors))
        / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    )
    radius = 1.96 * math.sqrt(max(0.0, variance))
    return KVCachedExecutionSemanticContext(
        semantic_epoch=int(row.get("semantic_generation", 0)),
        serialized_successor_work=PrivateInterval(
            max(0.0, expected - radius),
            min(float(successors), expected + radius),
        ),
    )


def _candidate_mapping(candidate: Any) -> Mapping[str, Any]:
    return {
        "candidate_id": str(candidate.candidate_id),
        "budgets": dict(candidate.by_component),
        "reserve_bytes": int(candidate.reserve_bytes),
    }


def _publish_execution_retention_plan(
    *,
    provider: KVCachedExecutionCMMRuntime,
    semantic_journal: AppendOnlyOnlineSemanticEpochJournal,
    generation_beacon_path: Path,
    plan_directory: Path,
    max_selected_scopes: int | None,
) -> Mapping[str, Any]:
    """Lower one coherent AMS cut entirely inside the execution CMM.

    The private journal contains backend bindings, while the output contains
    only opaque scope digests understood by KVCached.  Neither representation
    enters candidate compilation or the GMM policy.  Missing recovery
    calibration is permitted only for this local retention action: it yields
    zero public recovery seconds and uses observed lifecycle/progress solely
    to choose among resident MUST-resume scopes.
    """

    epoch = semantic_journal.latest()
    if epoch is None:
        return {"status": "WAITING_FOR_SEMANTIC_EPOCH"}
    beacon = read_semantic_generation(generation_beacon_path)
    if beacon != int(epoch.semantic_generation):
        return {
            "status": "SEMANTIC_PUBLICATION_IN_FLIGHT",
            "journal_generation": int(epoch.semantic_generation),
            "generation_beacon": beacon,
        }
    component = provider.component_instance_id
    bindings = {
        component: tuple(epoch.resource_scope_bindings.get(component) or ())
    }
    if not bindings[component]:
        return {"status": "NO_LIVE_EXECUTION_SCOPE"}
    state = provider.latest_state_stamp
    if not isinstance(state, Mapping):
        return {"status": "WAITING_FOR_EXECUTION_STATE"}
    roots = {
        str(row.get("root_id") or "")
        for row in bindings[component]
        if str(row.get("root_id") or "")
    }
    if not roots:
        return {"status": "NO_LIVE_EXECUTION_ROOT"}
    frontier = compile_runtime_frontier(
        bindings,
        {component: state},
        root_weights={root: 1.0 for root in sorted(roots)},
        current_events=epoch.proxy_active_requests,
    )
    intents = compile_frontier_residency_intents(
        frontier,
        bindings,
        semantic_epoch=int(epoch.semantic_generation),
    )
    target_budget = provider.current_budget_bytes
    if target_budget is None:
        return {"status": "WAITING_FOR_EXECUTION_BUDGET"}
    plan_directory.mkdir(parents=True, exist_ok=True)
    plan_path = plan_directory / component_plan_filename(component)
    incumbents: Sequence[str] = ()
    if plan_path.is_file():
        try:
            incumbents = tuple(
                read_private_retention_plan(plan_path)[
                    "selected_scope_digests"
                ]
            )
        except (OSError, ValueError):
            incumbents = ()
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=component,
        target_budget_bytes=target_budget,
        state=state,
        bindings=bindings[component],
        intents=intents,
        recovery_priors={},
        submitted_generation_bound_tokens=0,
        semantic_epoch=int(epoch.semantic_generation),
        include_opportunistic=True,
        max_selected_scopes=max_selected_scopes,
        incumbent_scope_digests=incumbents,
        require_recovery_prior=False,
    )
    atomic_write_json(plan_path, plan.to_private_mapping())
    return {
        "status": "PUBLISHED",
        "semantic_epoch": int(plan.semantic_epoch),
        "intent_count": len(intents),
        "selected_scope_count": len(plan.selected_scope_digests),
        "selected_resident_bytes": int(plan.selected_resident_bytes),
        "retention_capacity_bytes": int(plan.retention_capacity_bytes),
        "uncalibrated_recovery_seconds_exposed": False,
        "raw_scope_ids_exposed": False,
    }


def _selected_candidate(
    candidates: Sequence[Any],
    shadow: Mapping[str, Any],
    *,
    actuation_arm: str = "ours_full",
) -> Any | None:
    if actuation_arm not in {"ours_os", "ours_full"}:
        raise ValueError(f"unsupported actuation arm: {actuation_arm}")
    allocation = shadow.get(actuation_arm)
    if not isinstance(allocation, Mapping):
        return None
    selected = str(allocation.get("authorized_candidate_id") or "")
    matches = [candidate for candidate in candidates if candidate.candidate_id == selected]
    if len(matches) != 1:
        raise ComponentProviderControllerError(
            "authorized candidate is outside the compiled domain"
        )
    return matches[0]


def _candidate_by_id(candidates: Sequence[Any], candidate_id: str) -> Any:
    matches = [
        candidate
        for candidate in candidates
        if candidate.candidate_id == candidate_id
    ]
    if len(matches) != 1:
        raise ComponentProviderControllerError(
            "receding-policy candidate is outside the compiled domain"
        )
    return matches[0]


def control(
    *,
    providers: Sequence[Any],
    runtime_adapter: Any,
    pool_budget_bytes: int,
    output_path: Path,
    control_interval_seconds: float,
    timeout_seconds: float,
    transition_hysteresis_seconds: float = 0.0,
    actuation_enabled: bool = True,
    actuation_arm: str = "ours_full",
    maximum_ticks: int | None = None,
    receding_policy: Any | None = None,
    private_retention_publisher: Callable[[], Mapping[str, Any]] | None = None,
    private_cut_preparer: Callable[[], Mapping[str, Any]] | None = None,
    private_cut_validator: Callable[[], None] | None = None,
    decision_journal_path: Path | None = None,
    actuation_gate: Callable[[], bool] | None = None,
) -> Mapping[str, Any]:
    if pool_budget_bytes <= 0:
        raise ValueError("pool budget must be positive")
    if min(control_interval_seconds, timeout_seconds) <= 0.0:
        raise ValueError("controller timing must be positive")
    if maximum_ticks is not None and maximum_ticks <= 0:
        raise ValueError("maximum tick count must be positive")
    if actuation_arm not in {"ours_os", "ours_full"}:
        raise ValueError(f"unsupported actuation arm: {actuation_arm}")
    rows = tuple(providers)
    if not rows:
        raise ValueError("provider set is empty")
    policy = receding_policy or RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=6.0,
        # Conservative cold setup prior; strong transaction terminals replace
        # it with component-private causal transition profiles at runtime.
        transition_mean_seconds=5.0,
        maximum_evidence_gap_seconds=10.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=FULL_GLOBAL_MINIMIZER,
    )

    started_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_seconds
    decisions: list[Mapping[str, Any]] = []
    decision_journal = None
    if decision_journal_path is not None:
        decision_journal_path.parent.mkdir(parents=True, exist_ok=True)
        decision_journal = decision_journal_path.open("x", buffering=1, encoding="utf-8")
    stop_requested = False

    def request_stop(*_args: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    old_sigterm = signal.signal(signal.SIGTERM, request_stop)
    old_sigint = signal.signal(signal.SIGINT, request_stop)

    def report(valid: bool | None = None, *, final: bool = False) -> Mapping[str, Any]:
        payload = {
            "schema_version": "ame.component-provider-online-controller.v1",
            "valid": (
                any(row.get("status") in {"HOLD", "ACTION_CONVERGED"} for row in decisions)
                or any(row.get("status") == "SHADOW_ONLY" for row in decisions)
                if valid is None
                else bool(valid)
            ),
            "pool_budget_bytes": int(pool_budget_bytes),
            "component_instance_ids": sorted(
                provider.component_instance_id for provider in rows
            ),
            "decision_count": len(decisions),
            "decisions": decisions if decision_journal is None or final else decisions[-8:],
            "decision_journal": None if decision_journal_path is None else str(decision_journal_path),
            "decisions_complete": decision_journal is None or final,
            "policy_core": (
                "EXISTING_OURS_OS_OURS_FULL_RECEDING_EXPECTED_COST"
            ),
            "actuation_arm": actuation_arm,
            "transaction_protocol": "EXISTING_EXACT_DONOR_FIRST",
            "native_component_state_exposed": False,
            "started_at_monotonic_ns": started_ns,
            "finished_at_monotonic_ns": time.monotonic_ns(),
        }
        atomic_write_json(output_path, payload)
        return payload

    try:
        tick = 0
        while (
            not stop_requested
            and time.monotonic() < deadline
            and (maximum_ticks is None or tick < maximum_ticks)
        ):
            tick += 1
            tick_started_ns = time.monotonic_ns()
            row: dict[str, Any] = {
                "tick": tick,
                "started_at_monotonic_ns": tick_started_ns,
                "status": "STARTED",
                "actuation": None,
            }
            try:
                if private_cut_preparer is not None:
                    row["private_cut"] = private_cut_preparer()
                observed_ns = time.monotonic_ns()
                observations = tuple(
                    provider.sample(observed_at_monotonic_ns=observed_ns)
                    for provider in rows
                )
                if private_cut_validator is not None:
                    private_cut_validator()
                if private_retention_publisher is not None:
                    row["private_semantic_retention"] = (
                        private_retention_publisher()
                    )
                current = {
                    provider.component_instance_id: int(observation.budget_bytes)
                    for provider, observation in zip(rows, observations)
                }
                if sum(current.values()) > pool_budget_bytes:
                    raise ComponentProviderControllerError(
                        "live component budgets overcommit the global pool"
                    )
                service_floors = {}
                for provider in rows:
                    reader = getattr(
                        provider, "get_minimum_service_budget_bytes", None
                    )
                    if callable(reader):
                        service_floors[provider.component_instance_id] = int(
                            reader()
                        )
                candidates = compile_component_provider_domain(
                    rows,
                    current,
                    pool_budget_bytes=pool_budget_bytes,
                    minimum_service_budgets=service_floors,
                )
                cut_ns = time.monotonic_ns()
                shadow = evaluate_component_quote_providers(
                    candidates,
                    rows,
                    (),
                    cut_monotonic_ns=cut_ns,
                    transition_hysteresis_seconds=transition_hysteresis_seconds,
                )
                if private_cut_validator is not None:
                    private_cut_validator()
                row["current_budgets"] = current
                row["minimum_service_budgets"] = service_floors
                row["candidate_count"] = len(candidates)
                row["expected_cost_shadow"] = shadow
                instantaneous = _selected_candidate(
                    candidates, shadow, actuation_arm=actuation_arm
                )
                row["actuation_gate_open"] = actuation_gate is None or bool(actuation_gate())
                if instantaneous is None:
                    row["status"] = "MODEL_WARMING_HOLD"
                elif not row["actuation_gate_open"]:
                    row["status"] = "STARTUP_SHADOW_ONLY"
                else:
                    decision = policy.observe(
                        tick=tick,
                        observed_at_monotonic_ns=cut_ns,
                        expected_cost_shadow=shadow,
                        arm={"ours_os": "OURS_OS", "ours_full": "OURS_FULL"}[
                            actuation_arm
                        ],
                    )
                    row["receding_decision"] = decision.to_mapping()
                    selected_id = (
                        decision.action_candidate_id
                        or decision.incumbent_candidate_id
                    )
                    selected = _candidate_by_id(candidates, selected_id)
                    target = dict(selected.by_component)
                    row["authorized_candidate_id"] = selected.candidate_id
                    row["target_budgets"] = target
                    if target == current or not actuation_enabled:
                        row["status"] = (
                            "HOLD" if target == current else "SHADOW_ONLY"
                        )
                    else:
                        bindings = runtime_adapter.capture_transition_bindings(target)
                        projected = compile_projected_budget_transaction(
                            projected_candidate=_candidate_mapping(selected),
                            current_budgets=current,
                            pool_budget_bytes=pool_budget_bytes,
                            transition_bindings=bindings,
                        )
                        terminal = execute_budget_transaction(
                            projected.transaction,
                            adapter=runtime_adapter,
                            decision_id=f"provider-controller:{started_ns}:{tick}",
                            refresh_donor_binding_on_epoch_drift=True,
                        )
                        row["actuation"] = {
                            "projection": projected.public_projection(),
                            "terminal": terminal,
                        }
                        row["status"] = (
                            "ACTION_CONVERGED"
                            if terminal.get("terminal_status")
                            == "TRANSACTION_CONVERGED"
                            else "ACTION_FAILED"
                        )
                        if row["status"] == "ACTION_CONVERGED":
                            policy.mark_action_committed(
                                target_candidate_id=selected.candidate_id,
                                finished_at_monotonic_ns=time.monotonic_ns(),
                                target_budget_bytes=target,
                            )
                        else:
                            policy.mark_action_rejected()
            except Exception as exc:  # noqa: BLE001
                if row.get("target_budgets") != row.get("current_budgets"):
                    policy.mark_action_rejected()
                row["status"] = "TICK_ERROR"
                row["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                row["finished_at_monotonic_ns"] = time.monotonic_ns()
                decisions.append(row)
                if decision_journal is not None:
                    decision_journal.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                report()
            remaining = control_interval_seconds - (
                (time.monotonic_ns() - tick_started_ns) / 1_000_000_000
            )
            if remaining > 0.0 and not stop_requested:
                time.sleep(remaining)
        return report(final=True)
    finally:
        if decision_journal is not None:
            decision_journal.close()
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmm-socket", default="/tmp/gmm/gmm.sock")
    parser.add_argument("--component-config", type=Path, required=True)
    parser.add_argument("--program-demand", type=Path, required=True)
    parser.add_argument("--pool-budget-bytes", type=int)
    parser.add_argument("--physical-capacity-bytes", type=int)
    parser.add_argument("--safety-reserve-bytes", type=int, default=0)
    parser.add_argument(
        "--fixed-reservation",
        action="append",
        default=[],
        metavar="NAME=BYTES",
        help="deployment-fixed GPU allocation removed before candidate compilation",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action-journal-dir", type=Path, required=True)
    parser.add_argument(
        "--profile-state-dir",
        type=Path,
        help="optional CMM-local causal profile store shared across controller restarts",
    )
    parser.add_argument("--control-interval-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=float, default=7200.0)
    parser.add_argument("--transition-hysteresis-seconds", type=float, default=0.0)
    parser.add_argument("--required-stable-cuts", type=int, default=2)
    parser.add_argument("--minimum-dwell-seconds", type=float, default=6.0)
    parser.add_argument("--transition-mean-seconds", type=float, default=5.0)
    parser.add_argument("--maximum-evidence-gap-seconds", type=float, default=10.0)
    parser.add_argument("--maximum-ticks", type=int)
    parser.add_argument("--shadow-only", action="store_true")
    parser.add_argument(
        "--actuation-arm",
        choices=("ours_os", "ours_full"),
        default="ours_full",
        help=(
            "select which arm of the shared Ours policy is actuated; both arms "
            "are always evaluated and recorded"
        ),
    )
    parser.add_argument(
        "--summary-base", action="append", default=[], metavar="COMPONENT=URL"
    )
    parser.add_argument("--execution-component")
    parser.add_argument("--execution-ipc-name")
    parser.add_argument("--execution-rate-lower", type=float, default=0.05)
    parser.add_argument("--execution-rate-upper", type=float, default=256.0)
    parser.add_argument("--execution-service-horizon-seconds", type=float, default=30.0)
    parser.add_argument("--execution-transition-upper-seconds", type=float, default=2.0)
    parser.add_argument("--execution-minimum-rate-samples", type=int, default=4)
    parser.add_argument("--semantic-run-id")
    parser.add_argument("--semantic-journal", type=Path)
    parser.add_argument("--semantic-generation-beacon", type=Path)
    parser.add_argument("--semantic-retention-plan-dir", type=Path)
    parser.add_argument(
        "--semantic-retention-max-scopes",
        type=int,
        default=0,
        help="CMM-private scope cap; zero lets the byte budget be the only cap",
    )
    args = parser.parse_args()
    if (args.pool_budget_bytes is None) == (args.physical_capacity_bytes is None):
        raise ValueError(
            "set exactly one of --pool-budget-bytes or --physical-capacity-bytes"
        )
    fixed_reservations = {}
    for raw in args.fixed_reservation:
        name, separator, raw_bytes = raw.partition("=")
        if not separator or not name.strip():
            raise ValueError("--fixed-reservation must be NAME=BYTES")
        fixed_reservations[name.strip()] = int(raw_bytes)
    if args.pool_budget_bytes is not None:
        if fixed_reservations or args.safety_reserve_bytes:
            raise ValueError(
                "fixed/safety reservations require --physical-capacity-bytes"
            )
        pool_budget_bytes = int(args.pool_budget_bytes)
    else:
        envelope = compile_physical_memory_envelope(
            physical_capacity_bytes=int(args.physical_capacity_bytes),
            safety_reserve_bytes=int(args.safety_reserve_bytes),
            fixed_reservations=fixed_reservations,
        )
        pool_budget_bytes = envelope.elastic_pool_bytes
    overrides = {}
    for raw in args.summary_base:
        component, separator, url = raw.partition("=")
        if not separator or not component.strip() or not url.strip():
            raise ValueError("--summary-base must be COMPONENT=URL")
        overrides[component.strip()] = url.strip()
    client = GMMClient(str(args.gmm_socket))
    with create_shared_weight_runtimes(
        client=client,
        deployment_path=args.component_config,
        program_demand_path=args.program_demand,
        summary_base_overrides=overrides,
        profile_state_directory=args.profile_state_dir,
    ) as resources:
        weight_adapter = MOCIProviderRuntimeAdapter(
            client=client,
            providers=resources.runtimes,
            journal_directory=args.action_journal_dir,
            readiness_probes=resources.readiness_probes,
            profile_state_directory=args.profile_state_dir,
        )
        providers = list(resources.runtimes)
        adapter: Any = weight_adapter
        private_retention_publisher = None
        execution_requested = any(
            value is not None
            for value in (args.execution_component, args.execution_ipc_name)
        )
        if execution_requested:
            if not args.execution_component or not args.execution_ipc_name:
                raise ValueError(
                    "execution component and IPC name must be set together"
                )
            component = str(args.execution_component)

            def execution_semantic_epoch() -> int:
                return int(
                    read_component_demand_summary_or_empty(
                        args.program_demand, component
                    )["semantic_generation"]
                )

            execution_provider = KVCachedExecutionCMMRuntime(
                connector=GMMRPCConnector(client, component),
                ipc_name=str(args.execution_ipc_name),
                config=KVCachedExecutionRuntimeConfig(
                    physical_rate_lower=float(args.execution_rate_lower),
                    physical_rate_upper=float(args.execution_rate_upper),
                    service_horizon_seconds=float(
                        args.execution_service_horizon_seconds
                    ),
                    transition_upper_seconds=float(
                        args.execution_transition_upper_seconds
                    ),
                    minimum_rate_samples=int(
                        args.execution_minimum_rate_samples
                    ),
                ),
                semantic_epoch_reader=execution_semantic_epoch,
                semantic_context_reader=lambda: _execution_semantic_context(
                    args.program_demand, component
                ),
                profile_state_directory=args.profile_state_dir,
            )
            execution_adapter = KVCachedRuntimeAdapter(
                (
                    KVCachedComponentBinding(
                        component_id=component,
                        ipc_name=str(args.execution_ipc_name),
                    ),
                ),
                semantic_epoch=execution_semantic_epoch,
                terminal_timeout_s=120.0,
                capture_timeout_s=30.0,
                capture_id_prefix=f"heterogeneous-provider:{time.monotonic_ns()}",
                transition_observers={
                    component: execution_provider.observe_transition
                },
                transition_progress_probes={
                    component: execution_provider.transition_progress_probe
                },
            )
            providers.append(execution_provider)
            adapter = CompositeRuntimeTransactionAdapter(
                (
                    ((component,), execution_adapter),
                    (
                        tuple(
                            provider.component_instance_id
                            for provider in resources.runtimes
                        ),
                        weight_adapter,
                    ),
                )
            )
            semantic_options = (
                args.semantic_run_id,
                args.semantic_journal,
                args.semantic_generation_beacon,
                args.semantic_retention_plan_dir,
            )
            if any(value is not None for value in semantic_options):
                if not all(value is not None for value in semantic_options):
                    raise ValueError(
                        "semantic run, journal, beacon, and plan directory "
                        "must be set together"
                    )
                if args.semantic_retention_max_scopes < 0:
                    raise ValueError(
                        "semantic retention scope cap must be nonnegative"
                    )
                semantic_journal = AppendOnlyOnlineSemanticEpochJournal(
                    args.semantic_journal.resolve(),
                    run_id=str(args.semantic_run_id),
                )

                def publish_private_retention() -> Mapping[str, Any]:
                    return _publish_execution_retention_plan(
                        provider=execution_provider,
                        semantic_journal=semantic_journal,
                        generation_beacon_path=(
                            args.semantic_generation_beacon.resolve()
                        ),
                        plan_directory=args.semantic_retention_plan_dir.resolve(),
                        max_selected_scopes=(
                            None
                            if args.semantic_retention_max_scopes == 0
                            else int(args.semantic_retention_max_scopes)
                        ),
                    )

                private_retention_publisher = publish_private_retention
        result = control(
            providers=tuple(providers),
            runtime_adapter=adapter,
            pool_budget_bytes=pool_budget_bytes,
            output_path=args.output,
            control_interval_seconds=args.control_interval_seconds,
            timeout_seconds=args.timeout_seconds,
            transition_hysteresis_seconds=args.transition_hysteresis_seconds,
            actuation_enabled=not args.shadow_only,
            actuation_arm=args.actuation_arm,
            maximum_ticks=args.maximum_ticks,
            receding_policy=RecedingExpectedCostPolicy(
                required_stable_cuts=args.required_stable_cuts,
                minimum_dwell_seconds=args.minimum_dwell_seconds,
                transition_mean_seconds=args.transition_mean_seconds,
                maximum_evidence_gap_seconds=args.maximum_evidence_gap_seconds,
                action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
                full_action_rule=FULL_GLOBAL_MINIMIZER,
            ),
            private_retention_publisher=private_retention_publisher,
            decision_journal_path=args.output.with_suffix(".decisions.jsonl"),
        )
    print(json.dumps({"output": str(args.output), "valid": result["valid"]}))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
