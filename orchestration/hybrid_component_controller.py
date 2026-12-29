"""Five-component deployment of the existing provider-based Ours-Full policy.

Each program framework owns its AMS journal. The private execution adapter
combines complete, stable journal generations before compiling a single root
frontier across all engines. Native identities never enter the global policy.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ams.beacon import read_semantic_generation
from ams.journal import AppendOnlyOnlineSemanticEpochJournal
from cmm.composite_runtime import CompositeRuntimeTransactionAdapter
from cmm.gmm_rpc_connector import GMMRPCConnector
from cmm.moci_runtime import MOCIProviderRuntimeAdapter
from cmm.quote import PrivateInterval
from cmm.weight_deployment import create_shared_weight_runtimes
from gmm.cli.client import GMMClient
from gmm.online.policy import (
    CONFIDENCE_BOUNDED_BYTE_PROBE,
    FULL_GLOBAL_MINIMIZER,
    RecedingExpectedCostPolicy,
)
from kvcached.cmm_adapter.provider import KVCachedExecutionCMMRuntime, KVCachedExecutionRuntimeConfig
from kvcached.cmm_adapter.retention import lower_live_cmm_semantic_retention_plan
from kvcached.cmm_adapter.runtime import KVCachedComponentBinding, KVCachedRuntimeAdapter
from kvcached.integration.sglang.ame_cmm_state_stamp import commit_cmm_state_request, wait_cmm_state_terminal
from kvcached.integration.sglang.ame_semantic_retention import component_plan_filename, read_private_retention_plan
from orchestration.component_provider_controller import control, _execution_semantic_context
from orchestration.io import atomic_write_json
from orchestration.online_quote_controller import _load_recovery_priors
from orchestration.semantic.frontier import compile_runtime_frontier
from orchestration.semantic.residency import compile_frontier_residency_intents


class HybridPrivateExecutionCut:
    def __init__(self, *, bindings, publisher_configs, recovery_priors, demand_path, plan_directory,
                 diagnostic_path=None):
        self.bindings = {str(row["component_id"]): dict(row) for row in bindings}
        if len(self.bindings) != len(bindings) or not self.bindings:
            raise ValueError("execution bindings must have unique component identities")
        self.shards = []
        for path in publisher_configs:
            cfg = json.loads(Path(path).read_text())
            if cfg.get("journal_storage") != "APPEND_ONLY_LATEST_V2":
                raise ValueError("hybrid execution requires complete append/latest AMS snapshots")
            self.shards.append((
                AppendOnlyOnlineSemanticEpochJournal(Path(cfg["journal_path"]), run_id=cfg["run_id"]),
                Path(cfg["generation_beacon_path"]),
            ))
        if not self.shards:
            raise ValueError("Full requires framework semantic publishers")
        self.priors = recovery_priors
        if not self.priors:
            raise ValueError("Full requires measured execution recovery calibration")
        self.demand_path = Path(demand_path)
        self.plan_directory = Path(plan_directory)
        self.states = {}
        self.contexts = {}
        self.vector = None
        self.last_vector = None
        self.diagnostic_path = None if diagnostic_path is None else Path(diagnostic_path)

    def current_vector(self):
        return tuple(read_semantic_generation(path) for _, path in self.shards)

    def current_epoch(self):
        vector = self.current_vector()
        return sum(0 if value is None else value for value in vector)

    def validate(self):
        if self.vector is None or self.current_vector() != self.vector:
            raise RuntimeError("framework semantic generation changed during the private cut")

    def prepare(self):
        before = self.current_vector()
        if self.last_vector is not None:
            for old, new in zip(self.last_vector, before):
                if old is not None and (new is None or new < old):
                    raise RuntimeError("framework semantic generation regressed")
        merged = {component: [] for component in self.bindings}
        events = []
        for (journal, _), generation in zip(self.shards, before):
            epoch = journal.latest()
            if epoch is None:
                if generation not in (None, 0):
                    raise RuntimeError("framework semantic publication is in flight")
                continue
            if generation != epoch.semantic_generation:
                raise RuntimeError("framework semantic publication is in flight")
            for component, rows in epoch.resource_scope_bindings.items():
                if component not in merged and rows:
                    raise ValueError("semantic scope is outside the execution deployment")
                merged.setdefault(component, []).extend(rows)
            events.extend(epoch.proxy_active_requests)
        capture_id = f"hybrid-private:{time.monotonic_ns()}"
        for component, binding in self.bindings.items():
            commit_cmm_state_request(binding["ipc_name"], capture_id=capture_id,
                                     component_instance_id=component)
        states = {}
        for component, binding in self.bindings.items():
            terminal = wait_cmm_state_terminal(binding["ipc_name"], capture_id=capture_id,
                component_instance_id=component, timeout_s=30, poll_interval_s=0.001)
            if terminal.get("status") != "OBSERVED" or not isinstance(terminal.get("state_stamp"), dict):
                raise RuntimeError(f"execution safe-point capture failed: {component}")
            states[component] = terminal["state_stamp"]
        after = self.current_vector()
        if self.diagnostic_path is not None:
            # These already-materialized counters stay in a private diagnostic
            # file. They are not added to the opaque quotes or policy inputs,
            # and collecting them issues no extra scheduler state request.
            diagnostic = {"scope": "PRIVATE_EXECUTION_CAPTURE_NOT_POLICY_INPUT",
                "monotonic_ns": time.monotonic_ns(), "source_generations": before,
                "finished_generations": after, "generation_stable": after == before,
                "components": {component: {
                    "capture_duration_ns": stamp.get("capture_duration_ns"),
                    "capture_finished_monotonic_ns": stamp.get("capture_finished_monotonic_ns"),
                    "control_plane_observability": stamp["physical_state"].get("control_plane_observability", {}),
                    "queue": {key: stamp["physical_state"].get("queue", {}).get(key)
                              for key in ("running_count", "pending_count")},
                } for component, stamp in states.items()}}
            self.diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            with self.diagnostic_path.open("a") as log:
                log.write(json.dumps(diagnostic) + "\n")
        if after != before:
            raise RuntimeError("framework semantic generation changed during state capture")
        roots = {row["root_id"] for rows in merged.values() for row in rows}
        generation = sum(0 if value is None else value for value in before)
        intents = ()
        if roots:
            frontier = compile_runtime_frontier(merged, states,
                root_weights={root: 1.0 for root in sorted(roots)}, current_events=events)
            intents = compile_frontier_residency_intents(frontier, merged, semantic_epoch=generation)
        contexts = {}
        for component, binding in self.bindings.items():
            context = _execution_semantic_context(self.demand_path, component)
            # A live bound continuation outside an LLM call can return after
            # tool work. This is an observed possible successor, with no
            # trace-suffix prediction or fabricated hit-probability evidence.
            suspended_roots = {row["root_id"] for row in merged[component]
                               if not int(row.get("inflight_request_count", 0))}
            work = context.serialized_successor_work
            work = PrivateInterval(work.lower, max(work.upper, float(len(suspended_roots))))
            contexts[component] = replace(context, semantic_epoch=generation,
                bindings=tuple(merged[component]), intents=tuple(intents), recovery_priors=self.priors,
                submitted_generation_bound_tokens=int(binding["submitted_generation_bound_tokens"]),
                serialized_successor_work=work)
        self.states, self.contexts, self.vector, self.last_vector = states, contexts, before, before
        return {"semantic_epoch": generation, "source_generations": before,
                "live_root_count": len(roots), "intent_count": len(intents),
                "root_weighting": "ONE_GLOBAL_FRONTIER_ONE_WEIGHT_PER_ROOT"}

    def publish_retention(self):
        self.validate()
        self.plan_directory.mkdir(parents=True, exist_ok=True)
        result = {}
        for component, context in self.contexts.items():
            state = self.states[component]
            budget = int(state["physical_state"]["budget"]["actual_bytes"])
            path = self.plan_directory / component_plan_filename(component)
            incumbents = ()
            if path.is_file():
                incumbents = tuple(read_private_retention_plan(path)["selected_scope_digests"])
            plan = lower_live_cmm_semantic_retention_plan(component_instance_id=component,
                target_budget_bytes=budget, state=state, bindings=context.bindings,
                intents=context.intents, recovery_priors=context.recovery_priors,
                submitted_generation_bound_tokens=context.submitted_generation_bound_tokens,
                semantic_epoch=context.semantic_epoch, include_opportunistic=True,
                incumbent_scope_digests=incumbents, require_recovery_prior=True)
            atomic_write_json(path, plan.to_private_mapping())
            result[component] = {"status": "PUBLISHED", "semantic_epoch": plan.semantic_epoch,
                "selected_scope_count": len(plan.selected_scope_digests),
                "selected_resident_bytes": plan.selected_resident_bytes}
        return result


def arrival_origin_reached(path: Path) -> bool:
    try:
        origin = json.loads(path.read_text())
    except FileNotFoundError:
        return False
    return time.monotonic_ns() >= int(origin["monotonic_ns"])


def hybrid_receding_policy():
    # Provider quotes already include conservative transition upper bounds,
    # and preference.expected_improvement_seconds is net of those costs.
    # The former extra fixed 5-second gate never learned from component
    # terminals and could reject a persistently profitable measured move.
    # Keep component costs, confidence bounds, stable cuts, dwell and exact
    # source/terminal checks; add no second deployment-wide setup charge.
    return RecedingExpectedCostPolicy(
        required_stable_cuts=2,
        minimum_dwell_seconds=6.0,
        transition_mean_seconds=0.0,
        maximum_evidence_gap_seconds=10.0,
        action_projection=CONFIDENCE_BOUNDED_BYTE_PROBE,
        full_action_rule=FULL_GLOBAL_MINIMIZER,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    client = GMMClient(cfg["gmm_socket"])
    cut = HybridPrivateExecutionCut(bindings=cfg["execution_bindings"],
        publisher_configs=cfg["publisher_configs"],
        recovery_priors=_load_recovery_priors([Path(path) for path in cfg["recovery_calibrations"]]),
        demand_path=cfg["program_demand"], plan_directory=cfg["retention_plan_directory"],
        diagnostic_path=Path(cfg["output"]).with_suffix(".execution-observations.jsonl"))
    with create_shared_weight_runtimes(client=client, deployment_path=Path(cfg["weight_component_config"]),
        program_demand_path=Path(cfg["program_demand"]),
        summary_base_overrides=cfg.get("summary_base_overrides", {}),
        profile_state_directory=Path(cfg["profile_state_directory"])) as resources:
        weight_adapter = MOCIProviderRuntimeAdapter(client=client, providers=resources.runtimes,
            journal_directory=Path(cfg["action_directory"]), readiness_probes=resources.readiness_probes,
            profile_state_directory=Path(cfg["profile_state_directory"]))
        executions = []
        for component, binding in cut.bindings.items():
            executions.append(KVCachedExecutionCMMRuntime(connector=GMMRPCConnector(client, component),
                ipc_name=binding["ipc_name"], config=KVCachedExecutionRuntimeConfig(
                    physical_rate_lower=0.05, physical_rate_upper=256,
                    service_horizon_seconds=30, transition_upper_seconds=5),
                semantic_epoch_reader=cut.current_epoch,
                semantic_context_reader=lambda component=component: cut.contexts[component],
                state_stamp_reader=lambda _targets, component=component: cut.states[component],
                profile_state_directory=Path(cfg["profile_state_directory"])))
        execution_adapter = KVCachedRuntimeAdapter(tuple(KVCachedComponentBinding(
            component_id=c, ipc_name=b["ipc_name"]) for c, b in cut.bindings.items()),
            semantic_epoch=cut.current_epoch, terminal_timeout_s=120, capture_timeout_s=30,
            capture_id_prefix=f"hybrid-action:{time.monotonic_ns()}",
            transition_observers={p.component_instance_id: p.observe_transition for p in executions},
            transition_progress_probes={p.component_instance_id: p.transition_progress_probe for p in executions})
        adapter = CompositeRuntimeTransactionAdapter(((tuple(cut.bindings), execution_adapter),
            (tuple(p.component_instance_id for p in resources.runtimes), weight_adapter)))
        result = control(providers=(*resources.runtimes, *executions), runtime_adapter=adapter,
            pool_budget_bytes=int(cfg["pool_budget_bytes"]), output_path=Path(cfg["output"]),
            control_interval_seconds=float(cfg.get("control_interval_seconds", 3)),
            timeout_seconds=float(cfg.get("timeout_seconds", 43200)), actuation_arm="ours_full",
            receding_policy=hybrid_receding_policy(),
            private_cut_preparer=cut.prepare, private_cut_validator=cut.validate,
            private_retention_publisher=cut.publish_retention,
            decision_journal_path=Path(cfg["output"]).with_suffix(".decisions.jsonl"),
            actuation_gate=lambda: arrival_origin_reached(Path(cfg["arrival_origin_path"])))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
