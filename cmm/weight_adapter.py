"""Component-neutral adapter from MOCI + AMS summaries to weight quotes."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

from cmm.arrival_window import NextCallArrivalWindow
from cmm.provider import ComponentQuoteCut
from cmm.quote import PrivateInterval
from cmm.weight_provider import (
    SharedWeightRuntimeModel,
    SharedWeightServingObservation,
)
from gmm.connectors.base import ComponentConnector
from gmm.types import BudgetDomain


class SharedWeightCMMAdapterError(ValueError):
    pass


WeightDemandReader = Callable[[], Mapping[str, Any]]
ProgramDemandReader = Callable[[], Mapping[str, Any]]


class SharedWeightCMMAdapter:
    """Local CMM adapter; the GMM receives only its closed quote cut.

    ``weight_demand_reader`` may use an in-process callback, UDS, or HTTP.  It
    must return only aggregate AMS counts.  The adapter intentionally rejects
    private active-call rows so a transport mistake cannot leak identities to
    the global control path.
    """

    def __init__(
        self,
        *,
        connector: ComponentConnector,
        runtime_model: SharedWeightRuntimeModel,
        weight_demand_reader: WeightDemandReader,
        program_demand_reader: ProgramDemandReader,
        route_prior_alpha: float = 1.0,
        route_prior_beta: float = 1.0,
    ) -> None:
        if connector.component_name != runtime_model.component_instance_id:
            raise SharedWeightCMMAdapterError("connector/model identity mismatch")
        self._connector = connector
        self._model = runtime_model
        self._read_weight_demand = weight_demand_reader
        self._read_program_demand = program_demand_reader
        if min(float(route_prior_alpha), float(route_prior_beta)) <= 0.0:
            raise SharedWeightCMMAdapterError("route priors must be positive")
        self._route_prior_alpha = float(route_prior_alpha)
        self._route_prior_beta = float(route_prior_beta)
        self._arrival_window = NextCallArrivalWindow(runtime_model.service_horizon_seconds)

    @property
    def component_instance_id(self) -> str:
        return self._model.component_instance_id

    def get_budget_domain(self) -> BudgetDomain:
        connector_domain = self._connector.get_budget_domain()
        model_domain = self._model.get_budget_domain()
        if connector_domain != model_domain:
            raise SharedWeightCMMAdapterError(
                "runtime model drifted from the CMM-published budget domain"
            )
        return connector_domain

    def sample(
        self,
        *,
        observed_at_monotonic_ns: int | None = None,
    ) -> SharedWeightServingObservation:
        serving = self._connector.get_serving_info()
        demand = self._read_weight_demand()
        program = self._read_program_demand()
        if not isinstance(demand, Mapping):
            raise SharedWeightCMMAdapterError("weight demand summary is absent")
        if not isinstance(program, Mapping):
            raise SharedWeightCMMAdapterError("program demand summary is absent")
        if "active_calls" in demand or "root_ids" in demand or "unit_ids" in demand:
            raise SharedWeightCMMAdapterError(
                "private AMS identities crossed the CMM quote boundary"
            )
        if demand.get("schema_version") != "ams.weight-demand-summary.v1":
            raise SharedWeightCMMAdapterError("weight demand schema is unsupported")
        if program.get("schema_version") != "ams.component-demand-summary.v1":
            raise SharedWeightCMMAdapterError("program demand schema is unsupported")
        if program.get("component_instance_id") != self.component_instance_id:
            raise SharedWeightCMMAdapterError("program demand component mismatch")
        if any(
            program.get(field) not in (False, None)
            for field in ("raw_root_ids_exposed", "raw_call_ids_exposed")
        ):
            raise SharedWeightCMMAdapterError(
                "private AMS identities crossed the CMM quote boundary"
            )
        active_calls = int(demand.get("active_call_count", -1))
        active_roots = int(demand.get("active_root_count", -1))
        materialized_roots = int(program.get("successor_root_count", -1))
        reachable_roots = int(program.get("reachable_root_count", 0))
        route_completions = int(program.get("route_completed_root_count", 0))
        route_hits = int(program.get("route_hit_root_count", 0))
        route_completed_hits = int(
            program.get("route_completed_hit_root_count", route_hits)
        )
        route_starts = int(program.get("route_started_root_count", 0))
        lifetime_counters_present = bool(
            program.get("route_lifetime_counters_present", False)
        )
        active_hit_roots = int(program.get("active_hit_root_count", 0))
        active_route_calls = int(program.get("active_route_call_count", 0))
        completed_route_calls = int(program.get("completed_route_call_count", 0))
        completed_route_call_squares = int(
            program.get("completed_route_call_square_sum", 0)
        )
        route_counters_present = any(
            field in program
            for field in (
                "route_started_root_count",
                "route_completed_root_count",
                "route_hit_root_count",
                "route_completed_hit_root_count",
            )
        )
        # Work multiplicity is learned only from completed hit routes.  Calls
        # on live routes are right-censored observations, not completed
        # lifetimes.  Older journals lack these counters and retain the former
        # hit-time estimator for compatibility.
        program_arrivals = int(
            route_starts
            if route_counters_present
            else program.get("announced_call_count", 0)
        )
        program_completions = int(
            route_completed_hits
            if lifetime_counters_present
            else route_hits
            if route_counters_present
            else program.get("completed_call_count", 0)
        )
        completed_program_work = (
            completed_route_calls if lifetime_counters_present else None
        )
        semantic_epoch = int(program.get("semantic_generation", -1))
        if (
            materialized_roots < 0
            or reachable_roots < 0
            or program_arrivals < 0
            or program_completions < 0
            or program_completions > program_arrivals
            or route_completions < 0
            or route_hits < 0
            or route_completed_hits < 0
            or route_completed_hits > route_completions
            or route_completed_hits > route_hits
            or route_hits > route_starts
            or route_starts < route_completions
            or (
                lifetime_counters_present
                and (
                    active_hit_roots < 0
                    or active_hit_roots > reachable_roots
                    or active_route_calls < active_hit_roots
                    or completed_route_calls < route_completed_hits
                    or completed_route_call_squares < completed_route_calls
                )
            )
            or semantic_epoch < 0
        ):
            raise SharedWeightCMMAdapterError("program demand counters are invalid")
        # AMS announces a logical component route before the local request is
        # visible.  Once the root reaches this CMM, its work belongs to the OS
        # backlog term and must not also be priced as a successor.  The CMM
        # performs this aggregate lowering; neither root identities nor the
        # distinction between program/local counts crosses into the GMM.
        materialized_successors = max(0, materialized_roots - active_roots)
        reachable_successors = max(
            0, reachable_roots - max(active_roots, materialized_roots)
        )
        alpha = self._route_prior_alpha + float(route_hits)
        beta = self._route_prior_beta + float(
            route_completions - route_completed_hits
        )
        route_probability = alpha / (alpha + beta)
        # The live roots are exchangeable Bernoulli trials under the local
        # Beta posterior.  Keep a 95% beta-binomial support interval for hard
        # semantic auditing, and separately retain its predictive mean/std
        # for expected-cost confidence.  GMM receives neither quantity; both
        # are lowered here into an opaque seconds quote.
        if lifetime_counters_present:
            # Price one next invocation, not an entire predicted lifetime.
            # Every repeated call resolves a continuation; only route exit
            # resolves a termination. Live routes are censored, not exits.
            # In particular, exceeding a completed-route mean is not evidence
            # that a long-running root has no future work.
            repeats = (
                active_route_calls + completed_route_calls - route_hits
            )
            continuation_alpha = self._route_prior_alpha + max(0, repeats)
            continuation_beta = self._route_prior_beta + route_completed_hits
            continuation_total = continuation_alpha + continuation_beta
            reachable_successors = max(0, reachable_roots - active_hit_roots)
            # Roots with an already materialized call belong to that frontier
            # (or the OS backlog), not also to the speculative next frontier.
            next_roots = max(
                0, active_hit_roots - max(active_roots, materialized_roots)
            )
            active_residual_expected = (
                next_roots * continuation_alpha / continuation_total
            )
            continuation_variance = (
                next_roots * continuation_alpha * continuation_beta
                * (continuation_total + next_roots)
                / (continuation_total**2 * (continuation_total + 1.0))
            )
            continuation_radius = 1.96 * math.sqrt(continuation_variance)
            active_residual_lower = max(
                0.0, active_residual_expected - continuation_radius
            )
            active_residual_upper = min(
                float(next_roots), active_residual_expected + continuation_radius
            )
        else:
            active_residual_expected = 0.0
            active_residual_lower = 0.0
            active_residual_upper = 0.0

        reachable_variance = (
            float(reachable_successors)
            * alpha
            * beta
            * (alpha + beta + float(reachable_successors))
            / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
        )
        reachable_expected = float(reachable_successors) * route_probability
        reachable_std = math.sqrt(max(0.0, reachable_variance))
        reachable_lower = max(0.0, reachable_expected - 1.96 * reachable_std)
        reachable_upper = min(
            float(reachable_successors),
            reachable_expected + 1.96 * reachable_std,
        )
        successor_lower = (
            float(materialized_successors)
            + reachable_lower
            + active_residual_lower
        )
        successor_upper = (
            float(materialized_successors)
            + reachable_upper
            + active_residual_upper
        )
        successor_expected = (
            float(materialized_successors)
            + reachable_expected
            + active_residual_expected
        )
        successor_uncertainty = max(
            reachable_std,
            (successor_upper - successor_lower) / 3.92,
        )
        observed = int(
            observed_at_monotonic_ns
            if observed_at_monotonic_ns is not None
            else time.monotonic_ns()
        )
        if lifetime_counters_present:
            speculative_mean = successor_expected - materialized_successors
            probability, probability_std = self._arrival_window.observe(
                observed_ns=observed,
                announced_calls=int(program.get("announced_call_count", 0)),
                waiting_roots=speculative_mean,
            )
            # Binomial thinning with uncertainty in both the eventual root
            # count and the arrival probability. Already materialized calls
            # remain undiscounted. Retain the unthinned upper envelope for
            # safety, while the expectation prices only the current horizon.
            second_moment = probability**2 + probability_std**2
            variance = (
                speculative_mean * max(0.0, probability - second_moment)
                + successor_uncertainty**2 * second_moment
                + speculative_mean**2 * probability_std**2
            )
            successor_expected = materialized_successors + speculative_mean * probability
            successor_uncertainty = math.sqrt(max(0.0, variance))
            successor_lower = float(materialized_successors)
        row = SharedWeightServingObservation(
            budget_bytes=int(self._connector.get_current_budget()),
            arrival_count=int(serving.arrival_count),
            completion_count=int(serving.completion_count),
            pending_count=int(serving.pending_count),
            in_flight_count=int(serving.in_flight_count),
            active_call_count=active_calls,
            active_root_count=active_roots,
            successor_root_mass=PrivateInterval(
                successor_lower, successor_upper
            ),
            successor_root_expected=successor_expected,
            successor_root_uncertainty=successor_uncertainty,
            semantic_epoch=semantic_epoch,
            observed_at_monotonic_ns=observed,
            program_arrival_count=program_arrivals,
            program_completion_count=program_completions,
            completed_program_work_count=completed_program_work,
            successor_is_next_call=lifetime_counters_present,
            batch_count=int(serving.batch_count),
            last_batch_latency_us=int(serving.last_batch_latency_us),
        )
        self._model.observe(row)
        return row

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut:
        self.get_budget_domain()
        return self._model.quote_targets(
            target_budget_bytes,
            cut_monotonic_ns=cut_monotonic_ns,
        )
