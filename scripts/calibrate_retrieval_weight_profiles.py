#!/usr/bin/env python3
"""Build component-private service profiles for split retrieval weights.

The driver knows how to exercise the retrieval deployment, but the resulting
profile does not contain model, index, batch, or request identities.  Each CMM
persists only causal ``completed work / busy time`` windows at byte budgets in
its self-published BudgetDomain.  The ordinary runtime then appends live
windows, so calibration is an initial prior rather than a frozen response
curve.

This process intentionally runs without the execution component.  It visits
only points inside the same explicit elastic-pool cap used by timed runs, so a
CMM-published domain endpoint can never be mistaken for free physical GPU
capacity.  Timed experiments restore the profiles and use the normal
three-way pool constraint and donor-first transaction protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cmm.moci_runtime import MOCIProviderRuntimeAdapter
from cmm.service_rate import estimate_causal_service_rate
from cmm.weight_deployment import create_shared_weight_runtimes
from cmm.transition_profile import BudgetTransitionObservation
from cmm.weight_profile_store import write_transition_profile
from gmm.cli.client import GMMClient
from gmm.types import BudgetDomain


class CalibrationError(RuntimeError):
    pass


def validate_discrete_endpoint_support(
    *,
    domains: Mapping[str, BudgetDomain],
    estimates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    transition_rows: Mapping[str, Sequence[BudgetTransitionObservation]],
    minimum_rate_samples: Mapping[str, int],
    minimum_transition_observations: Mapping[str, int],
) -> Mapping[str, Any]:
    """Fail calibration unless every whole-weight residency is identified.

    A two-point CMM commonly represents CPU and GPU residency, but this
    validation deliberately knows only that the public byte domain is
    discrete.  Both endpoints need a point service-rate estimate, and both
    movement directions need enough strong transition terminals.  Otherwise
    an online target quote would silently fall back to the current
    residency's neutral prior and fail to price the alternative execution
    mode.
    """

    validation: dict[str, Any] = {}
    for component, domain in domains.items():
        if not domain.is_discrete:
            continue
        points = tuple(int(value) for value in domain.discrete_points_bytes)
        required_rate = int(minimum_rate_samples[component])
        component_estimates = estimates.get(component, {})
        missing_service = [
            point
            for point in points
            if int(component_estimates.get(str(point), {}).get("sample_count", 0))
            < required_rate
            or component_estimates.get(str(point), {}).get("expected_rate") is None
        ]
        directions = {
            (source, target): sum(
                1
                for row in transition_rows.get(component, ())
                if int(row.source_budget_bytes) == source
                and int(row.target_budget_bytes) == target
            )
            for source in points
            for target in points
            if source != target
        }
        required_transition = int(minimum_transition_observations[component])
        missing_transitions = [
            [source, target]
            for (source, target), count in sorted(directions.items())
            if count < required_transition
        ]
        validation[component] = {
            "discrete_points_bytes": list(points),
            "minimum_rate_samples": required_rate,
            "service_sample_counts": {
                str(point): int(
                    component_estimates.get(str(point), {}).get("sample_count", 0)
                )
                for point in points
            },
            "minimum_transition_observations": required_transition,
            "transition_observation_counts": {
                f"{source}->{target}": count
                for (source, target), count in sorted(directions.items())
            },
            "complete": not missing_service and not missing_transitions,
        }
        if missing_service or missing_transitions:
            raise CalibrationError(
                "discrete residency calibration is incomplete: "
                f"component={component} missing_service={missing_service} "
                f"missing_transitions={missing_transitions}"
            )
    return validation


def _actual_budget(stats: Mapping[str, Any]) -> int:
    # A symmetric multi-device MOCI connector publishes both a cross-device
    # diagnostic sum and the scalar allocation conserved on every device.
    # Calibration must use the latter, exactly like the online GMM pool.
    return int(
        stats.get(
            "allocation_actual_budget_bytes",
            stats.get("actual_budget_bytes", stats["total_bytes"]),
        )
    )


def _desired_budget(stats: Mapping[str, Any], actual: int) -> int:
    return int(
        stats.get(
            "allocation_desired_budget_bytes",
            stats.get("desired_budget_bytes", actual),
        )
    )


def representative_allocations(
    domains: Mapping[str, BudgetDomain],
    *,
    pool_budget_bytes: int,
) -> tuple[Mapping[str, int], ...]:
    """Generate a small domain-derived design, with no component internals."""

    if len(domains) != 2:
        raise CalibrationError(
            "split retrieval calibration requires exactly two weight CMMs"
        )
    names = tuple(domains)
    first, second = names
    dense = domains[first]
    sparse = domains[second]
    if not dense.is_discrete and sparse.is_discrete:
        first, second = second, first
        dense, sparse = sparse, dense
    if not dense.is_discrete or sparse.is_discrete:
        raise CalibrationError(
            "expected one discrete and one quantized weight BudgetDomain"
        )
    pool = int(pool_budget_bytes)
    dense_min = int(dense.minimum_bytes)
    dense_max = int(dense.maximum_bytes)
    sparse_min = int(sparse.minimum_bytes)
    if pool < dense_min + sparse_min:
        raise CalibrationError("calibration pool cannot satisfy CMM minima")
    if dense_max + sparse_min > pool:
        raise CalibrationError(
            "calibration pool cannot visit the dense resident endpoint"
        )

    def sparse_ceiling(dense_budget: int) -> int:
        limit = min(int(sparse.maximum_bytes), pool - int(dense_budget))
        if limit < sparse_min:
            raise CalibrationError("allocation has no feasible sparse budget")
        quantum = int(sparse.quantum_bytes)
        return sparse_min + ((limit - sparse_min) // quantum) * quantum

    sparse_with_dense = sparse_ceiling(dense_max)
    sparse_without_dense = sparse_ceiling(dense_min)

    def sparse_fraction(ceiling: int, fraction: float) -> int:
        quantum = int(sparse.quantum_bytes)
        raw = sparse_min + round((ceiling - sparse_min) * fraction)
        return min(
            ceiling,
            sparse_min + ((raw - sparse_min) // quantum) * quantum,
        )

    rows = []
    # Measure the dense whole-weight residency endpoints.  Hold the quantized
    # peer at its midpoint so these rows do not depend on a cold extreme.
    sparse_mid = sparse_fraction(sparse_with_dense, 0.5)
    rows.extend(
        (
            {first: dense_min, second: sparse_mid},
            {first: dense_max, second: sparse_mid},
        )
    )
    # Measure the sparse residency curve at three brackets while the dense
    # component is resident.  Duplicate allocations are removed below.
    for fraction in (0.0, 0.5, 1.0):
        rows.append(
            {first: dense_max, second: sparse_fraction(sparse_with_dense, fraction)}
        )
    # The largest sparse point available when the dense peer is offloaded is
    # also reachable by the production allocator and therefore needs direct
    # support rather than one-sided extrapolation.
    rows.append({first: dense_min, second: sparse_without_dense})
    result = []
    seen = set()
    for row in rows:
        key = tuple(sorted((name, int(value)) for name, value in row.items()))
        if key not in seen:
            seen.add(key)
            result.append(dict(row))
    return tuple(result)


def _wait_budget(
    client: GMMClient,
    component: str,
    target: int,
    *,
    timeout_seconds: float,
) -> Mapping[str, Any]:
    deadline = time.monotonic() + float(timeout_seconds)
    last: Mapping[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get_memory_stats(component)
        actual = _actual_budget(last)
        desired = _desired_budget(last, actual)
        used = int(last.get("used_bytes", 0))
        prealloc = int(last.get("prealloc_bytes", 0))
        if actual == target and desired == target and used + prealloc <= target:
            return last
        time.sleep(0.05)
    raise TimeoutError(
        f"budget did not converge: component={component} target={target} last={last}"
    )


def apply_allocation(
    client: GMMClient,
    allocation: Mapping[str, int],
    *,
    timeout_seconds: float,
) -> Mapping[str, BudgetTransitionObservation]:
    """Apply one calibration point in donor-first order.

    The calibration deployment has no execution component and enough physical
    room for both weight maxima.  Shrink-before-grow nevertheless mirrors the
    production transaction invariant and prevents transient overcommit.
    """

    current = {
        component: _actual_budget(client.get_memory_stats(component))
        for component in allocation
    }
    ordered = sorted(
        allocation,
        key=lambda component: (
            0 if int(allocation[component]) < current[component] else 1,
            component,
        ),
    )
    observed = {}
    for component in ordered:
        source = current[component]
        target = int(allocation[component])
        if source == target:
            continue
        started = time.monotonic()
        response = client.set_memory_budget(component, target)
        if response.get("success") is False and response.get("operation_state") != "PENDING":
            raise CalibrationError(f"budget operation failed or is uncertain: {component}: {response}")
        if response.get("effect_receipt_required", False):
            if response.get("operation_state") != "CONVERGED":
                raise CalibrationError(f"native budget effect is not converged: {component}")
            # Use exactly the production MOCI receipt validation before timing
            # any service at this allocation; equal bytes are insufficient.
            MOCIProviderRuntimeAdapter._validated_effect_receipt(component, target, response)
        _wait_budget(
            client,
            component,
            target,
            timeout_seconds=timeout_seconds,
        )
        observed[component] = BudgetTransitionObservation(
            source_budget_bytes=source,
            target_budget_bytes=target,
            elapsed_seconds=time.monotonic() - started,
            finished_monotonic_ns=time.monotonic_ns(),
        )
    return observed


def _post_batch(url: str, queries: Sequence[str], timeout_seconds: float) -> None:
    request = urllib.request.Request(
        url,
        data=json.dumps(
            {
                "queries": list(queries),
                "num": 5,
                "return_score": False,
                "session_id": "cmm-private-calibration",
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=float(timeout_seconds)) as response:
        if int(response.status) != 200:
            raise CalibrationError(f"retrieval probe returned HTTP {response.status}")
        response.read()


def _wait_batch_advance(
    client: GMMClient,
    before: Mapping[str, Mapping[str, Any]],
    *,
    timeout_seconds: float,
) -> Mapping[str, Mapping[str, Any]]:
    deadline = time.monotonic() + float(timeout_seconds)
    latest = {}
    while time.monotonic() < deadline:
        latest = {
            component: client.get_serving_info(component)
            for component in before
        }
        if all(
            int(latest[component].get("batch_count", 0))
            > int(prior.get("batch_count", 0))
            for component, prior in before.items()
        ):
            return latest
        time.sleep(0.02)
    raise TimeoutError(f"component batch counters did not advance: {latest}")


def _parse_batch_sizes(raw: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in raw.split(",") if value.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gmm-socket", required=True)
    parser.add_argument("--component-config", required=True)
    parser.add_argument("--program-demand", required=True)
    parser.add_argument("--profile-state-dir", required=True)
    parser.add_argument(
        "--retrieval-url",
        default="http://127.0.0.1:18033/api/v1/batch_search",
    )
    parser.add_argument("--summary-base", default="http://127.0.0.1:18033")
    parser.add_argument("--embedder-summary-base", help="Override the split embedder endpoint for this owned launch")
    parser.add_argument("--pool-budget-bytes", type=int, required=True)
    parser.add_argument("--batch-sizes", type=_parse_batch_sizes, default=(1, 4, 16))
    parser.add_argument("--samples-per-batch-size", type=int, default=2)
    parser.add_argument("--allocation-passes", type=int, default=2)
    parser.add_argument("--transition-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=3000.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.samples_per_batch_size <= 0 or args.allocation_passes <= 0:
        parser.error("sample and allocation pass counts must be positive")

    client = GMMClient(args.gmm_socket)
    profile_dir = Path(args.profile_state_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    program_demand = Path(args.program_demand)
    transition_rows: dict[str, list[BudgetTransitionObservation]] = defaultdict(list)
    report: dict[str, Any] = {
        "schema_version": "ams.shared-weight-calibration-report.v1",
        "native_component_state_exposed": False,
        "allocations": [],
    }

    with create_shared_weight_runtimes(
        client=client,
        deployment_path=args.component_config,
        program_demand_path=program_demand,
        summary_base_overrides={"vector-index": args.summary_base, **({"embedder": args.embedder_summary_base} if args.embedder_summary_base else {})},
        profile_state_directory=profile_dir,
    ) as runtime_set:
        by_component = {
            runtime.component_instance_id: runtime
            for runtime in runtime_set.runtimes
        }
        domains = {
            component: runtime.get_budget_domain()
            for component, runtime in by_component.items()
        }
        allocations = representative_allocations(
            domains,
            pool_budget_bytes=args.pool_budget_bytes,
        )
        for pass_index, allocation in (
            (pass_index, allocation)
            for pass_index in range(args.allocation_passes)
            for allocation in allocations
        ):
            transitions = apply_allocation(
                client,
                allocation,
                timeout_seconds=args.transition_timeout_seconds,
            )
            for component, row in transitions.items():
                by_component[component].observe_transition(row)
                transition_rows[component].append(row)

            # Establish the pre-request counter cut at this exact budget.
            for runtime in runtime_set.runtimes:
                runtime.sample()
            sample_reports = []
            for batch_size in args.batch_sizes:
                queries = tuple(
                    f"component private service calibration query {index}"
                    for index in range(batch_size)
                )
                for _ in range(args.samples_per_batch_size):
                    before = {
                        component: client.get_serving_info(component)
                        for component in by_component
                    }
                    started = time.monotonic()
                    _post_batch(
                        args.retrieval_url,
                        queries,
                        args.request_timeout_seconds,
                    )
                    latest = _wait_batch_advance(
                        client,
                        before,
                        timeout_seconds=5.0,
                    )
                    for runtime in runtime_set.runtimes:
                        runtime.sample()
                    sample_reports.append(
                        {
                            "batch_size": batch_size,
                            "wall_seconds": time.monotonic() - started,
                            "component_batch_delta": {
                                component: int(latest[component]["batch_count"])
                                - int(before[component].get("batch_count", 0))
                                for component in by_component
                            },
                        }
                    )
            report["allocations"].append(
                {
                    "pass": pass_index,
                    "budgets": dict(allocation),
                    "samples": sample_reports,
                }
            )

        config = json.loads(Path(args.component_config).read_text())
        config_by_component = {
            str(row["component_instance_id"]): dict(row["profile"])
            for row in config["components"]
        }
        estimates = {}
        cut = time.monotonic_ns()
        for component, runtime in by_component.items():
            write_transition_profile(
                profile_dir,
                component_instance_id=component,
                budget_domain=runtime.get_budget_domain(),
                observations=runtime.transition_observations,
            )
            bounds = config_by_component[component]
            estimates[component] = {
                str(budget): {
                    "sample_count": estimate.sample_count,
                    "status": estimate.status,
                    "rate_interval": [estimate.rate.lower, estimate.rate.upper],
                    "expected_rate": estimate.expected_rate,
                    "prediction_uncertainty_rate": (
                        estimate.prediction_uncertainty_rate
                    ),
                }
                for budget, windows in runtime.service_windows.items()
                for estimate in (
                    estimate_causal_service_rate(
                        windows,
                        cut_monotonic_ns=cut,
                        physical_rate_lower=float(bounds["physical_rate_lower"]),
                        physical_rate_upper=float(bounds["physical_rate_upper"]),
                        minimum_samples=int(bounds.get("minimum_rate_samples", 4)),
                        maximum_recent_samples=int(
                            bounds.get("maximum_recent_samples", 32)
                        ),
                    ),
                )
            }
        report["service_estimates"] = estimates
        report["discrete_endpoint_validation"] = validate_discrete_endpoint_support(
            domains=domains,
            estimates=estimates,
            transition_rows=transition_rows,
            minimum_rate_samples={
                component: int(
                    config_by_component[component].get("minimum_rate_samples", 4)
                )
                for component in domains
            },
            minimum_transition_observations={
                component: int(
                    config_by_component[component].get(
                        "minimum_transition_observations", 2
                    )
                )
                for component in domains
            },
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
