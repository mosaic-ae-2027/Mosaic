from dataclasses import replace

from cmm.quote import OURS_FULL, OURS_OS, PrivateInterval
import pytest
from cmm.recovery_quote import lower_component_recovery_risk_quote
from cmm.service_rate import CompletedWorkWindow
from cmm.weight_provider import (
    SharedWeightRuntimeModel,
    SharedWeightServingObservation,
    SharedWeightTargetProfile,
)
from gmm.types import BudgetDomain


def _profile(_observation, target):
    return SharedWeightTargetProfile(
        readiness_delay_seconds=(
            PrivateInterval(2.0, 2.0)
            if target == 0
            else PrivateInterval(0.0, 0.0)
        ),
        transition_seconds=PrivateInterval(0.0, 1.0),
    )


def _observation(
    second,
    *,
    budget,
    arrivals,
    completions,
    pending,
    in_flight,
    program_completions=0,
    batch_count=0,
    last_batch_latency_us=0,
):
    return SharedWeightServingObservation(
        budget_bytes=budget,
        arrival_count=arrivals,
        completion_count=completions,
        pending_count=pending,
        in_flight_count=in_flight,
        active_call_count=in_flight,
        active_root_count=in_flight,
        successor_root_mass=PrivateInterval(3.0, 3.0),
        semantic_epoch=7,
        observed_at_monotonic_ns=second * 1_000_000_000,
        program_arrival_count=max(program_completions, 0),
        program_completion_count=program_completions,
        batch_count=batch_count,
        last_batch_latency_us=last_batch_latency_us,
    )


def test_runtime_weight_provider_learns_only_observed_budget_rates() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(
            minimum_bytes=0,
            maximum_bytes=100,
            discrete_points_bytes=(0, 100),
        ),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=2,
    )
    rows = (
        _observation(1, budget=0, arrivals=20, completions=0, pending=10, in_flight=2),
        _observation(2, budget=0, arrivals=20, completions=1, pending=9, in_flight=2),
        _observation(3, budget=0, arrivals=20, completions=2, pending=8, in_flight=2),
        _observation(4, budget=100, arrivals=20, completions=2, pending=8, in_flight=2),
        _observation(5, budget=100, arrivals=20, completions=6, pending=4, in_flight=2),
        _observation(6, budget=100, arrivals=20, completions=10, pending=2, in_flight=2),
    )
    for row in rows:
        model.observe(row)

    cut = model.quote_targets((0, 100), cut_monotonic_ns=7_000_000_000)
    offloaded = cut.certificate(0)
    resident = cut.certificate(100)

    assert offloaded.service_quote.available
    assert resident.service_quote.available
    assert resident.service_quote.mean_seconds < offloaded.service_quote.mean_seconds
    assert cut.source_budget_bytes == 100
    assert cut.budget_domain.discrete_points_bytes == (0, 100)


def test_weight_ams_signal_changes_only_the_full_recovery_term() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(1, budget=100, arrivals=5, completions=0, pending=3, in_flight=2)
    )
    model.observe(
        _observation(2, budget=100, arrivals=5, completions=2, pending=1, in_flight=2)
    )
    certificate = model.quote_targets(
        (0, 100), cut_monotonic_ns=3_000_000_000
    ).certificate(0)

    os_quote = lower_component_recovery_risk_quote(
        certificate.preview, (), arm=OURS_OS
    )
    full_quote = lower_component_recovery_risk_quote(
        certificate.preview, (), arm=OURS_FULL
    )
    assert os_quote.mean_seconds == 0.0
    assert full_quote.mean_seconds >= 6.0
    public = certificate.service_quote.to_mapping()
    assert "active_call_count" not in public
    assert public["native_request_bounds_exposed"] is False


def test_next_call_frontier_keeps_os_quotes_and_transition_costs_unchanged() -> None:
    cuts = []
    for next_call in (False, True):
        model = SharedWeightRuntimeModel(
            component_instance_id="weight-cmm",
            budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
            target_profile=_profile,
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            minimum_rate_samples=1,
        )
        for second in (1, 2):
            model.observe(replace(
                _observation(second, budget=100, arrivals=12,
                             completions=second, pending=8, in_flight=2,
                             program_completions=1),
                completed_program_work_count=10,
                successor_is_next_call=next_call,
            ))
        cuts.append(model.quote_targets((0, 100), cut_monotonic_ns=3_000_000_000))
    for target in (0, 100):
        before, after = (cut.certificate(target) for cut in cuts)
        assert before.service_quote == after.service_quote
        assert lower_component_recovery_risk_quote(
            before.preview, (), arm=OURS_OS
        ) == lower_component_recovery_risk_quote(after.preview, (), arm=OURS_OS)
    # The new quote prices the next call, not ten calls per entire lifetime.
    assert lower_component_recovery_risk_quote(
        cuts[1].certificate(0).preview, (), arm=OURS_FULL
    ).mean_seconds < lower_component_recovery_risk_quote(
        cuts[0].certificate(0).preview, (), arm=OURS_FULL
    ).mean_seconds


def test_weight_expected_recovery_uses_point_prior_not_safety_midpoint() -> None:
    def profiled(_observation, target):
        return SharedWeightTargetProfile(
            readiness_delay_seconds=(
                PrivateInterval(0.0, 2.5)
                if target == 0
                else PrivateInterval(0.0, 0.0)
            ),
            transition_seconds=PrivateInterval(0.0, 0.25),
            expected_readiness_delay_seconds=0.058 if target == 0 else 0.0,
            readiness_uncertainty_seconds=0.015 if target == 0 else 0.0,
        )

    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=profiled,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=4,
    )
    model.observe(
        _observation(1, budget=0, arrivals=0, completions=0, pending=0, in_flight=0)
    )
    certificate = model.quote_targets(
        (0,), cut_monotonic_ns=2_000_000_000
    ).certificate(0)
    full = lower_component_recovery_risk_quote(
        certificate.preview, (), arm=OURS_FULL
    )

    # Three roots pay both the readiness prior and the fastest admissible
    # absolute service time while the target rate is unobserved.
    assert full.mean_seconds == pytest.approx(3 * (0.058 + 0.1))
    assert full.uncertainty_seconds > 3**0.5 * 0.015
    assert full.safety_upper_seconds == pytest.approx(3 * (2.5 + 10.0))


def test_unobserved_target_keeps_absolute_service_uncertainty_while_warming() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=4,
    )
    model.observe(
        _observation(1, budget=0, arrivals=0, completions=0, pending=0, in_flight=0)
    )
    resident = model.quote_targets(
        (100,), cut_monotonic_ns=2_000_000_000
    ).certificate(100)
    full = lower_component_recovery_risk_quote(
        resident.preview, (), arm=OURS_FULL
    )
    assert full.mean_seconds > 0.0
    assert full.uncertainty_seconds > 0.0


def test_unprofiled_shrink_carries_epistemic_uncertainty() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=4,
    )
    model.observe(
        _observation(
            1, budget=100, arrivals=0, completions=0, pending=0, in_flight=0
        )
    )

    shrunk = model.quote_targets(
        (0, 100), cut_monotonic_ns=2_000_000_000
    ).certificate(0)
    full = lower_component_recovery_risk_quote(
        shrunk.preview, (), arm=OURS_FULL
    )

    # No causal point support means no invented target-specific slowdown.  The
    # fastest physical service time is nevertheless unavoidable; the broad
    # uncertainty authorizes only a bounded online identification move.
    assert full.mean_seconds == pytest.approx(0.3)
    assert full.uncertainty_seconds > 0.0
    assert full.safety_upper_seconds >= full.uncertainty_seconds


def test_no_runtime_support_does_not_invent_budget_service_slowdown() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.01,
        physical_rate_upper=1000.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=4,
    )
    model.observe(
        _observation(
            1, budget=0, arrivals=0, completions=0, pending=0, in_flight=0
        )
    )
    model.observe(
        _observation(
            2, budget=0, arrivals=0, completions=0, pending=0, in_flight=0
        )
    )
    offloaded = model.quote_targets(
        (0,), cut_monotonic_ns=3_000_000_000
    ).certificate(0)
    full = lower_component_recovery_risk_quote(
        offloaded.preview, (), arm=OURS_FULL
    )
    # Three successor roots times the explicit two-second readiness prior.
    # The unobserved physical rate extrema do not invent a point slowdown,
    # but they remain epistemic uncertainty around future service time.
    assert full.mean_seconds == pytest.approx(6.003)
    assert full.uncertainty_seconds > 0.0


def test_one_sided_runtime_support_does_not_invent_reference_slowdown() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, quantum_bytes=50),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(1, budget=50, arrivals=5, completions=0, pending=5, in_flight=0)
    )
    model.observe(
        _observation(2, budget=50, arrivals=5, completions=2, pending=3, in_flight=0)
    )

    current = model.quote_targets(
        (50,), cut_monotonic_ns=3_000_000_000
    ).certificate(50)
    full = lower_component_recovery_risk_quote(
        current.preview, (), arm=OURS_FULL
    )

    assert full.mean_seconds == pytest.approx(1.5)
    assert full.uncertainty_seconds == pytest.approx(0.0)


def test_absolute_successor_service_cost_preserves_candidate_difference() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 200, quantum_bytes=50),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    for row in (
        _observation(1, budget=50, arrivals=10, completions=0, pending=10, in_flight=0),
        _observation(2, budget=50, arrivals=10, completions=1, pending=9, in_flight=0),
        _observation(3, budget=100, arrivals=10, completions=1, pending=9, in_flight=0),
        _observation(4, budget=100, arrivals=10, completions=5, pending=5, in_flight=0),
    ):
        model.observe(row)

    cut = model.quote_targets((50, 100), cut_monotonic_ns=5_000_000_000)
    slower = lower_component_recovery_risk_quote(
        cut.certificate(50).preview, (), arm=OURS_FULL
    )
    reference = lower_component_recovery_risk_quote(
        cut.certificate(100).preview, (), arm=OURS_FULL
    )

    # Three expected successor calls, with observed point rates 1 and 4 work/s.
    # Absolute costs are 3 * 1/1 and 3 * 1/4 seconds.  Their difference is the
    # same 2.25 seconds within this cut, while retaining the larger target's
    # positive value allows a later receding-horizon restore decision.
    assert slower.mean_seconds == pytest.approx(3.0)
    assert reference.mean_seconds == pytest.approx(0.75)
    assert slower.mean_seconds - reference.mean_seconds == pytest.approx(2.25)


def test_runtime_feedback_can_value_restore_after_weight_shrink() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, quantum_bytes=50),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    for row in (
        _observation(1, budget=100, arrivals=10, completions=0, pending=10, in_flight=0),
        _observation(2, budget=100, arrivals=10, completions=4, pending=6, in_flight=0),
        _observation(3, budget=50, arrivals=10, completions=4, pending=6, in_flight=0),
        _observation(4, budget=50, arrivals=10, completions=5, pending=5, in_flight=0),
    ):
        model.observe(row)

    cut = model.quote_targets((50, 100), cut_monotonic_ns=5_000_000_000)
    incumbent = lower_component_recovery_risk_quote(
        cut.certificate(50).preview, (), arm=OURS_FULL
    )
    restored = lower_component_recovery_risk_quote(
        cut.certificate(100).preview, (), arm=OURS_FULL
    )

    # The current 50-byte residency serves at 1 work/s; the previously
    # observed 100-byte residency serves at 4 work/s.  A receding controller
    # must therefore retain a positive 2.25-second PL benefit for restoring,
    # rather than resetting both candidates to zero after the shrink.
    assert incumbent.mean_seconds == pytest.approx(3.0)
    assert restored.mean_seconds == pytest.approx(0.75)
    assert incumbent.mean_seconds - restored.mean_seconds == pytest.approx(2.25)


def test_successor_service_rate_is_conditioned_on_private_work_mass() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=100.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=2,
    )
    # At each budget, batch-1 runs at 1 work/s while batch-16 runs at
    # 16 work/s (low budget) or 32 work/s (high budget).  The AMS successor
    # mass is 16, so the CMM must compare the latter operating points rather
    # than mix batch-size variation into a global mean.
    model.restore_service_windows(
        {
            0: (
                CompletedWorkWindow(1_000_000_000, 2_000_000_000, 1.0),
                CompletedWorkWindow(2_000_000_000, 3_000_000_000, 1.0),
                CompletedWorkWindow(3_000_000_000, 4_000_000_000, 16.0),
                CompletedWorkWindow(4_000_000_000, 5_000_000_000, 16.0),
            ),
            100: (
                CompletedWorkWindow(1_000_000_000, 2_000_000_000, 1.0),
                CompletedWorkWindow(2_000_000_000, 3_000_000_000, 1.0),
                CompletedWorkWindow(3_000_000_000, 3_500_000_000, 16.0),
                CompletedWorkWindow(4_000_000_000, 4_500_000_000, 16.0),
            ),
        }
    )
    model.observe(
        SharedWeightServingObservation(
            budget_bytes=100,
            arrival_count=0,
            completion_count=0,
            pending_count=0,
            in_flight_count=0,
            active_call_count=0,
            active_root_count=0,
            successor_root_mass=PrivateInterval(16.0, 16.0),
            semantic_epoch=7,
            observed_at_monotonic_ns=10_000_000_000,
        )
    )

    cut = model.quote_targets(
        (0, 100), cut_monotonic_ns=11_000_000_000
    )
    slower = lower_component_recovery_risk_quote(
        cut.certificate(0).preview, (), arm=OURS_FULL
    )

    assert slower.mean_seconds == pytest.approx(1.0)
    assert slower.uncertainty_seconds == pytest.approx(0.0)


def test_rate_support_uses_common_batch_scale_across_budgets() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, quantum_bytes=25),
        target_profile=lambda _observation, _target: SharedWeightTargetProfile(
            readiness_delay_seconds=PrivateInterval(0.0, 0.0),
            transition_seconds=PrivateInterval(0.0, 0.0),
        ),
        physical_rate_lower=0.1,
        physical_rate_upper=200.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    # Offline calibration observed batch-1 (10/s -> 30/s) and batch-16
    # (16/s -> 160/s) at endpoints 0 and 100, while an online intermediate
    # point 50 has only observed batch-1 (15/s). Under high successor demand,
    # conditioning all budgets on the common observed batch scale prevents
    # batch-16 at 0 (16/s) from looking faster than batch-1 at 50 (15/s).
    model.restore_service_windows(
        {
            0: (
                CompletedWorkWindow(1_000_000_000, 1_100_000_000, 1.0),
                CompletedWorkWindow(2_000_000_000, 3_000_000_000, 16.0),
            ),
            50: (
                CompletedWorkWindow(4_000_000_000, 4_066_666_667, 1.0),
            ),
            100: (
                CompletedWorkWindow(5_000_000_000, 5_033_333_333, 1.0),
                CompletedWorkWindow(6_000_000_000, 6_100_000_000, 16.0),
            ),
        }
    )
    model.observe(
        SharedWeightServingObservation(
            budget_bytes=50,
            arrival_count=0,
            completion_count=0,
            pending_count=0,
            in_flight_count=0,
            active_call_count=0,
            active_root_count=0,
            successor_root_mass=PrivateInterval(16.0, 16.0),
            semantic_epoch=7,
            observed_at_monotonic_ns=10_000_000_000,
        )
    )
    cut = model.quote_targets((0, 25, 50, 100), cut_monotonic_ns=11_000_000_000)
    q0 = lower_component_recovery_risk_quote(cut.certificate(0).preview, (), arm=OURS_FULL)
    q25 = lower_component_recovery_risk_quote(cut.certificate(25).preview, (), arm=OURS_FULL)
    q50 = lower_component_recovery_risk_quote(cut.certificate(50).preview, (), arm=OURS_FULL)
    q100 = lower_component_recovery_risk_quote(cut.certificate(100).preview, (), arm=OURS_FULL)
    assert q0.mean_seconds > q25.mean_seconds > q50.mean_seconds > q100.mean_seconds


def test_zero_completion_with_backlog_remains_stall_evidence() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(1, budget=0, arrivals=3, completions=0, pending=3, in_flight=0)
    )
    model.observe(
        _observation(2, budget=0, arrivals=3, completions=0, pending=3, in_flight=0)
    )

    assert len(model._windows[0]) == 1
    assert model._windows[0][0].completed_work_units == 0.0


def test_sparse_single_batch_latency_is_causal_capacity_support() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=100.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(
            1,
            budget=0,
            arrivals=0,
            completions=0,
            pending=0,
            in_flight=0,
            batch_count=0,
        )
    )
    model.observe(
        _observation(
            2,
            budget=0,
            arrivals=4,
            completions=4,
            pending=0,
            in_flight=0,
            batch_count=1,
            last_batch_latency_us=100_000,
        )
    )

    windows = model.service_windows[0]
    assert len(windows) == 1
    assert windows[0].completed_work_units == 4.0
    assert (
        windows[0].finished_at_monotonic_ns
        - windows[0].started_at_monotonic_ns
    ) / 1_000_000_000 == pytest.approx(0.1)


def test_sparse_multiple_batches_do_not_reuse_only_the_last_latency() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=100.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(
            1, budget=0, arrivals=0, completions=0, pending=0,
            in_flight=0, batch_count=0,
        )
    )
    model.observe(
        _observation(
            2, budget=0, arrivals=4, completions=4, pending=0,
            in_flight=0, batch_count=2, last_batch_latency_us=100_000,
        )
    )

    assert 0 not in model.service_windows


@pytest.mark.parametrize("batches,expected_windows", [(1, 1), (2, 0)])
def test_refilled_queue_is_not_evidence_of_continuous_service(batches, expected_windows):
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=100.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    # Both cuts have one pending item, but the original backlog could drain
    # between them. Polling would incorrectly report 4 / 3 work per second.
    model.observe(_observation(
        1, budget=0, arrivals=1, completions=0, pending=1, in_flight=0,
    ))
    model.observe(_observation(
        4, budget=0, arrivals=5, completions=4, pending=1, in_flight=0,
        batch_count=batches, last_batch_latency_us=100_000,
    ))
    windows = model.service_windows.get(0, ())
    assert len(windows) == expected_windows
    if windows:
        assert windows[0].rate == pytest.approx(40.0)


def test_shared_readiness_is_charged_once_per_root_not_per_local_invocation() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=1.0,
        physical_rate_upper=1.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    for row in (
        _observation(1, budget=100, arrivals=0, completions=0, pending=0, in_flight=0),
        _observation(
            2, budget=100, arrivals=3, completions=3, pending=0, in_flight=0,
            program_completions=1,
        ),
        _observation(
            3, budget=100, arrivals=6, completions=6, pending=0, in_flight=0,
            program_completions=2,
        ),
    ):
        model.observe(row)
    offloaded = model.quote_targets(
        (0,), cut_monotonic_ns=4_000_000_000
    ).certificate(0)
    full = lower_component_recovery_risk_quote(
        offloaded.preview, (), arm=OURS_FULL
    )
    # The helper carries three successor roots.  Although the CMM learned
    # three local invocations per completed program root, one shared onload
    # barrier delays each root once (6 seconds), while absolute service work
    # is correctly charged for all nine invocations (9 seconds).
    assert full.mean_seconds == 15.0


def test_root_work_multiplicity_is_not_reweighted_by_idle_polling() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=1.0,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    model.observe(
        _observation(1, budget=100, arrivals=0, completions=0, pending=0, in_flight=0)
    )
    model.observe(
        _observation(
            2, budget=100, arrivals=2, completions=2, pending=0,
            in_flight=0, program_completions=1,
        )
    )
    for second in (3, 4, 5):
        model.observe(
            _observation(
                second, budget=100, arrivals=2, completions=2, pending=0,
                in_flight=0, program_completions=1,
            )
        )

    assert model._root_work_multiplicity == [2.0]


def test_physical_epoch_is_stable_across_identical_observation_cuts() -> None:
    model = SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=BudgetDomain(0, 100, discrete_points_bytes=(0, 100)),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )
    first = _observation(
        1, budget=100, arrivals=0, completions=0, pending=0, in_flight=0
    )
    model.observe(first)
    epoch_a = model.quote_targets(
        (0,), cut_monotonic_ns=1_500_000_000
    ).physical_epoch
    model.observe(
        _observation(
            2, budget=100, arrivals=0, completions=0, pending=0, in_flight=0
        )
    )
    epoch_b = model.quote_targets(
        (0,), cut_monotonic_ns=2_500_000_000
    ).physical_epoch
    assert epoch_a == epoch_b
