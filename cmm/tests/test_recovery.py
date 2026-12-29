import pytest

from cmm.recovery import (
    UNIVERSAL_HORIZON_ABOVE_RANGE,
    LiveRecoveryGroup,
    ObjectiveCostInterval,
    RecoveryTimeEnvelope,
    RuntimeRecoveryDebtError,
    compile_candidate_recovery_debt,
)


class QuadraticOSObjective:
    def __init__(self):
        self.calls = []

    def price_blocked_root_seconds(
        self,
        *,
        candidate_id,
        component_id,
        lower_blocked_root_seconds,
        upper_blocked_root_seconds,
    ):
        self.calls.append(
            (
                candidate_id,
                component_id,
                lower_blocked_root_seconds,
                upper_blocked_root_seconds,
            )
        )
        return ObjectiveCostInterval(
            component_id=component_id,
            candidate_id=candidate_id,
            objective_state_digest=f"state-{component_id}",
            lower=lower_blocked_root_seconds**2,
            upper=upper_blocked_root_seconds**2,
        )


def _envelope(component="llm", recovery_class="HOST_ELIGIBLE"):
    return RecoveryTimeEnvelope(
        component_id=component,
        recovery_class=recovery_class,
        extent_unit="TOKENS",
        calibration_digest=f"calibration-{component}-{recovery_class}",
        minimum_extent=1,
        maximum_extent=20,
        fixed_lower_seconds=0.0,
        fixed_upper_seconds=0.0,
        per_extent_lower_seconds=0.1,
        per_extent_upper_seconds=0.2,
    )


def test_groups_are_aggregated_before_nonlinear_os_stall_pricing():
    oracle = QuadraticOSObjective()
    envelope = _envelope()
    result = compile_candidate_recovery_debt(
        candidate_id="childward",
        groups=(
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="group-1",
                recovery_class="HOST_ELIGIBLE",
                extent_value=10,
                extent_unit="TOKENS",
                owner_weight=1.0,
            ),
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="group-2",
                recovery_class="HOST_ELIGIBLE",
                extent_value=5,
                extent_unit="TOKENS",
                owner_weight=2.0,
            ),
        ),
        recovery_envelopes={envelope.key: envelope},
        os_stall_objective=oracle,
    )

    assert oracle.calls == [("childward", "llm", 2.0, 4.0)]
    assert result.status == "COMPLETE"
    assert (result.debt_lower, result.debt_upper) == (4.0, 16.0)
    assert result.components[0].state_group_digests == ("group-1", "group-2")
    assert result.to_mapping()[
        "component_stall_priced_after_group_aggregation"
    ] is True


def test_shared_group_recovers_once_but_delays_all_live_owner_weight():
    oracle = QuadraticOSObjective()
    envelope = _envelope()
    result = compile_candidate_recovery_debt(
        candidate_id="shrink",
        groups=(
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="shared-group",
                recovery_class="HOST_ELIGIBLE",
                extent_value=10,
                extent_unit="TOKENS",
                owner_weight=3.0,
            ),
        ),
        recovery_envelopes={envelope.key: envelope},
        os_stall_objective=oracle,
    )

    group = result.groups[0]
    assert (group.recovery_seconds_lower, group.recovery_seconds_upper) == (
        1.0,
        2.0,
    )
    assert (
        group.blocked_root_seconds_lower,
        group.blocked_root_seconds_upper,
    ) == (3.0, 6.0)
    assert oracle.calls == [("shrink", "llm", 3.0, 6.0)]


def test_missing_calibration_keeps_known_lower_debt_and_unbounds_upper():
    oracle = QuadraticOSObjective()
    host = _envelope()
    result = compile_candidate_recovery_debt(
        candidate_id="shrink",
        groups=(
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="known",
                recovery_class="HOST_ELIGIBLE",
                extent_value=10,
                extent_unit="TOKENS",
                owner_weight=1.0,
            ),
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="unknown",
                recovery_class="DISCARD_ONLY",
                extent_value=10,
                extent_unit="TOKENS",
                owner_weight=1.0,
            ),
        ),
        recovery_envelopes={host.key: host},
        os_stall_objective=oracle,
    )

    assert result.status == "CALIBRATION_MISSING"
    assert result.debt_lower == 1.0
    assert result.debt_upper is None
    assert result.missing_calibration_keys == (
        "llm:DISCARD_ONLY@10:TOKENS",
    )
    assert [item.state_group_digest for item in result.groups] == ["known"]


def test_no_displaced_live_state_is_exactly_zero_without_oracle_call():
    oracle = QuadraticOSObjective()
    result = compile_candidate_recovery_debt(
        candidate_id="control",
        groups=(),
        recovery_envelopes={},
        os_stall_objective=oracle,
    )

    assert result.status == "COMPLETE"
    assert (result.debt_lower, result.debt_upper) == (0, 0)
    assert oracle.calls == []


def test_out_of_range_envelope_is_missing_instead_of_extrapolated():
    oracle = QuadraticOSObjective()
    envelope = _envelope()
    result = compile_candidate_recovery_debt(
        candidate_id="shrink",
        groups=(
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="outside",
                recovery_class="HOST_ELIGIBLE",
                extent_value=21,
                extent_unit="TOKENS",
                owner_weight=1.0,
            ),
        ),
        recovery_envelopes={envelope.key: envelope},
        os_stall_objective=oracle,
    )

    assert result.status == "CALIBRATION_MISSING"
    assert result.debt_lower == 0.0
    assert result.debt_upper is None
    assert result.missing_calibration_keys == (
        "llm:HOST_ELIGIBLE@21:TOKENS",
    )
    assert oracle.calls == []


def test_declared_monotonicity_extends_upper_bound_only_toward_smaller_extent():
    envelope = RecoveryTimeEnvelope(
        component_id="llm",
        recovery_class="HOST_ELIGIBLE",
        extent_unit="TOKENS",
        calibration_digest="monotone-envelope",
        minimum_extent=411,
        maximum_extent=2787,
        fixed_lower_seconds=0.01,
        fixed_upper_seconds=0.02,
        per_extent_lower_seconds=0.0001,
        per_extent_upper_seconds=0.0002,
        below_minimum_policy=(
            "MONOTONE_UPPER_CLAMP_TO_MINIMUM_ZERO_LOWER"
        ),
        calibration_horizon_seconds=2.0,
        above_maximum_policy="FINITE_HORIZON_UNIVERSAL_BOUNDS",
    )

    assert envelope.covers(204) is True
    assert envelope.recovery_seconds(204) == pytest.approx(
        (0.0, 0.02 + 411 * 0.0002)
    )
    assert envelope.covers(2788) is True
    assert envelope.support_kind(2788) == UNIVERSAL_HORIZON_ABOVE_RANGE
    # This is the universal bound on E[min(R, H)], not an extrapolation of
    # the narrower affine interval at maximum_extent.
    assert envelope.recovery_seconds(2788) == (0.0, 2.0)


def test_above_range_universal_bound_remains_auditable_in_candidate_debt():
    oracle = QuadraticOSObjective()
    envelope = RecoveryTimeEnvelope(
        component_id="llm",
        recovery_class="HOST_ELIGIBLE",
        extent_unit="TOKENS",
        calibration_digest="finite-horizon-envelope",
        minimum_extent=10,
        maximum_extent=20,
        fixed_lower_seconds=0.01,
        fixed_upper_seconds=0.02,
        per_extent_lower_seconds=0.0,
        per_extent_upper_seconds=0.0,
        calibration_horizon_seconds=2.0,
        above_maximum_policy="FINITE_HORIZON_UNIVERSAL_BOUNDS",
    )
    result = compile_candidate_recovery_debt(
        candidate_id="shrink",
        groups=(
            LiveRecoveryGroup(
                component_id="llm",
                state_group_digest="above-range",
                recovery_class="HOST_ELIGIBLE",
                extent_value=21,
                extent_unit="TOKENS",
                owner_weight=1.0,
            ),
        ),
        recovery_envelopes={envelope.key: envelope},
        os_stall_objective=oracle,
    )

    assert result.status == "COMPLETE_WITH_UNIVERSAL_HORIZON_BOUND"
    assert result.debt_upper == 4.0
    assert result.uses_universal_horizon_bound is True
    assert result.groups[0].support_kind == UNIVERSAL_HORIZON_ABOVE_RANGE


def test_duplicate_physical_group_or_mismatched_envelope_fails_closed():
    oracle = QuadraticOSObjective()
    group = LiveRecoveryGroup(
        component_id="llm",
        state_group_digest="same",
        recovery_class="HOST_ELIGIBLE",
        extent_value=10,
        extent_unit="TOKENS",
        owner_weight=1.0,
    )
    envelope = _envelope()
    with pytest.raises(RuntimeRecoveryDebtError, match="deduplicated"):
        compile_candidate_recovery_debt(
            candidate_id="shrink",
            groups=(group, group),
            recovery_envelopes={envelope.key: envelope},
            os_stall_objective=oracle,
        )
    with pytest.raises(RuntimeRecoveryDebtError, match="key mismatch"):
        compile_candidate_recovery_debt(
            candidate_id="shrink",
            groups=(group,),
            recovery_envelopes={
                ("other", "HOST_ELIGIBLE", "TOKENS"): envelope
            },
            os_stall_objective=oracle,
        )


def test_byte_extent_uses_the_same_root_delay_and_os_pricing_path():
    oracle = QuadraticOSObjective()
    envelope = RecoveryTimeEnvelope(
        component_id="faiss",
        recovery_class="IVF_CLUSTER_CPU_TO_GPU",
        extent_unit="BYTES",
        calibration_digest="faiss-bytes",
        minimum_extent=1024,
        maximum_extent=2048,
        fixed_lower_seconds=0.0,
        fixed_upper_seconds=0.01,
        per_extent_lower_seconds=0.0,
        per_extent_upper_seconds=0.0,
    )
    result = compile_candidate_recovery_debt(
        candidate_id="faiss-grow-later",
        groups=(
            LiveRecoveryGroup(
                component_id="faiss",
                state_group_digest="ivf-cluster",
                recovery_class="IVF_CLUSTER_CPU_TO_GPU",
                extent_value=1024,
                extent_unit="BYTES",
                owner_weight=3.0,
            ),
        ),
        recovery_envelopes={envelope.key: envelope},
        os_stall_objective=oracle,
    )
    assert result.status == "COMPLETE"
    assert result.groups[0].to_mapping()["extent"] == {
        "value": 1024,
        "unit": "BYTES",
    }
    assert result.debt_upper == pytest.approx(0.03**2)
