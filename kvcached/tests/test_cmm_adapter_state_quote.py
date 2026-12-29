import hashlib

import pytest

from gmm.online.contracts import (
    UNKNOWN,
)
from ams import SemanticResidencyIntent, make_opaque_scope_digest
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    PrivateInterval,
    lower_component_budget_quote,
)
from kvcached.cmm_adapter.state_quote import (
    AnonymousScopeReuseEvidence,
    build_kvcached_private_preview,
    close_discard_only_recovery_envelopes,
)
from cmm.recovery import RecoveryTimeEnvelope


COMPONENT = "opencode-parent"
SCOPE = "backend-session-a"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _raw_preview(scopes=(SCOPE,)):
    return {
        "source_state_digest": "physical-epoch-11",
        "target_budget_bytes": 40,
        "status": "EXACT_EVICTABLE_ONLY",
        "public_phys": {
            "affected_group_count": 1,
            "host_backup_may_reduce_recovery_debt": False,
        },
        "private_groups": [
            {
                "state_group_digest": _digest("group-a"),
                "physically_unique_tokens": 100,
                "resource_scope_ids": list(scopes),
            }
        ],
    }


def _envelope():
    item = RecoveryTimeEnvelope(
        component_id=COMPONENT,
        recovery_class="DISCARD_ONLY",
        extent_unit="TOKENS",
        calibration_digest=_digest("calibration"),
        minimum_extent=1,
        maximum_extent=1_000,
        fixed_lower_seconds=0.1,
        fixed_upper_seconds=0.2,
        per_extent_lower_seconds=0.001,
        per_extent_upper_seconds=0.002,
    )
    return {item.key: item}


def _build(*, envelopes=None, scopes=(SCOPE,)):
    return build_kvcached_private_preview(
        component_instance_id=COMPONENT,
        source_budget_bytes=60,
        raw_recovery_preview=_raw_preview(scopes),
        service_work=PrivateInterval(2.0, 2.0),
        service_rate=PrivateInterval(1.0, 1.0),
        service_horizon_seconds=10.0,
        transition_seconds=PrivateInterval(0.0, 0.0),
        recovery_envelopes=_envelope() if envelopes is None else envelopes,
        anonymous_reuse_evidence=(
            AnonymousScopeReuseEvidence(
                resource_scope_id=SCOPE,
                owner_weight=PrivateInterval(0.1, 0.2),
                finished_at_monotonic_ns=900,
            ),
        ),
        confidence=0.9,
        semantic_epoch=4,
        cut_monotonic_ns=1_000,
        latest_service_observation_finished_monotonic_ns=800,
    )


def _intent(lifecycle="SUSPENDED"):
    return SemanticResidencyIntent(
        component_instance_id=COMPONENT,
        opaque_scope_digest=make_opaque_scope_digest(COMPONENT, SCOPE),
        lifecycle=lifecycle,
        return_class="MUST",
        frontier_relation="BLOCKS_FRONTIER",
        root_weight=1.0,
        semantic_epoch=4,
        confidence=1.0,
    )


def test_kvcached_native_preview_lowers_behind_closed_quote() -> None:
    preview = _build()
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(
        preview, (_intent(),), arm=OURS_FULL
    ).quote

    assert os_quote.service_debt == full_quote.service_debt
    assert os_quote.transition_cost == full_quote.transition_cost
    assert (os_quote.recovery_debt.lower, os_quote.recovery_debt.upper) == (
        pytest.approx(0.02),
        pytest.approx(0.08),
    )
    assert (full_quote.recovery_debt.lower, full_quote.recovery_debt.upper) == (
        pytest.approx(0.2),
        pytest.approx(0.4),
    )
    public_text = str(full_quote.to_mapping()).lower()
    assert "tokens" not in public_text
    assert SCOPE not in public_text


def test_kvcached_completed_scope_can_be_released_only_in_full_arm() -> None:
    preview = _build()
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(
        preview, (_intent(lifecycle="COMPLETED"),), arm=OURS_FULL
    ).quote

    assert os_quote.recovery_debt.upper > 0.0
    assert full_quote.recovery_debt.upper == 0.0


def test_missing_recovery_calibration_makes_candidate_nonadmitted() -> None:
    preview = _build(envelopes={})
    quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote

    assert quote.feasibility == UNKNOWN


def test_advisory_safe_budget_has_no_fabricated_exact_recovery_effects() -> None:
    raw = {
        "source_state_digest": "physical-epoch-11",
        "target_budget_bytes": 40,
        "status": "ADMISSION_SAFE_BOUND",
        "public_phys": {
            "affected_group_count": 0,
            "complete_scan": False,
            "exact_action_preview_required": True,
        },
        "private_groups": [],
    }
    preview = build_kvcached_private_preview(
        component_instance_id=COMPONENT,
        source_budget_bytes=60,
        raw_recovery_preview=raw,
        service_work=PrivateInterval(2.0, 2.0),
        service_rate=PrivateInterval(1.0, 1.0),
        service_horizon_seconds=10.0,
        transition_seconds=PrivateInterval(0.0, 1.0),
        recovery_envelopes=_envelope(),
        anonymous_reuse_evidence=(),
        confidence=0.9,
        semantic_epoch=4,
        cut_monotonic_ns=1_000,
        latest_service_observation_finished_monotonic_ns=800,
        semantic_recovery_debt=PrivateInterval(0.0, 3.0),
    )

    assert preview.exact_effect_set is False
    assert preview.recovery_effects == ()
    assert lower_component_budget_quote(
        preview, (), arm=OURS_FULL
    ).quote.recovery_debt.upper == 3.0


def test_unattributed_kv_state_remains_shared_in_full_arm() -> None:
    preview = _build(scopes=())
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(preview, (), arm=OURS_FULL).quote

    assert full_quote.recovery_debt == os_quote.recovery_debt
    assert full_quote.recovery_debt.lower > 0.0


def test_future_anonymous_reuse_observation_is_rejected() -> None:
    with pytest.raises(ValueError, match="after the cut"):
        build_kvcached_private_preview(
            component_instance_id=COMPONENT,
            source_budget_bytes=60,
            raw_recovery_preview=_raw_preview(),
            service_work=PrivateInterval(2.0, 2.0),
            service_rate=PrivateInterval(1.0, 1.0),
            service_horizon_seconds=10.0,
            transition_seconds=PrivateInterval(0.0, 0.0),
            recovery_envelopes=_envelope(),
            anonymous_reuse_evidence=(
                AnonymousScopeReuseEvidence(
                    resource_scope_id=SCOPE,
                    owner_weight=PrivateInterval(0.1, 0.2),
                    finished_at_monotonic_ns=1_001,
                ),
            ),
            confidence=0.9,
            semantic_epoch=4,
            cut_monotonic_ns=1_000,
            latest_service_observation_finished_monotonic_ns=800,
        )


def test_no_hicache_discard_path_reuses_only_zero_lower_fallback_envelope() -> None:
    source = RecoveryTimeEnvelope(
        component_id=COMPONENT,
        recovery_class="HOST_ELIGIBLE_WITH_DISCARD_FALLBACK",
        extent_unit="TOKENS",
        calibration_digest=_digest("discard-fallback-calibration"),
        minimum_extent=10,
        maximum_extent=100,
        fixed_lower_seconds=0.0,
        fixed_upper_seconds=2.0,
        per_extent_lower_seconds=0.0,
        per_extent_upper_seconds=0.0,
        calibration_horizon_seconds=2.0,
    )

    closed = close_discard_only_recovery_envelopes({source.key: source})
    derived = closed[(COMPONENT, "DISCARD_ONLY", "TOKENS")]

    assert derived.recovery_seconds(50) == source.recovery_seconds(50)
    assert derived.calibration_digest != source.calibration_digest


def test_positive_lower_fallback_is_not_silently_relabelled() -> None:
    source = RecoveryTimeEnvelope(
        component_id=COMPONENT,
        recovery_class="HOST_ELIGIBLE_WITH_DISCARD_FALLBACK",
        extent_unit="TOKENS",
        calibration_digest=_digest("positive-lower-calibration"),
        minimum_extent=10,
        maximum_extent=100,
        fixed_lower_seconds=0.1,
        fixed_upper_seconds=2.0,
        per_extent_lower_seconds=0.0,
        per_extent_upper_seconds=0.0,
    )

    closed = close_discard_only_recovery_envelopes({source.key: source})

    assert (COMPONENT, "DISCARD_ONLY", "TOKENS") not in closed
