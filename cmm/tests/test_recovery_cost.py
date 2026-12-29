from pathlib import Path

import pytest

from cmm.recovery_cost import (
    RecoveryOutcomeObservation,
    close_discard_only_recovery_priors,
    estimate_online_recovery_cost,
    load_recovery_cost_priors,
)


ROOT = Path(__file__).resolve().parents[2]
PARENT_ARTIFACT = (
    ROOT
    / "results/ame_phase1/opencode_qwen4b_1p7b/"
    "exact_v2_recovery_round0_r11_20260805.artifacts/"
    "runtime-recovery-envelope-finite-horizon.json"
)
COMPONENT = "opencode-parent-qwen3-4b"
HOST_CLASS = "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK"


def _prior():
    return load_recovery_cost_priors((PARENT_ARTIFACT,))[
        (COMPONENT, HOST_CLASS, "TOKENS")
    ]


def test_source_sealed_prior_preserves_measured_anchor_means() -> None:
    prior = _prior()

    assert prior.predict(411)[0] == pytest.approx(0.014156177)
    assert prior.predict(2787)[0] == pytest.approx(0.138064619)
    mean, uncertainty = prior.predict(1599)
    assert 0.014156177 < mean < 0.138064619
    assert uncertainty > 0.0


def test_runtime_residual_correction_is_causal() -> None:
    prior = _prior()
    past = RecoveryOutcomeObservation(
        component_instance_id=COMPONENT,
        recovery_class=HOST_CLASS,
        extent_unit="TOKENS",
        extent_value=2787,
        recovery_seconds=0.338064619,
        finished_at_monotonic_ns=900,
    )
    future = RecoveryOutcomeObservation(
        component_instance_id=COMPONENT,
        recovery_class=HOST_CLASS,
        extent_unit="TOKENS",
        extent_value=2787,
        recovery_seconds=1.9,
        finished_at_monotonic_ns=1_100,
    )

    estimate = estimate_online_recovery_cost(
        prior,
        (past, future),
        target_extent_value=2787,
        cut_monotonic_ns=1_000,
    )
    without_future = estimate_online_recovery_cost(
        prior,
        (past,),
        target_extent_value=2787,
        cut_monotonic_ns=1_000,
    )

    assert estimate == without_future
    assert estimate.mean_seconds == pytest.approx(0.338064619)
    assert estimate.runtime_observation_count == 1
    assert estimate.status == "RUNTIME_RESIDUAL_CORRECTED"
    assert estimate.safety_lower_seconds == 0.0
    assert estimate.safety_upper_seconds == 2.0


def test_prior_only_estimate_separates_risk_score_from_safety_envelope() -> None:
    estimate = estimate_online_recovery_cost(
        _prior(),
        (),
        target_extent_value=2787,
        cut_monotonic_ns=1_000,
    )

    assert estimate.status == "MECHANISM_PRIOR_ONLY"
    assert estimate.mean_seconds < estimate.risk_adjusted_seconds
    assert estimate.risk_adjusted_seconds < estimate.safety_upper_seconds
    assert estimate.runtime_observation_count == 0


def test_no_hicache_discard_prior_is_closed_inside_component_adapter() -> None:
    source = _prior()
    closed = close_discard_only_recovery_priors({source.key: source})
    discard = closed[(COMPONENT, "DISCARD_ONLY", "TOKENS")]

    assert discard.predict(2787) == source.predict(2787)
    assert discard.calibration_digest != source.calibration_digest


def test_noisy_calibration_means_are_fitted_without_rewriting_evidence(tmp_path):
    import hashlib
    import json
    import math
    from cmm.recovery_artifact import _canonical_digest, load_recovery_envelope_artifact

    value = json.loads(PARENT_ARTIFACT.read_text())
    raw = value["confidence_calibration"]["anchors"]
    raw[0].update(truncated_mean_seconds=.30, sample_count=2,
                  sample_variance_seconds_squared=.04)
    raw[1].update(truncated_mean_seconds=.10, sample_count=6,
                  sample_variance_seconds_squared=.01)
    body = dict(value)
    body.pop("artifact_digest")
    value["artifact_digest"] = _canonical_digest(body)
    path = tmp_path / "synthetic-noisy-envelope.json"
    path.write_text(json.dumps(value))
    digest_before = hashlib.sha256(path.read_bytes()).hexdigest()
    envelope_before = load_recovery_envelope_artifact(path)

    prior = load_recovery_cost_priors((path,))[(COMPONENT, HOST_CLASS, "TOKENS")]

    assert [a.mean_seconds for a in prior.anchors] == pytest.approx([.15, .15])
    assert [a.measured_mean_seconds for a in prior.anchors] == [.30, .10]
    assert [a.sample_count for a in prior.anchors] == [2, 6]
    assert [a.sample_variance_seconds_squared for a in prior.anchors] == [.04, .01]
    for a, original in zip(prior.anchors, raw):
        raw_se = math.sqrt(original["sample_variance_seconds_squared"] / original["sample_count"])
        assert a.standard_error_seconds >= raw_se
        assert a.standard_error_seconds >= abs(a.mean_seconds - original["truncated_mean_seconds"])
    assert prior.calibration_digest != next(iter(envelope_before.envelopes.values())).calibration_digest
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest_before
    assert load_recovery_envelope_artifact(path) == envelope_before
    assert load_recovery_cost_priors((path,))[prior.key] == prior


def test_monotone_fit_pools_adjacent_violations_with_sample_weights():
    from cmm.recovery_cost import RecoveryMeanAnchor, _fit_monotone_anchors

    anchors = tuple(RecoveryMeanAnchor(i + 1, mean, .01, count)
                    for i, (mean, count) in enumerate([(4., 1), (2., 1), (1., 2), (5., 1)]))
    fitted = _fit_monotone_anchors(anchors)
    assert [a.mean_seconds for a in fitted] == [2., 2., 2., 5.]
    assert fitted[-1] == anchors[-1]
    assert [a.sample_count for a in fitted] == [1, 1, 2, 1]


@pytest.mark.parametrize("extents", [(2, 1), (1, 1)])
def test_monotone_fit_rejects_invalid_extent_order(extents):
    from cmm.recovery_cost import OnlineRecoveryCostError, RecoveryMeanAnchor, _fit_monotone_anchors

    anchors = tuple(RecoveryMeanAnchor(x, .2, .01, 2) for x in extents)
    with pytest.raises(OnlineRecoveryCostError, match="strictly ordered"):
        _fit_monotone_anchors(anchors)
