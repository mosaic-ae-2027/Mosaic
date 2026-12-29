"""Component-local expected recovery cost with causal runtime correction.

The finite-horizon recovery envelope remains the safety authority.  This
module supplies a separate performance estimate for online optimization: a
mechanism-calibrated mean is interpolated across native extent and corrected
by residuals from completed recovery actions.  Native extent and recovery
class stay inside the component adapter; a GMM receives only the resulting
cost estimate in seconds.

``uncertainty_seconds`` is a risk-model scale, not a frequentist coverage
interval.  Action feasibility must never be inferred from it.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

from cmm.recovery_artifact import (
    load_recovery_envelope_artifact,
)


class OnlineRecoveryCostError(ValueError):
    pass


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise OnlineRecoveryCostError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise OnlineRecoveryCostError(
            f"{name} must be finite"
            + (" and nonnegative" if nonnegative else "")
        )
    return result


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class RecoveryMeanAnchor:
    extent_value: int
    mean_seconds: float
    sample_variance_seconds_squared: float
    sample_count: int
    measured_mean_seconds: float | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.extent_value, int)
            or isinstance(self.extent_value, bool)
            or self.extent_value <= 0
        ):
            raise OnlineRecoveryCostError("anchor extent must be positive")
        _finite("anchor mean", self.mean_seconds, nonnegative=True)
        if self.measured_mean_seconds is not None:
            _finite("measured anchor mean", self.measured_mean_seconds, nonnegative=True)
        _finite(
            "anchor variance",
            self.sample_variance_seconds_squared,
            nonnegative=True,
        )
        if (
            not isinstance(self.sample_count, int)
            or isinstance(self.sample_count, bool)
            or self.sample_count <= 0
        ):
            raise OnlineRecoveryCostError("anchor sample count must be positive")

    @property
    def standard_error_seconds(self) -> float:
        sampling_error = math.sqrt(
            float(self.sample_variance_seconds_squared) / self.sample_count
        )
        # Shape fitting is not extra evidence. Keep the original sampling
        # error and account for its displacement as model uncertainty.
        adjustment = (0.0 if self.measured_mean_seconds is None else
                      self.mean_seconds - self.measured_mean_seconds)
        return math.hypot(sampling_error, adjustment)


def _fit_monotone_anchors(
    anchors: Tuple[RecoveryMeanAnchor, ...],
) -> Tuple[RecoveryMeanAnchor, ...]:
    """Fit sample-count-weighted isotonic means; leave raw evidence intact.

    Monotonicity describes the expected recovery cost, not each noisy sample
    mean. Pool adjacent violations without claiming additional independent
    samples or narrowing uncertainty. This does not alter safety envelopes.
    """
    extents = [anchor.extent_value for anchor in anchors]
    if extents != sorted(set(extents)):
        raise OnlineRecoveryCostError("anchor extents must be strictly ordered")
    blocks = []
    for index, anchor in enumerate(anchors):
        blocks.append((index, index + 1, anchor.sample_count, anchor.mean_seconds))
        while len(blocks) >= 2 and blocks[-2][3] > blocks[-1][3]:
            left, right = blocks[-2:]
            count = left[2] + right[2]
            mean = left[3] * (left[2] / count) + right[3] * (right[2] / count)
            blocks[-2:] = [(left[0], right[1], count, mean)]
    fitted = list(anchors)
    for start, end, _, mean in blocks:
        for index in range(start, end):
            anchor = anchors[index]
            if mean != anchor.mean_seconds:
                fitted[index] = replace(anchor, mean_seconds=mean,
                                        measured_mean_seconds=anchor.mean_seconds)
    return tuple(fitted)


@dataclass(frozen=True)
class RecoveryCostPrior:
    component_instance_id: str
    recovery_class: str
    extent_unit: str
    anchors: Tuple[RecoveryMeanAnchor, ...]
    horizon_seconds: float
    calibration_digest: str

    def __post_init__(self) -> None:
        if any(
            not isinstance(item, str) or not item
            for item in (
                self.component_instance_id,
                self.recovery_class,
                self.extent_unit,
                self.calibration_digest,
            )
        ):
            raise OnlineRecoveryCostError("recovery prior identity is incomplete")
        horizon = _finite(
            "recovery horizon", self.horizon_seconds, nonnegative=True
        )
        if horizon <= 0.0:
            raise OnlineRecoveryCostError("recovery horizon must be positive")
        anchors = tuple(self.anchors)
        if len(anchors) < 2:
            raise OnlineRecoveryCostError("recovery prior needs at least two anchors")
        extents = [item.extent_value for item in anchors]
        means = [float(item.mean_seconds) for item in anchors]
        if extents != sorted(set(extents)):
            raise OnlineRecoveryCostError("anchor extents must be strictly ordered")
        if any(left > right for left, right in zip(means, means[1:])):
            raise OnlineRecoveryCostError(
                "recovery prior must be monotone non-decreasing"
            )
        if means[-1] > horizon:
            raise OnlineRecoveryCostError("recovery prior exceeds its horizon")

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.component_instance_id,
            self.recovery_class,
            self.extent_unit,
        )

    def predict(self, extent_value: int) -> tuple[float, float]:
        """Linearly interpolate/extrapolate the truncated mechanism mean."""

        if (
            not isinstance(extent_value, int)
            or isinstance(extent_value, bool)
            or extent_value <= 0
        ):
            raise OnlineRecoveryCostError("recovery extent must be positive")
        anchors = self.anchors
        if extent_value <= anchors[0].extent_value:
            left, right = anchors[0], anchors[1]
        elif extent_value >= anchors[-1].extent_value:
            left, right = anchors[-2], anchors[-1]
        else:
            left, right = next(
                (left, right)
                for left, right in zip(anchors, anchors[1:])
                if left.extent_value <= extent_value <= right.extent_value
            )
        fraction = (extent_value - left.extent_value) / (
            right.extent_value - left.extent_value
        )
        mean = float(left.mean_seconds) + fraction * (
            float(right.mean_seconds) - float(left.mean_seconds)
        )
        standard_error = math.sqrt(
            ((1.0 - fraction) * left.standard_error_seconds) ** 2
            + (fraction * right.standard_error_seconds) ** 2
        )
        return (
            min(float(self.horizon_seconds), max(0.0, mean)),
            min(float(self.horizon_seconds), max(0.0, standard_error)),
        )


@dataclass(frozen=True)
class RecoveryOutcomeObservation:
    component_instance_id: str
    recovery_class: str
    extent_unit: str
    extent_value: int
    recovery_seconds: float
    finished_at_monotonic_ns: int

    def __post_init__(self) -> None:
        if any(
            not isinstance(item, str) or not item
            for item in (
                self.component_instance_id,
                self.recovery_class,
                self.extent_unit,
            )
        ):
            raise OnlineRecoveryCostError("recovery observation identity is incomplete")
        if (
            not isinstance(self.extent_value, int)
            or isinstance(self.extent_value, bool)
            or self.extent_value <= 0
        ):
            raise OnlineRecoveryCostError("recovery observation extent is invalid")
        _finite("observed recovery", self.recovery_seconds, nonnegative=True)
        if (
            not isinstance(self.finished_at_monotonic_ns, int)
            or isinstance(self.finished_at_monotonic_ns, bool)
            or self.finished_at_monotonic_ns <= 0
        ):
            raise OnlineRecoveryCostError("recovery observation time is invalid")

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.component_instance_id,
            self.recovery_class,
            self.extent_unit,
        )


@dataclass(frozen=True)
class OnlineRecoveryCostEstimate:
    mean_seconds: float
    uncertainty_seconds: float
    risk_adjusted_seconds: float
    safety_lower_seconds: float
    safety_upper_seconds: float
    prior_mean_seconds: float
    runtime_residual_correction_seconds: float
    runtime_observation_count: int
    latest_observation_finished_monotonic_ns: int
    cut_monotonic_ns: int
    status: str
    uses_future_observation: bool = False

    def __post_init__(self) -> None:
        if self.uses_future_observation:
            raise OnlineRecoveryCostError("recovery estimate used a future outcome")


def estimate_online_recovery_cost(
    prior: RecoveryCostPrior,
    observations: Sequence[RecoveryOutcomeObservation],
    *,
    target_extent_value: int,
    cut_monotonic_ns: int,
    residual_decay: float = 0.8,
    risk_multiplier: float = 2.0,
    maximum_recent_observations: int = 32,
) -> OnlineRecoveryCostEstimate:
    """Return a causal risk estimate while retaining a separate safety range."""

    if (
        not isinstance(cut_monotonic_ns, int)
        or isinstance(cut_monotonic_ns, bool)
        or cut_monotonic_ns <= 0
    ):
        raise OnlineRecoveryCostError("recovery estimate cut is invalid")
    decay = _finite("residual decay", residual_decay, nonnegative=True)
    risk = _finite("risk multiplier", risk_multiplier, nonnegative=True)
    if not 0.0 < decay <= 1.0:
        raise OnlineRecoveryCostError("residual decay must lie in (0, 1]")
    if (
        not isinstance(maximum_recent_observations, int)
        or isinstance(maximum_recent_observations, bool)
        or maximum_recent_observations <= 0
    ):
        raise OnlineRecoveryCostError("recent observation limit must be positive")
    eligible = sorted(
        (
            item
            for item in observations
            if item.key == prior.key
            and item.finished_at_monotonic_ns <= cut_monotonic_ns
        ),
        key=lambda item: item.finished_at_monotonic_ns,
    )[-maximum_recent_observations:]
    prior_mean, prior_standard_error = prior.predict(target_extent_value)
    residuals = []
    for item in eligible:
        expected, _ = prior.predict(item.extent_value)
        observed = min(float(prior.horizon_seconds), item.recovery_seconds)
        residuals.append(observed - expected)
    if residuals:
        weights = [
            decay ** (len(residuals) - index - 1)
            for index in range(len(residuals))
        ]
        weight_sum = sum(weights)
        correction = sum(
            weight * residual for weight, residual in zip(weights, residuals)
        ) / weight_sum
        residual_scale = sum(
            weight * abs(residual - correction)
            for weight, residual in zip(weights, residuals)
        ) / weight_sum
        status = "RUNTIME_RESIDUAL_CORRECTED"
    else:
        correction = 0.0
        residual_scale = 0.0
        status = "MECHANISM_PRIOR_ONLY"
    mean = min(
        float(prior.horizon_seconds),
        max(0.0, prior_mean + correction),
    )
    uncertainty = min(
        float(prior.horizon_seconds),
        math.hypot(prior_standard_error, residual_scale),
    )
    return OnlineRecoveryCostEstimate(
        mean_seconds=mean,
        uncertainty_seconds=uncertainty,
        risk_adjusted_seconds=min(
            float(prior.horizon_seconds), mean + risk * uncertainty
        ),
        safety_lower_seconds=0.0,
        safety_upper_seconds=float(prior.horizon_seconds),
        prior_mean_seconds=prior_mean,
        runtime_residual_correction_seconds=correction,
        runtime_observation_count=len(eligible),
        latest_observation_finished_monotonic_ns=max(
            (item.finished_at_monotonic_ns for item in eligible), default=0
        ),
        cut_monotonic_ns=cut_monotonic_ns,
        status=status,
    )


def load_recovery_cost_priors(
    artifact_paths: Sequence[Path],
) -> Mapping[tuple[str, str, str], RecoveryCostPrior]:
    """Load mean priors from the same source-sealed safety artifacts."""

    result = {}
    for raw_path in artifact_paths:
        path = raw_path.resolve()
        loaded = load_recovery_envelope_artifact(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        calibration = value.get("confidence_calibration") or {}
        anchors = tuple(
            RecoveryMeanAnchor(
                extent_value=int(item["extent_value"]),
                mean_seconds=float(item["truncated_mean_seconds"]),
                sample_variance_seconds_squared=float(
                    item["sample_variance_seconds_squared"]
                ),
                sample_count=int(item["sample_count"]),
            )
            for item in calibration.get("anchors") or ()
        )
        for envelope in loaded.envelopes.values():
            horizon = float(envelope.calibration_horizon_seconds)
            if any(anchor.mean_seconds > horizon for anchor in anchors):
                raise OnlineRecoveryCostError("recovery prior exceeds its horizon")
            fitted = _fit_monotone_anchors(anchors)
            digest = envelope.calibration_digest
            if fitted != anchors:
                digest = _digest({
                    "schema_version": "ame.recovery-mean-isotonic-fit.v1",
                    "source_calibration_digest": digest,
                    "fit": "SAMPLE_COUNT_WEIGHTED_POOLED_ADJACENT_VIOLATORS",
                    "uncertainty": "HYPOT_RAW_STANDARD_ERROR_AND_FIT_DISPLACEMENT",
                    "anchors": [anchor.__dict__ for anchor in fitted],
                })
            prior = RecoveryCostPrior(
                component_instance_id=envelope.component_id,
                recovery_class=envelope.recovery_class,
                extent_unit=envelope.extent_unit,
                anchors=fitted,
                horizon_seconds=horizon,
                calibration_digest=digest,
            )
            if prior.key in result:
                raise OnlineRecoveryCostError("recovery cost prior key is duplicated")
            result[prior.key] = prior
    return result


def close_discard_only_recovery_priors(
    priors: Mapping[tuple[str, str, str], RecoveryCostPrior],
) -> Mapping[tuple[str, str, str], RecoveryCostPrior]:
    """Apply the component-private discard-fallback equivalence proof."""

    result = dict(priors)
    for key, prior in tuple(result.items()):
        component, recovery_class, extent_unit = key
        if recovery_class != "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK":
            continue
        discard_key = (component, "DISCARD_ONLY", extent_unit)
        if discard_key in result:
            continue
        result[discard_key] = RecoveryCostPrior(
            component_instance_id=component,
            recovery_class="DISCARD_ONLY",
            extent_unit=extent_unit,
            anchors=prior.anchors,
            horizon_seconds=prior.horizon_seconds,
            calibration_digest=_digest(
                {
                    "schema_version": "ame.kvcached-discard-mean-closure.v1",
                    "source_calibration_digest": prior.calibration_digest,
                    "target_class": "DISCARD_ONLY",
                    "reason": "CALIBRATED_DISCARD_RECOMPUTE_FALLBACK_IS_LIVE_PATH",
                }
            ),
        )
    return result
