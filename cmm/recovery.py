"""Compile candidate-local live-state recovery into a bounded objective debt.

The compiler deliberately separates three authorities:

* a CMM recovery envelope maps one physically deduplicated state group to a
  recovery-time interval;
* the PL frontier supplies only the total live owner weight delayed by that
  recovery; and
* an OS-owned oracle maps aggregate blocked-root-seconds into the existing
  component objective unit.

No task outcome, future suffix, or post-decision observation is accepted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, Tuple


class RuntimeRecoveryDebtError(ValueError):
    pass


CALIBRATED_RANGE = "CALIBRATED_RANGE"
MONOTONE_BELOW_RANGE = "MONOTONE_BELOW_RANGE"
UNIVERSAL_HORIZON_ABOVE_RANGE = "UNIVERSAL_HORIZON_ABOVE_RANGE"
CALIBRATION_MISSING = "CALIBRATION_MISSING"


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeRecoveryDebtError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise RuntimeRecoveryDebtError(
            f"{name} must be finite" + (" and nonnegative" if nonnegative else "")
        )
    return result


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeRecoveryDebtError(f"{name} must be nonempty")
    return value


@dataclass(frozen=True)
class LiveRecoveryGroup:
    """One physical state group and the known live roots that would wait."""

    component_id: str
    state_group_digest: str
    recovery_class: str
    extent_value: int
    extent_unit: str
    owner_weight: float

    def __post_init__(self) -> None:
        _text("component_id", self.component_id)
        _text("state_group_digest", self.state_group_digest)
        _text("recovery_class", self.recovery_class)
        _text("extent_unit", self.extent_unit)
        if (
            not isinstance(self.extent_value, int)
            or isinstance(self.extent_value, bool)
            or self.extent_value <= 0
        ):
            raise RuntimeRecoveryDebtError(
                "extent_value must be a positive integer"
            )
        _finite("owner_weight", self.owner_weight, nonnegative=True)


@dataclass(frozen=True)
class RecoveryTimeEnvelope:
    """CMM-owned affine bound for one recovery class.

    For a host-eligible class the upper parameters may deliberately represent
    discard/recompute fallback.  The compiler does not assume host backup will
    finish merely because a preview reported it as possible.
    """

    component_id: str
    recovery_class: str
    extent_unit: str
    calibration_digest: str
    minimum_extent: int
    maximum_extent: int
    fixed_lower_seconds: float
    fixed_upper_seconds: float
    per_extent_lower_seconds: float
    per_extent_upper_seconds: float
    calibration_horizon_seconds: float | None = None
    below_minimum_policy: str = CALIBRATION_MISSING
    above_maximum_policy: str = CALIBRATION_MISSING

    def __post_init__(self) -> None:
        _text("component_id", self.component_id)
        _text("recovery_class", self.recovery_class)
        _text("extent_unit", self.extent_unit)
        _text("calibration_digest", self.calibration_digest)
        if (
            not isinstance(self.minimum_extent, int)
            or isinstance(self.minimum_extent, bool)
            or self.minimum_extent <= 0
        ):
            raise RuntimeRecoveryDebtError(
                "minimum_extent must be a positive integer"
            )
        if (
            not isinstance(self.maximum_extent, int)
            or isinstance(self.maximum_extent, bool)
            or self.maximum_extent < self.minimum_extent
        ):
            raise RuntimeRecoveryDebtError(
                "maximum_extent must cover the minimum"
            )
        lower_fixed = _finite(
            "fixed_lower_seconds", self.fixed_lower_seconds, nonnegative=True
        )
        upper_fixed = _finite(
            "fixed_upper_seconds", self.fixed_upper_seconds, nonnegative=True
        )
        lower_rate = _finite(
            "per_extent_lower_seconds",
            self.per_extent_lower_seconds,
            nonnegative=True,
        )
        upper_rate = _finite(
            "per_extent_upper_seconds",
            self.per_extent_upper_seconds,
            nonnegative=True,
        )
        if lower_fixed > upper_fixed or lower_rate > upper_rate:
            raise RuntimeRecoveryDebtError("recovery-time envelope is inverted")
        if self.calibration_horizon_seconds is not None:
            horizon = _finite(
                "calibration_horizon_seconds",
                self.calibration_horizon_seconds,
                nonnegative=True,
            )
            if horizon <= 0.0:
                raise RuntimeRecoveryDebtError(
                    "calibration_horizon_seconds must be positive"
                )
            if upper_fixed + self.maximum_extent * upper_rate > horizon:
                raise RuntimeRecoveryDebtError(
                    "recovery envelope exceeds its calibration horizon"
                )
        if self.below_minimum_policy not in {
            CALIBRATION_MISSING,
            "MONOTONE_UPPER_CLAMP_TO_MINIMUM_ZERO_LOWER",
        }:
            raise RuntimeRecoveryDebtError("unsupported below-minimum policy")
        if self.above_maximum_policy not in {
            CALIBRATION_MISSING,
            "FINITE_HORIZON_UNIVERSAL_BOUNDS",
        }:
            raise RuntimeRecoveryDebtError("unsupported above-maximum policy")
        if (
            self.above_maximum_policy
            == "FINITE_HORIZON_UNIVERSAL_BOUNDS"
            and self.calibration_horizon_seconds is None
        ):
            raise RuntimeRecoveryDebtError(
                "finite-horizon above-maximum bounds require a horizon"
            )

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.component_id, self.recovery_class, self.extent_unit)

    def covers(self, extent_value: int) -> bool:
        return self.support_kind(extent_value) != CALIBRATION_MISSING

    def support_kind(self, extent_value: int) -> str:
        """Classify why a recovery interval is valid at this extent.

        Only ``CALIBRATED_RANGE`` denotes direct statistical support.  The
        other finite cases are theorem-backed closures: monotonicity below
        the measured range and truncation by the OS decision horizon above it.
        """

        if (
            not isinstance(extent_value, int)
            or isinstance(extent_value, bool)
            or extent_value <= 0
        ):
            return CALIBRATION_MISSING
        if self.minimum_extent <= extent_value <= self.maximum_extent:
            return CALIBRATED_RANGE
        if (
            extent_value < self.minimum_extent
            and self.below_minimum_policy
            == "MONOTONE_UPPER_CLAMP_TO_MINIMUM_ZERO_LOWER"
        ):
            return MONOTONE_BELOW_RANGE
        if (
            extent_value > self.maximum_extent
            and self.above_maximum_policy
            == "FINITE_HORIZON_UNIVERSAL_BOUNDS"
        ):
            return UNIVERSAL_HORIZON_ABOVE_RANGE
        return CALIBRATION_MISSING

    def recovery_seconds(self, extent_value: int) -> tuple[float, float]:
        if (
            not isinstance(extent_value, int)
            or isinstance(extent_value, bool)
            or extent_value <= 0
        ):
            raise RuntimeRecoveryDebtError("extent_value must be positive")
        support_kind = self.support_kind(extent_value)
        if support_kind == CALIBRATION_MISSING:
            raise RuntimeRecoveryDebtError(
                "extent_value lies outside the calibrated recovery envelope"
            )
        if support_kind == MONOTONE_BELOW_RANGE:
            # Monotone non-decreasing recovery gives only an upper bound when
            # extending toward smaller extents.  Clamp the upper evaluation
            # to the smallest measured anchor and retain the universal zero
            # lower bound; never mirror this rule above maximum_extent.
            return (
                0.0,
                self.fixed_upper_seconds
                + self.minimum_extent * self.per_extent_upper_seconds,
            )
        if support_kind == UNIVERSAL_HORIZON_ABOVE_RANGE:
            # The optimized estimand is E[min(R, H)], not untruncated R.
            # Therefore [0, H] is valid for every unseen extent.  This is a
            # finite safety bound, not extrapolation from the measured range.
            assert self.calibration_horizon_seconds is not None
            return (0.0, float(self.calibration_horizon_seconds))
        return (
            self.fixed_lower_seconds
            + extent_value * self.per_extent_lower_seconds,
            self.fixed_upper_seconds
            + extent_value * self.per_extent_upper_seconds,
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.recovery-time-envelope.v1",
            "component_id": self.component_id,
            "recovery_class": self.recovery_class,
            "extent_unit": self.extent_unit,
            "calibration_digest": self.calibration_digest,
            "minimum_extent": self.minimum_extent,
            "maximum_extent": self.maximum_extent,
            "fixed_lower_seconds": self.fixed_lower_seconds,
            "fixed_upper_seconds": self.fixed_upper_seconds,
            "per_extent_lower_seconds": self.per_extent_lower_seconds,
            "per_extent_upper_seconds": self.per_extent_upper_seconds,
            "calibration_horizon_seconds": self.calibration_horizon_seconds,
            "below_minimum_policy": self.below_minimum_policy,
            "above_maximum_policy": self.above_maximum_policy,
        }


@dataclass(frozen=True)
class ObjectiveCostInterval:
    """OS-owned pricing terminal for one aggregate component stall."""

    component_id: str
    candidate_id: str
    objective_state_digest: str
    lower: float
    upper: float
    monotone_in_blocked_root_seconds: bool = True
    side_effects: bool = False

    def __post_init__(self) -> None:
        _text("component_id", self.component_id)
        _text("candidate_id", self.candidate_id)
        _text("objective_state_digest", self.objective_state_digest)
        lower = _finite("objective lower", self.lower, nonnegative=True)
        upper = _finite("objective upper", self.upper, nonnegative=True)
        if lower > upper:
            raise RuntimeRecoveryDebtError("objective-cost interval is inverted")
        if not self.monotone_in_blocked_root_seconds:
            raise RuntimeRecoveryDebtError("OS stall price must be monotone")
        if self.side_effects:
            raise RuntimeRecoveryDebtError("OS stall pricing must be side-effect-free")


class OSStallObjective(Protocol):
    """Read-only adapter owned by the unchanged physical controller."""

    def price_blocked_root_seconds(
        self,
        *,
        candidate_id: str,
        component_id: str,
        lower_blocked_root_seconds: float,
        upper_blocked_root_seconds: float,
    ) -> ObjectiveCostInterval: ...


@dataclass(frozen=True)
class RecoveryGroupDebt:
    component_id: str
    state_group_digest: str
    recovery_class: str
    extent_value: int
    extent_unit: str
    owner_weight: float
    recovery_seconds_lower: float
    recovery_seconds_upper: float
    blocked_root_seconds_lower: float
    blocked_root_seconds_upper: float
    calibration_digest: str
    support_kind: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "component_id": self.component_id,
            "state_group_digest": self.state_group_digest,
            "recovery_class": self.recovery_class,
            "extent": {
                "value": self.extent_value,
                "unit": self.extent_unit,
            },
            "owner_weight": self.owner_weight,
            "recovery_seconds_interval": [
                self.recovery_seconds_lower,
                self.recovery_seconds_upper,
            ],
            "blocked_root_seconds_interval": [
                self.blocked_root_seconds_lower,
                self.blocked_root_seconds_upper,
            ],
            "calibration_digest": self.calibration_digest,
            "support_kind": self.support_kind,
        }


@dataclass(frozen=True)
class ComponentRecoveryDebt:
    component_id: str
    candidate_id: str
    state_group_digests: Tuple[str, ...]
    blocked_root_seconds_lower: float
    blocked_root_seconds_upper: float
    objective_cost_lower: float
    objective_cost_upper: float
    objective_state_digest: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "component_id": self.component_id,
            "candidate_id": self.candidate_id,
            "state_group_digests": list(self.state_group_digests),
            "blocked_root_seconds_interval": [
                self.blocked_root_seconds_lower,
                self.blocked_root_seconds_upper,
            ],
            "objective_cost_interval": [
                self.objective_cost_lower,
                self.objective_cost_upper,
            ],
            "objective_state_digest": self.objective_state_digest,
        }


@dataclass(frozen=True)
class CandidateRecoveryDebt:
    candidate_id: str
    status: str
    debt_lower: float
    debt_upper: float | None
    groups: Tuple[RecoveryGroupDebt, ...]
    components: Tuple[ComponentRecoveryDebt, ...]
    missing_calibration_keys: Tuple[str, ...]

    @property
    def uses_universal_horizon_bound(self) -> bool:
        return any(
            item.support_kind == UNIVERSAL_HORIZON_ABOVE_RANGE
            for item in self.groups
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.candidate-recovery-debt.v2",
            "candidate_id": self.candidate_id,
            "status": self.status,
            "debt_interval": [self.debt_lower, self.debt_upper],
            "groups": [item.to_mapping() for item in self.groups],
            "components": [item.to_mapping() for item in self.components],
            "missing_calibration_keys": list(self.missing_calibration_keys),
            "uses_universal_horizon_bound": (
                self.uses_universal_horizon_bound
            ),
            "physical_group_deduplication": True,
            "component_stall_priced_after_group_aggregation": True,
            "information_boundary": "CURRENT_PREFIX_AND_PREACTION_PHYSICAL_STATE",
            "uses_task_outcome": False,
            "actuation": None,
            "side_effects": False,
        }


def compile_candidate_recovery_debt(
    *,
    candidate_id: str,
    groups: Sequence[LiveRecoveryGroup],
    recovery_envelopes: Mapping[tuple[str, str, str], RecoveryTimeEnvelope],
    os_stall_objective: OSStallObjective,
) -> CandidateRecoveryDebt:
    """Compile exact exposure; fail only the unknown portion of its interval."""

    identity = _text("candidate_id", candidate_id)
    ordered = tuple(
        sorted(
            groups,
            key=lambda item: (item.component_id, item.state_group_digest),
        )
    )
    digests = [item.state_group_digest for item in ordered]
    if len(digests) != len(set(digests)):
        raise RuntimeRecoveryDebtError(
            "state groups must be physically deduplicated before pricing"
        )
    envelope_by_key = dict(recovery_envelopes)
    for key, envelope in envelope_by_key.items():
        if key != envelope.key:
            raise RuntimeRecoveryDebtError("recovery envelope key mismatch")

    compiled_groups = []
    missing = []
    aggregate: dict[str, dict[str, Any]] = {}
    for group in ordered:
        envelope = envelope_by_key.get(
            (group.component_id, group.recovery_class, group.extent_unit)
        )
        if envelope is None or not envelope.covers(group.extent_value):
            missing.append(
                f"{group.component_id}:{group.recovery_class}"
                f"@{group.extent_value}:{group.extent_unit}"
            )
            continue
        recovery_lower, recovery_upper = envelope.recovery_seconds(
            group.extent_value
        )
        support_kind = envelope.support_kind(group.extent_value)
        blocked_lower = group.owner_weight * recovery_lower
        blocked_upper = group.owner_weight * recovery_upper
        compiled = RecoveryGroupDebt(
            component_id=group.component_id,
            state_group_digest=group.state_group_digest,
            recovery_class=group.recovery_class,
            extent_value=group.extent_value,
            extent_unit=group.extent_unit,
            owner_weight=group.owner_weight,
            recovery_seconds_lower=recovery_lower,
            recovery_seconds_upper=recovery_upper,
            blocked_root_seconds_lower=blocked_lower,
            blocked_root_seconds_upper=blocked_upper,
            calibration_digest=envelope.calibration_digest,
            support_kind=support_kind,
        )
        compiled_groups.append(compiled)
        target = aggregate.setdefault(
            group.component_id,
            {"groups": [], "lower": 0.0, "upper": 0.0},
        )
        target["groups"].append(group.state_group_digest)
        target["lower"] += blocked_lower
        target["upper"] += blocked_upper

    components = []
    for component_id, values in sorted(aggregate.items()):
        priced = os_stall_objective.price_blocked_root_seconds(
            candidate_id=identity,
            component_id=component_id,
            lower_blocked_root_seconds=float(values["lower"]),
            upper_blocked_root_seconds=float(values["upper"]),
        )
        if priced.component_id != component_id:
            raise RuntimeRecoveryDebtError("OS stall price component mismatch")
        if priced.candidate_id != identity:
            raise RuntimeRecoveryDebtError("OS stall price candidate mismatch")
        components.append(
            ComponentRecoveryDebt(
                component_id=component_id,
                candidate_id=identity,
                state_group_digests=tuple(sorted(values["groups"])),
                blocked_root_seconds_lower=float(values["lower"]),
                blocked_root_seconds_upper=float(values["upper"]),
                objective_cost_lower=priced.lower,
                objective_cost_upper=priced.upper,
                objective_state_digest=priced.objective_state_digest,
            )
        )

    lower = sum(item.objective_cost_lower for item in components)
    upper = sum(item.objective_cost_upper for item in components)
    missing_keys = tuple(sorted(set(missing)))
    return CandidateRecoveryDebt(
        candidate_id=identity,
        status=(
            CALIBRATION_MISSING
            if missing_keys
            else (
                "COMPLETE_WITH_UNIVERSAL_HORIZON_BOUND"
                if any(
                    item.support_kind == UNIVERSAL_HORIZON_ABOVE_RANGE
                    for item in compiled_groups
                )
                else "COMPLETE"
            )
        ),
        debt_lower=lower,
        debt_upper=(None if missing_keys else upper),
        groups=tuple(compiled_groups),
        components=tuple(components),
        missing_calibration_keys=missing_keys,
    )
