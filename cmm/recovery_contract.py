"""Typed CMM recovery contract at the OS/semantic boundary.

AMS must not infer semantic ownership from a component's physical residency.
Some state is attributed to the suspended resource scopes that would need it
again (for example, private or prefix-shared LLM KV groups).  Other state is
only shared at component granularity (for example, IVF clusters or one
embedder model).  Unattributed shared-state
movement remains a physical CMM/OS transition cost; charging it again to PL
roots would double count it.

This module normalizes both cases, but emits owner-weighted recovery groups
only for ``SCOPE_ATTRIBUTED`` state with a currently live owner.  The contract
is extent-typed so a future private CMM may use tokens, bytes, pages, or
another explicit unit without changing the PL compiler.
"""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Tuple

from cmm.recovery import (
    LiveRecoveryGroup,
    RuntimeRecoveryDebtError,
)


SCOPE_ATTRIBUTED = "SCOPE_ATTRIBUTED"
SHARED_COMPONENT = "SHARED_COMPONENT"
_RESIDENCY_SEMANTICS = {SCOPE_ATTRIBUTED, SHARED_COMPONENT}


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeRecoveryDebtError(f"{name} must be nonempty")
    return value


def _canonical_digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class CMMRecoveryClassContract:
    """CMM-owned assumptions required by range calibration."""

    component_id: str
    recovery_class: str
    extent_unit: str
    recovery_mechanism: str
    runtime_recovery_mechanisms: Tuple[str, ...]
    calibration_recovery_mechanism: str
    calibration_upper_bounds_all_runtime_mechanisms: bool
    monotone_non_decreasing_in_extent: bool
    monotonicity_scope: str
    matched_probe_supported: bool

    def __post_init__(self) -> None:
        for name in (
            "component_id",
            "recovery_class",
            "extent_unit",
            "recovery_mechanism",
            "calibration_recovery_mechanism",
            "monotonicity_scope",
        ):
            _text(name, getattr(self, name))
        if not isinstance(self.monotone_non_decreasing_in_extent, bool):
            raise RuntimeRecoveryDebtError(
                "CMM recovery monotonicity must be Boolean"
            )
        if not isinstance(self.matched_probe_supported, bool):
            raise RuntimeRecoveryDebtError(
                "CMM matched-probe support must be Boolean"
            )
        mechanisms = tuple(self.runtime_recovery_mechanisms)
        if (
            not mechanisms
            or len(mechanisms) != len(set(mechanisms))
            or any(not isinstance(item, str) or not item.strip() for item in mechanisms)
        ):
            raise RuntimeRecoveryDebtError(
                "CMM runtime recovery mechanisms must be nonempty and unique"
            )
        if self.calibration_recovery_mechanism not in mechanisms:
            raise RuntimeRecoveryDebtError(
                "calibration mechanism must be one possible runtime mechanism"
            )
        if not isinstance(
            self.calibration_upper_bounds_all_runtime_mechanisms, bool
        ):
            raise RuntimeRecoveryDebtError(
                "CMM recovery-mechanism dominance must be Boolean"
            )

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.component_id, self.recovery_class, self.extent_unit)

    @property
    def contract_digest(self) -> str:
        return _canonical_digest(self.to_mapping(include_digest=False))

    def to_mapping(self, *, include_digest: bool = True) -> Mapping[str, Any]:
        body = {
            "schema_version": "ame.cmm-recovery-class-contract.v2",
            "component_id": self.component_id,
            "recovery_class": self.recovery_class,
            "extent_unit": self.extent_unit,
            "recovery_mechanism": self.recovery_mechanism,
            "runtime_recovery_mechanisms": list(
                self.runtime_recovery_mechanisms
            ),
            "calibration_recovery_mechanism": (
                self.calibration_recovery_mechanism
            ),
            "calibration_upper_bounds_all_runtime_mechanisms": (
                self.calibration_upper_bounds_all_runtime_mechanisms
            ),
            "monotone_non_decreasing_in_extent": (
                self.monotone_non_decreasing_in_extent
            ),
            "monotonicity_scope": self.monotonicity_scope,
            "matched_probe_supported": self.matched_probe_supported,
            "authority": "COMPONENT_MEMORY_MANAGER",
        }
        if include_digest:
            body["contract_digest"] = self.contract_digest
        return body


def kvcached_recovery_class_contract(
    *, component_id: str, recovery_class: str
) -> CMMRecoveryClassContract:
    """Return the measured-shape contract for a current SGLang KV class."""

    mechanisms = {
        "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK": (
            "HOST_RELOAD_WITH_DISCARD_PREFIX_RECOMPUTE_FALLBACK",
            ("HOST_RELOAD", "DISCARD_THEN_PREFIX_RECOMPUTE"),
            "DISCARD_THEN_PREFIX_RECOMPUTE",
        ),
        "DISCARD_ONLY": (
            "DISCARD_THEN_PREFIX_RECOMPUTE",
            ("DISCARD_THEN_PREFIX_RECOMPUTE",),
            "DISCARD_THEN_PREFIX_RECOMPUTE",
        ),
    }
    mechanism_spec = mechanisms.get(recovery_class)
    if mechanism_spec is None:
        raise RuntimeRecoveryDebtError(
            "unsupported kvcached recovery class contract"
        )
    return CMMRecoveryClassContract(
        component_id=component_id,
        recovery_class=recovery_class,
        extent_unit="TOKENS",
        recovery_mechanism=mechanism_spec[0],
        runtime_recovery_mechanisms=mechanism_spec[1],
        calibration_recovery_mechanism=mechanism_spec[2],
        calibration_upper_bounds_all_runtime_mechanisms=True,
        monotone_non_decreasing_in_extent=True,
        monotonicity_scope=(
            "MATCHED_FRESH_SESSION_FIXED_INPUT_SHAPE_AND_ISOLATED_RECOVERY"
        ),
        matched_probe_supported=True,
    )


@dataclass(frozen=True)
class NormalizedCMMRecoveryGroup:
    """One physical group described by its owning CMM."""

    state_group_digest: str
    recovery_class: str
    extent_value: int
    extent_unit: str
    residency_semantics: str
    resource_scope_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text("state_group_digest", self.state_group_digest)
        _text("recovery_class", self.recovery_class)
        _text("extent_unit", self.extent_unit)
        if (
            not isinstance(self.extent_value, int)
            or isinstance(self.extent_value, bool)
            or self.extent_value <= 0
        ):
            raise RuntimeRecoveryDebtError(
                "CMM recovery extent must be a positive integer"
            )
        if self.residency_semantics not in _RESIDENCY_SEMANTICS:
            raise RuntimeRecoveryDebtError(
                "CMM residency semantics must be SCOPE_ATTRIBUTED or "
                "SHARED_COMPONENT"
            )
        scopes = tuple(self.resource_scope_ids)
        if len(scopes) != len(set(scopes)) or any(
            not isinstance(item, str) or not item.strip() for item in scopes
        ):
            raise RuntimeRecoveryDebtError(
                "CMM resource scopes must be nonempty and deduplicated"
            )
        if self.residency_semantics == SHARED_COMPONENT and scopes:
            raise RuntimeRecoveryDebtError(
                "shared component state must not claim private resource scopes"
            )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "state_group_digest": self.state_group_digest,
            "recovery_class": self.recovery_class,
            "extent": {"value": self.extent_value, "unit": self.extent_unit},
            "residency_semantics": self.residency_semantics,
            "resource_scope_count": len(self.resource_scope_ids),
        }


@dataclass(frozen=True)
class NormalizedCMMRecoveryPreview:
    """Candidate-local, read-only recovery description from one CMM."""

    component_id: str
    source_state_digest: str
    target_budget_bytes: int
    status: str
    groups: Tuple[NormalizedCMMRecoveryGroup, ...]

    def __post_init__(self) -> None:
        _text("component_id", self.component_id)
        _text("source_state_digest", self.source_state_digest)
        if (
            not isinstance(self.target_budget_bytes, int)
            or isinstance(self.target_budget_bytes, bool)
            or self.target_budget_bytes <= 0
        ):
            raise RuntimeRecoveryDebtError(
                "CMM target budget must be a positive integer"
            )
        if self.status not in {
            "NOOP",
            "EXACT_EVICTABLE_ONLY",
            "ADMISSION_SAFE_BOUND",
        }:
            raise RuntimeRecoveryDebtError(
                "normalized recovery requires an exact or advisory-safe preview"
            )
        digests = [item.state_group_digest for item in self.groups]
        if len(digests) != len(set(digests)):
            raise RuntimeRecoveryDebtError(
                "normalized CMM groups must be physically deduplicated"
            )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.normalized-cmm-recovery-preview.v1",
            "component_id": self.component_id,
            "source_state_digest": self.source_state_digest,
            "target_budget_bytes": self.target_budget_bytes,
            "status": self.status,
            "physical_group_count": len(self.groups),
            "groups": [item.to_mapping() for item in self.groups],
            "raw_scope_ids_exposed": False,
            "side_effects": False,
        }


@dataclass(frozen=True)
class NormalizedLiveRecoveryCompilation:
    component_id: str
    physical_group_count: int
    private_group_count: int
    shared_group_count: int
    live_private_group_count: int
    dead_or_unattributed_private_group_count: int
    groups: Tuple[LiveRecoveryGroup, ...]

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.normalized-live-recovery-compilation.v1",
            "component_id": self.component_id,
            "physical_group_count": self.physical_group_count,
            "private_group_count": self.private_group_count,
            "shared_group_count": self.shared_group_count,
            "live_private_group_count": self.live_private_group_count,
            "dead_or_unattributed_private_group_count": (
                self.dead_or_unattributed_private_group_count
            ),
            "groups": [
                {
                    "state_group_digest": item.state_group_digest,
                    "recovery_class": item.recovery_class,
                    "extent": {
                        "value": item.extent_value,
                        "unit": item.extent_unit,
                    },
                    "owner_weight": item.owner_weight,
                }
                for item in self.groups
            ],
            "shared_state_PL_recovery_charge": None,
            "shared_state_cost_authority": "CMM_OS_PHYS_TRANS",
            "raw_scope_ids_exposed": False,
            "uses_future_agent_suffix": False,
            "side_effects": False,
        }


def compile_normalized_live_recovery_groups(
    preview: NormalizedCMMRecoveryPreview,
    scope_live_values: Mapping[str, float],
) -> NormalizedLiveRecoveryCompilation:
    """Join only proven private ownership with the current AMS frontier."""

    compiled = []
    private_count = 0
    shared_count = 0
    omitted_private = 0
    for group in preview.groups:
        if group.residency_semantics == SHARED_COMPONENT:
            shared_count += 1
            continue
        private_count += 1
        owner_weight = 0.0
        for scope in group.resource_scope_ids:
            try:
                weight = float(scope_live_values.get(scope, 0.0))
            except (TypeError, ValueError) as exc:
                raise RuntimeRecoveryDebtError(
                    "scope live weight must be numeric"
                ) from exc
            if not math.isfinite(weight) or weight < 0.0:
                raise RuntimeRecoveryDebtError(
                    "scope live weight must be finite and nonnegative"
                )
            owner_weight += weight
        if owner_weight <= 0.0:
            omitted_private += 1
            continue
        compiled.append(
            LiveRecoveryGroup(
                component_id=preview.component_id,
                state_group_digest=group.state_group_digest,
                recovery_class=group.recovery_class,
                extent_value=group.extent_value,
                extent_unit=group.extent_unit,
                owner_weight=owner_weight,
            )
        )
    compiled.sort(key=lambda item: item.state_group_digest)
    return NormalizedLiveRecoveryCompilation(
        component_id=preview.component_id,
        physical_group_count=len(preview.groups),
        private_group_count=private_count,
        shared_group_count=shared_count,
        live_private_group_count=len(compiled),
        dead_or_unattributed_private_group_count=omitted_private,
        groups=tuple(compiled),
    )


def adapt_kvcached_recovery_preview(
    *, component_id: str, preview: Mapping[str, Any]
) -> NormalizedCMMRecoveryPreview:
    """Adapt the existing SGLang CMM preview to the typed contract."""

    public = preview.get("public_phys") or {}
    if not isinstance(public, Mapping):
        raise RuntimeRecoveryDebtError("CMM public preview must be an object")
    raw_groups = preview.get("private_groups") or []
    if not isinstance(raw_groups, list):
        raise RuntimeRecoveryDebtError("CMM private groups must be a list")
    expected_count = public.get("affected_group_count")
    if expected_count is not None and int(expected_count) != len(raw_groups):
        raise RuntimeRecoveryDebtError(
            "public/private CMM affected-group counts disagree"
        )
    recovery_class = (
        "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK"
        if bool(public.get("host_backup_may_reduce_recovery_debt", False))
        else "DISCARD_ONLY"
    )
    groups = []
    for row in raw_groups:
        if not isinstance(row, Mapping):
            raise RuntimeRecoveryDebtError("CMM private group must be an object")
        scopes = row.get("resource_scope_ids") or []
        if not isinstance(scopes, list):
            raise RuntimeRecoveryDebtError(
                "CMM resource scopes must be a list"
            )
        groups.append(
            NormalizedCMMRecoveryGroup(
                state_group_digest=str(row.get("state_group_digest") or ""),
                recovery_class=recovery_class,
                extent_value=row.get("physically_unique_tokens"),
                extent_unit="TOKENS",
                residency_semantics=SCOPE_ATTRIBUTED,
                resource_scope_ids=tuple(str(item) for item in scopes),
            )
        )
    return NormalizedCMMRecoveryPreview(
        component_id=component_id,
        source_state_digest=str(preview.get("source_state_digest") or ""),
        target_budget_bytes=preview.get("target_budget_bytes"),
        status=str(preview.get("status") or ""),
        groups=tuple(groups),
    )


def make_shared_component_group(
    *,
    state_group_digest: str,
    recovery_class: str,
    extent_value: int,
    extent_unit: str = "BYTES",
) -> NormalizedCMMRecoveryGroup:
    """Construct shared physical state without fabricating root ownership."""

    return NormalizedCMMRecoveryGroup(
        state_group_digest=state_group_digest,
        recovery_class=recovery_class,
        extent_value=extent_value,
        extent_unit=extent_unit,
        residency_semantics=SHARED_COMPONENT,
    )
