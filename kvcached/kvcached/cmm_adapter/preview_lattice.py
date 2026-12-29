"""Same-epoch private KVCached preview capture for a budget lattice."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, Tuple

from kvcached.cmm_adapter.sampler import OnlineCMMEndpoint
class PreviewLatticeError(ValueError):
    pass


def _digest(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise PreviewLatticeError("preview cut must be finite JSON") from exc
    return hashlib.sha256(payload.encode()).hexdigest()


SemanticEpochReader = Callable[[], Any | None]
SemanticGenerationReader = Callable[[], int | None]
CMMStateSampler = Callable[
    [Mapping[str, Any], Sequence[OnlineCMMEndpoint]], Mapping[str, Any]
]


def _epoch_value(epoch: Any, name: str) -> Any:
    if isinstance(epoch, Mapping):
        return epoch.get(name)
    return getattr(epoch, name, None)


def _semantic_identity(materialized: Mapping[str, Any]) -> Mapping[str, Any]:
    result = {
        "run_id": materialized.get("semantic_run_id"),
        "sequence": materialized.get("semantic_sequence"),
        "generation": materialized.get("semantic_generation"),
        "entry_digest": materialized.get("semantic_entry_digest"),
    }
    if (
        not isinstance(result["run_id"], str)
        or not result["run_id"]
        or not isinstance(result["sequence"], int)
        or isinstance(result["sequence"], bool)
        or result["sequence"] <= 0
        or not isinstance(result["generation"], int)
        or isinstance(result["generation"], bool)
        or result["generation"] < 0
        or not isinstance(result["entry_digest"], str)
        or not result["entry_digest"]
    ):
        raise PreviewLatticeError(
            "materialized semantic identity is invalid"
        )
    return result


def _same_semantic_epoch(
    expected: Mapping[str, Any], epoch: Any | None, generation: int | None
) -> bool:
    return bool(
        epoch is not None
        and generation == expected["generation"]
        and _epoch_value(epoch, "run_id") == expected["run_id"]
        and _epoch_value(epoch, "sequence") == expected["sequence"]
        and _epoch_value(epoch, "semantic_generation")
        == expected["generation"]
        and _epoch_value(epoch, "entry_digest") == expected["entry_digest"]
    )


def _capture_materialized(
    materialized: Mapping[str, Any], candidate_ids: Sequence[str]
) -> Mapping[str, Any]:
    claimed = materialized.get("materialized_digest")
    original = {
        key: value
        for key, value in materialized.items()
        if key != "materialized_digest"
    }
    if not isinstance(claimed, str) or _digest(original) != claimed:
        raise PreviewLatticeError(
            "materialized semantic cut digest mismatch"
        )
    suffix = hashlib.sha256(
        json.dumps(sorted(candidate_ids), separators=(",", ":")).encode()
    ).hexdigest()[:16]
    body = {
        **original,
        "capture_id": f"{original['capture_id']}:quotes:{suffix}",
        "controller_materialized_at_monotonic_ns": time.monotonic_ns(),
        "actuation": None,
    }
    return {**body, "materialized_digest": _digest(body)}


def _stamps(observed: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    result = {}
    for terminal in (observed.get("component_observations") or {}).values():
        stamp = terminal.get("state_stamp") if isinstance(terminal, Mapping) else None
        component = str((stamp or {}).get("component_instance_id") or "")
        if (
            not isinstance(stamp, Mapping)
            or terminal.get("status") != "OBSERVED"
            or not component
            or component in result
        ):
            raise PreviewLatticeError(
                "target CMM observation is malformed"
            )
        result[component] = stamp
    if not result:
        raise PreviewLatticeError("target CMM observation is empty")
    return result


@dataclass(frozen=True)
class PrivateCandidatePreview:
    candidate_id: str
    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    raw_preview: Mapping[str, Any]


@dataclass(frozen=True)
class KVCachedPreviewLattice:
    status: str
    semantic_identity: Mapping[str, Any]
    capture_id: str | None
    private_previews: Tuple[PrivateCandidatePreview, ...]
    public_summaries: Tuple[Mapping[str, Any], ...]

    @property
    def eligible(self) -> bool:
        return self.status in {
            "EXACT_CANDIDATE_PREVIEW_LATTICE_CAPTURED",
            "ADVISORY_BUDGET_LATTICE_CAPTURED",
        }

    @property
    def coherent(self) -> bool:
        """Whether all target previews belong to one semantic/physical cut.

        A coherent lattice may contain component-declared unavailable targets.
        Those targets are not actionable, but they must not erase exact quotes
        for other candidates captured in the same cut.
        """

        return self.status in {
            "EXACT_CANDIDATE_PREVIEW_LATTICE_CAPTURED",
            "ADVISORY_BUDGET_LATTICE_CAPTURED",
            "CANDIDATE_PREVIEW_LATTICE_HAS_UNAVAILABLE_TARGET",
        }

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.kvcached-preview-lattice.v1",
            "status": self.status,
            "eligible": self.eligible,
            "coherent": self.coherent,
            "semantic_identity": dict(self.semantic_identity),
            "capture_id": self.capture_id,
            "candidate_component_summaries": list(self.public_summaries),
            "private_preview_count": len(self.private_previews),
            "raw_scope_ids_exposed": False,
            "actuation": None,
            "side_effects": False,
        }


def capture_kvcached_candidate_preview_lattice(
    *,
    materialized: Mapping[str, Any],
    candidate_budgets: Mapping[str, Mapping[str, int]],
    current_budgets: Mapping[str, int],
    base_endpoints: Sequence[OnlineCMMEndpoint],
    read_semantic_epoch: SemanticEpochReader,
    read_semantic_generation: SemanticGenerationReader,
    sample_cmm_state: CMMStateSampler,
    advisory_policy_cut: bool = False,
) -> KVCachedPreviewLattice:
    """Capture one policy cut for all representative target budgets.

    The default is the exact action-grade CMM preview used by calibration and
    transaction tests. ``advisory_policy_cut`` is the online GMM path: it
    captures queue, geometry, ownership, and the component-advertised service
    floor, but deliberately does not run a radix shrink planner while merely
    comparing candidates. A selected donor target is still captured and
    revalidated with an exact preview by the action controller before any
    budget command is issued.
    """

    if not candidate_budgets:
        raise PreviewLatticeError("candidate lattice is empty")
    current = {str(key): int(value) for key, value in current_budgets.items()}
    if not current:
        raise PreviewLatticeError("current budget vector is empty")
    normalized_candidates = {
        str(candidate_id): {str(key): int(value) for key, value in budgets.items()}
        for candidate_id, budgets in candidate_budgets.items()
    }
    if any(set(item) != set(current) for item in normalized_candidates.values()):
        raise PreviewLatticeError(
            "candidate budget component domain differs from current"
        )
    expected = _semantic_identity(materialized)
    if not _same_semantic_epoch(
        expected, read_semantic_epoch(), read_semantic_generation()
    ):
        return KVCachedPreviewLattice(
            status="SEMANTIC_EPOCH_STALE_BEFORE_PREVIEW_LATTICE",
            semantic_identity=expected,
            capture_id=None,
            private_previews=(),
            public_summaries=(),
        )

    targets_by_component = {
        component: tuple(
            sorted(
                {
                    budgets[component]
                    for budgets in normalized_candidates.values()
                }
            )
        )
        for component in current
    }
    endpoints = tuple(
        OnlineCMMEndpoint(
            name=endpoint.name,
            ipc_name=endpoint.ipc_name,
            component_instance_id=endpoint.component_instance_id,
            candidate_target_budget_bytes=(
                ()
                if advisory_policy_cut
                else targets_by_component[endpoint.component_instance_id]
            ),
        )
        for endpoint in base_endpoints
    )
    if {item.component_instance_id for item in endpoints} != set(current):
        raise PreviewLatticeError(
            "CMM endpoint component domain differs from current"
        )
    target_cut = _capture_materialized(
        materialized, tuple(normalized_candidates)
    )
    observed = sample_cmm_state(target_cut, endpoints)
    if not _same_semantic_epoch(
        expected, read_semantic_epoch(), read_semantic_generation()
    ):
        return KVCachedPreviewLattice(
            status="SEMANTIC_EPOCH_DRIFT_DURING_PREVIEW_LATTICE",
            semantic_identity=expected,
            capture_id=str(target_cut["capture_id"]),
            private_previews=(),
            public_summaries=(),
        )

    stamps = _stamps(observed)
    if set(stamps) != set(current):
        raise PreviewLatticeError(
            "captured CMM component domain differs from current"
        )
    preview_by_component_target = {}
    for component, stamp in stamps.items():
        budget = ((stamp.get("physical_state") or {}).get("budget") or {})
        if (
            int(budget.get("desired_bytes", -1)) != current[component]
            or int(budget.get("actual_bytes", -1)) != current[component]
        ):
            raise PreviewLatticeError(
                "captured CMM source budget is stale"
            )
        rows = stamp.get("candidate_shrink_previews") or ()
        for row in rows:
            target = int(row.get("target_budget_bytes", -1))
            key = (component, target)
            if key in preview_by_component_target:
                raise PreviewLatticeError(
                    "candidate CMM preview is duplicated"
                )
            preview_by_component_target[key] = row
        if advisory_policy_cut:
            physical = stamp.get("physical_state") or {}
            progress = physical.get("service_progress") or {}
            observed_service_floor = max(
                0, int(progress.get("minimum_service_budget_bytes") or 0)
            )
            # A CAPACITY_CONSTRAINED component still has admitted work making
            # progress. Its positive shortage is the first point on the soft
            # admission-relief curve, not a hard ban on every donor target.
            # Only zero-progress failure is a lexicographic liveness floor;
            # action-grade donor capture still revalidates exact reclaim.
            service_floor = (
                observed_service_floor
                if str(progress.get("status") or "") == "PROGRESS_BLOCKED"
                else 0
            )
            source_digest = str(stamp.get("physical_state_digest") or "")
            for target in targets_by_component[component]:
                if target >= current[component]:
                    status = "NOOP"
                elif target >= service_floor:
                    status = "ADMISSION_SAFE_BOUND"
                else:
                    status = "BELOW_ADVERTISED_SERVICE_FLOOR"
                preview_by_component_target[(component, target)] = {
                    "schema_version": "ame.advisory-cmm-budget-preview.v1",
                    "target_budget_bytes": int(target),
                    "status": status,
                    "public_phys": {
                        "affected_group_count": 0,
                        "complete_scan": False,
                        "minimum_service_budget_bytes": service_floor,
                        "observed_capacity_recovery_budget_bytes": (
                            observed_service_floor
                        ),
                        "exact_action_preview_required": (
                            target < current[component]
                        ),
                        "host_backup_may_reduce_recovery_debt": False,
                    },
                    "private_groups": [],
                    "source_state_digest": source_digest,
                    "actuation": None,
                    "side_effects": False,
                }

    private = []
    summaries = []
    all_exact = True
    all_advisory_available = True
    for candidate_id, budgets in sorted(normalized_candidates.items()):
        for component, target in sorted(budgets.items()):
            raw = preview_by_component_target.get((component, target))
            if raw is None:
                raise PreviewLatticeError(
                    "candidate CMM preview is missing"
                )
            status = str(raw.get("status") or "")
            exact = status in {
                "NOOP",
                "EXACT_EVICTABLE_ONLY",
                "EXACT_PROGRESS_PRESERVING",
            }
            available = exact or status == "ADMISSION_SAFE_BOUND"
            all_exact = all_exact and exact
            all_advisory_available = all_advisory_available and available
            groups = raw.get("private_groups") or ()
            private.append(
                PrivateCandidatePreview(
                    candidate_id=candidate_id,
                    component_instance_id=component,
                    source_budget_bytes=current[component],
                    target_budget_bytes=target,
                    raw_preview=raw,
                )
            )
            summaries.append(
                {
                    "candidate_id": candidate_id,
                    "component_instance_id": component,
                    "source_budget_bytes": current[component],
                    "target_budget_bytes": target,
                    "status": status,
                    "exact": exact,
                    "affected_group_count": len(groups),
                    "source_state_digest": raw.get("source_state_digest"),
                    "raw_scope_ids_exposed": False,
                }
            )
    return KVCachedPreviewLattice(
        status=(
            "EXACT_CANDIDATE_PREVIEW_LATTICE_CAPTURED"
            if all_exact
            else "ADVISORY_BUDGET_LATTICE_CAPTURED"
            if advisory_policy_cut and all_advisory_available
            else "CANDIDATE_PREVIEW_LATTICE_HAS_UNAVAILABLE_TARGET"
        ),
        semantic_identity=expected,
        capture_id=str(target_cut["capture_id"]),
        private_previews=tuple(private),
        public_summaries=tuple(summaries),
    )
