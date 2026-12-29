"""Translate KVCached-native resize evidence into opaque GMM bindings."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from gmm.online.transaction import (
    EXACT,
    INFEASIBLE,
    ComponentTransitionBinding,
)


class KVCachedTransitionBindingError(ValueError):
    pass


def _state_stamp(value: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = value.get("state_stamp") if isinstance(value, Mapping) else None
    stamp = nested if isinstance(nested, Mapping) else value
    if not isinstance(stamp, Mapping):
        raise KVCachedTransitionBindingError("component state stamp is malformed")
    return stamp


def _exact_donor_preview(
    stamp: Mapping[str, Any], target_budget_bytes: int
) -> Mapping[str, Any]:
    matches = [
        preview
        for preview in stamp.get("candidate_shrink_previews") or ()
        if int(preview.get("target_budget_bytes", -1)) == target_budget_bytes
    ]
    if len(matches) != 1:
        raise KVCachedTransitionBindingError(
            "donor requires exactly one candidate shrink preview"
        )
    preview = matches[0]
    if preview.get("source_state_digest") != stamp.get("physical_state_digest"):
        raise KVCachedTransitionBindingError("donor shrink preview is stale")
    status = str(preview.get("status") or "")
    if status not in {
        "EXACT_EVICTABLE_ONLY",
        "EXACT_PROGRESS_PRESERVING",
        "NOOP",
    }:
        raise KVCachedTransitionBindingError(
            f"donor shrink preview is not exact: {status}"
        )
    public = preview.get("public_phys") or {}
    if (
        status != "EXACT_PROGRESS_PRESERVING"
        and not bool(public.get("complete_scan", False))
    ):
        raise KVCachedTransitionBindingError("donor shrink preview is incomplete")
    if (
        status != "EXACT_PROGRESS_PRESERVING"
        and bool(public.get("requires_running_request_retraction", False))
    ):
        raise KVCachedTransitionBindingError(
            "donor shrink would retract running work"
        )
    if status == "EXACT_PROGRESS_PRESERVING":
        safety = public.get("transition_safety")
        if (
            not isinstance(safety, Mapping)
            or safety.get("feasible") is not True
            or safety.get("completion_guarantee") != "PROGRESS_PRESERVED"
            or safety.get("target_reachability") != "COMPONENT_GUARANTEED"
            or safety.get("component_native_state_exposed") is not False
            or int(safety.get("target_budget_bytes", -1))
            != int(target_budget_bytes)
        ):
            raise KVCachedTransitionBindingError(
                "progress-preserving transition certificate is invalid"
            )
    if status == "NOOP" and any(
        int(public.get(name, -1)) != 0
        for name in (
            "requested_reclaim_pages",
            "selected_page_count",
            "affected_group_count",
            "displaced_unique_tokens",
        )
    ):
        raise KVCachedTransitionBindingError(
            "NOOP shrink preview reports nonzero eviction work"
        )
    return preview


def _nonnegative(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise KVCachedTransitionBindingError(f"{name} is invalid")
    return value


def opaque_donor_action_certificate(preview: Mapping[str, Any]) -> str:
    """Digest a private exact eviction set without exporting its contents."""

    status = str(preview.get("status") or "")
    public = preview.get("public_phys")
    groups = list(preview.get("private_groups") or ())
    if status not in {"NOOP", "EXACT_EVICTABLE_ONLY"} or not isinstance(
        public, Mapping
    ):
        raise KVCachedTransitionBindingError("donor preview is not exact")
    public_values = {
        name: _nonnegative(name, public.get(name, 0))
        for name in (
            "requested_reclaim_pages",
            "feasible_reclaim_pages",
            "selected_page_count",
            "affected_group_count",
            "displaced_unique_tokens",
        )
    }
    canonical_groups = []
    seen = set()
    displaced = 0
    for group in groups:
        digest = str(group.get("state_group_digest") or "")
        if not digest or digest in seen:
            raise KVCachedTransitionBindingError("donor groups are not unique")
        seen.add(digest)
        physical = _nonnegative(
            "physically unique tokens", group.get("physically_unique_tokens")
        )
        attributed = _nonnegative(
            "attributed unique tokens", group.get("attributed_unique_tokens")
        )
        vacated = _nonnegative(
            "vacated unique tokens", group.get("vacated_unique_tokens")
        )
        unknown = _nonnegative("unknown unique tokens", group.get("unknown_unique_tokens"))
        if attributed + vacated + unknown != physical:
            raise KVCachedTransitionBindingError(
                "donor ownership classes do not conserve tokens"
            )
        scopes = sorted(str(scope) for scope in group.get("resource_scope_ids") or ())
        if any(not scope for scope in scopes) or len(scopes) != len(set(scopes)):
            raise KVCachedTransitionBindingError("donor scope identities are invalid")
        displaced += physical
        canonical_groups.append(
            {
                "state_group_digest": digest,
                "physically_unique_tokens": physical,
                "attributed_unique_tokens": attributed,
                "vacated_unique_tokens": vacated,
                "unknown_unique_tokens": unknown,
                "resource_scope_set_digest": hashlib.sha256(
                    json.dumps(scopes, separators=(",", ":")).encode()
                ).hexdigest(),
                "unattributed": bool(group.get("unattributed", False)),
                "ownership_provenance": str(group.get("ownership_provenance") or ""),
                "conservative_disposition": str(
                    group.get("conservative_disposition") or ""
                ),
            }
        )
    canonical_groups.sort(key=lambda row: row["state_group_digest"])
    if (
        len(groups) != public_values["affected_group_count"]
        or displaced != public_values["displaced_unique_tokens"]
        or (status == "NOOP" and (groups or displaced))
    ):
        raise KVCachedTransitionBindingError(
            "donor public and private eviction sets disagree"
        )
    body = {
        "schema_version": "ame.certified-donor-eviction-set.v1",
        "target_budget_bytes": _nonnegative(
            "target budget", preview.get("target_budget_bytes")
        ),
        "status": status,
        "public": public_values,
        "groups": canonical_groups,
    }
    return hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _opaque_preview_digest(preview: Mapping[str, Any]) -> str:
    """Bind the already validated native plan without adding new policy gates."""

    try:
        payload = json.dumps(
            preview, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise KVCachedTransitionBindingError(
            "donor preview cannot be canonically bound"
        ) from exc
    return hashlib.sha256(payload.encode()).hexdigest()


def bind_kvcached_transition(
    component_id: str,
    state: Mapping[str, Any],
    target_budget_bytes: int,
) -> ComponentTransitionBinding:
    """Close one native state stamp at the public transition boundary."""

    stamp = _state_stamp(state)
    if str(stamp.get("component_instance_id") or component_id) != component_id:
        raise KVCachedTransitionBindingError("component state identity mismatch")
    physical = stamp.get("physical_state") or {}
    budget = physical.get("budget") or {}
    desired = int(budget.get("desired_bytes", -1))
    actual = int(budget.get("actual_bytes", -1))
    generation = budget.get("applied_budget_generation")
    physical_epoch = str(stamp.get("physical_state_digest") or "")
    if desired <= 0 or desired != actual:
        raise KVCachedTransitionBindingError("component source budget is not converged")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        raise KVCachedTransitionBindingError("component budget generation is invalid")
    if not physical_epoch:
        raise KVCachedTransitionBindingError("component physical epoch is missing")
    target = int(target_budget_bytes)
    certificate = None
    feasibility = EXACT
    if target < actual:
        try:
            preview = _exact_donor_preview(stamp, target)
            certificate = _opaque_preview_digest(preview)
        except KVCachedTransitionBindingError:
            feasibility = INFEASIBLE
    return ComponentTransitionBinding(
        component_id=component_id,
        source_budget_bytes=actual,
        target_budget_bytes=target,
        budget_generation=generation,
        physical_epoch=physical_epoch,
        feasibility=feasibility,
        action_certificate=certificate,
    )


def bind_kvcached_transitions(
    states: Mapping[str, Mapping[str, Any]], targets: Mapping[str, int]
) -> Mapping[str, ComponentTransitionBinding]:
    if set(states) != set(targets):
        raise KVCachedTransitionBindingError("state and target domains differ")
    return {
        component: bind_kvcached_transition(component, states[component], int(target))
        for component, target in targets.items()
    }
