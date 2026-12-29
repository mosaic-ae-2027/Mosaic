"""Sibling-aware, read-only LLM demand projection for AME.

The ordinary LLM projector must treat every concurrent request as possible
foreign interference.  This module consumes a frozen OS-side semantic plan to
recognize the narrower case in which the live requests are exactly the members
of one declared continuation group.  It materializes one joint demand and a
catalog lookup key; it never admits a request, changes a budget, or invents a
response sample.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    normalize_ame_context,
)
from kvcached.integration.sglang.ame_shadow_projection import (
    AMEShadowProjectionError,
    LLMShadowPlan,
)


AME_GROUP_PLAN_SCHEMA = "ame.llm-sibling-group-plan.v1"
AME_GROUP_RECORD_ATTR = "_kvcached_ame_group_shadow_records"
AME_GROUP_SINK_ATTR = "_kvcached_ame_group_shadow_sink"
_GROUP_REGISTRY_ATTR = "_kvcached_ame_group_demand_registry"

_PLAN_FIELDS = {
    "schema_version",
    "component_instance_id",
    "catalog_binding_digest",
    "shadow_plan_digest",
    "groups",
}
_GROUP_FIELDS = {
    "group_id",
    "problem_id",
    "root_id",
    "semantic_epoch",
    "join_operator",
    "members",
}
_MEMBER_FIELDS = {
    "factor_id",
    "continuation_id",
    "join_path",
    "factor_join_path_digest",
    "effect_source_digest",
}


class AMEGroupProjectionError(AMEShadowProjectionError):
    """Raised when a sibling plan or group observation is ambiguous."""


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AMEGroupProjectionError(
            "AME group payload must be finite canonical JSON"
        ) from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AMEGroupProjectionError(f"{name} must be a nonempty string")
    return value


def _require_sha256(name: str, value: Any) -> str:
    value = _require_text(name, value).lower()
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise AMEGroupProjectionError(f"{name} must be a lowercase SHA-256")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AMEGroupProjectionError(f"{name} must be a nonnegative integer")
    return value


def _positive_int(name: str, value: Any) -> int:
    value = _nonnegative_int(name, value)
    if value == 0:
        raise AMEGroupProjectionError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class LLMSiblingMember:
    factor_id: str
    continuation_id: str
    join_path: tuple[str, ...]
    factor_join_path_digest: str
    effect_source_digest: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LLMSiblingMember":
        if not isinstance(value, Mapping) or set(value) != _MEMBER_FIELDS:
            raise AMEGroupProjectionError(
                "sibling member fields must exactly match the schema"
            )
        raw_path = value["join_path"]
        if not isinstance(raw_path, list):
            raise AMEGroupProjectionError("join_path must be a list")
        join_path = tuple(
            _require_text("join_path member", item) for item in raw_path
        )
        return cls(
            factor_id=_require_text("factor_id", value["factor_id"]),
            continuation_id=_require_text(
                "continuation_id", value["continuation_id"]
            ),
            join_path=join_path,
            factor_join_path_digest=_require_sha256(
                "factor_join_path_digest", value["factor_join_path_digest"]
            ),
            effect_source_digest=_require_sha256(
                "effect_source_digest", value["effect_source_digest"]
            ),
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "factor_id": self.factor_id,
            "continuation_id": self.continuation_id,
            "join_path": list(self.join_path),
            "factor_join_path_digest": self.factor_join_path_digest,
            "effect_source_digest": self.effect_source_digest,
        }


@dataclass(frozen=True)
class LLMSiblingGroup:
    group_id: str
    problem_id: str
    root_id: str
    semantic_epoch: int
    join_operator: str
    members: tuple[LLMSiblingMember, ...]
    group_digest: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LLMSiblingGroup":
        if not isinstance(value, Mapping) or set(value) != _GROUP_FIELDS:
            raise AMEGroupProjectionError(
                "sibling group fields must exactly match the schema"
            )
        if value["join_operator"] not in {"ALL", "ANY"}:
            raise AMEGroupProjectionError("join_operator must be ALL or ANY")
        epoch = _nonnegative_int("semantic_epoch", value["semantic_epoch"])
        raw_members = value["members"]
        if not isinstance(raw_members, list) or len(raw_members) < 2:
            raise AMEGroupProjectionError(
                "sibling group requires at least two members"
            )
        members = tuple(
            sorted(
                (LLMSiblingMember.from_mapping(item) for item in raw_members),
                key=lambda item: item.factor_id,
            )
        )
        factor_ids = [item.factor_id for item in members]
        semantic_keys = [
            (item.continuation_id, item.join_path) for item in members
        ]
        if len(factor_ids) != len(set(factor_ids)):
            raise AMEGroupProjectionError("duplicate factor_id in sibling group")
        if len(semantic_keys) != len(set(semantic_keys)):
            raise AMEGroupProjectionError(
                "duplicate continuation and join_path in sibling group"
            )
        normalized = {
            "group_id": _require_text("group_id", value["group_id"]),
            "problem_id": _require_text("problem_id", value["problem_id"]),
            "root_id": _require_text("root_id", value["root_id"]),
            "semantic_epoch": epoch,
            "join_operator": value["join_operator"],
            "members": [item.to_mapping() for item in members],
        }
        return cls(
            group_id=normalized["group_id"],
            problem_id=normalized["problem_id"],
            root_id=normalized["root_id"],
            semantic_epoch=epoch,
            join_operator=normalized["join_operator"],
            members=members,
            group_digest=_digest(normalized),
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "group_id": self.group_id,
            "problem_id": self.problem_id,
            "root_id": self.root_id,
            "semantic_epoch": self.semantic_epoch,
            "join_operator": self.join_operator,
            "members": [item.to_mapping() for item in self.members],
            "group_digest": self.group_digest,
        }


@dataclass(frozen=True)
class LLMSiblingGroupPlan:
    component_instance_id: str
    catalog_binding_digest: str
    shadow_plan_digest: str
    groups: tuple[LLMSiblingGroup, ...]
    plan_digest: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LLMSiblingGroupPlan":
        if not isinstance(value, Mapping) or set(value) != _PLAN_FIELDS:
            raise AMEGroupProjectionError(
                "LLM sibling plan fields must exactly match the schema"
            )
        if value["schema_version"] != AME_GROUP_PLAN_SCHEMA:
            raise AMEGroupProjectionError("unexpected LLM sibling plan schema")
        raw_groups = value["groups"]
        if not isinstance(raw_groups, list) or not raw_groups:
            raise AMEGroupProjectionError(
                "LLM sibling plan requires a nonempty group list"
            )
        groups = tuple(
            sorted(
                (LLMSiblingGroup.from_mapping(item) for item in raw_groups),
                key=lambda item: item.group_id,
            )
        )
        group_ids = [item.group_id for item in groups]
        member_keys = [
            (
                group.problem_id,
                group.root_id,
                group.semantic_epoch,
                member.continuation_id,
                member.join_path,
            )
            for group in groups
            for member in group.members
        ]
        if len(group_ids) != len(set(group_ids)):
            raise AMEGroupProjectionError("duplicate group_id in sibling plan")
        if len(member_keys) != len(set(member_keys)):
            raise AMEGroupProjectionError(
                "one semantic member matches multiple sibling groups"
            )
        normalized = {
            "schema_version": AME_GROUP_PLAN_SCHEMA,
            "component_instance_id": _require_text(
                "component_instance_id", value["component_instance_id"]
            ),
            "catalog_binding_digest": _require_sha256(
                "catalog_binding_digest", value["catalog_binding_digest"]
            ),
            "shadow_plan_digest": _require_sha256(
                "shadow_plan_digest", value["shadow_plan_digest"]
            ),
            "groups": [
                {
                    key: item.to_mapping()[key]
                    for key in (
                        "group_id",
                        "problem_id",
                        "root_id",
                        "semantic_epoch",
                        "join_operator",
                        "members",
                    )
                }
                for item in groups
            ],
        }
        return cls(
            component_instance_id=normalized["component_instance_id"],
            catalog_binding_digest=normalized["catalog_binding_digest"],
            shadow_plan_digest=normalized["shadow_plan_digest"],
            groups=groups,
            plan_digest=_digest(normalized),
        )

    def validate_shadow_plan(self, plan: LLMShadowPlan) -> None:
        if (
            self.component_instance_id != plan.component_instance_id
            or self.catalog_binding_digest != plan.catalog_binding_digest
            or self.shadow_plan_digest != plan.plan_digest
        ):
            raise AMEGroupProjectionError(
                "sibling plan is not bound to the active LLM shadow plan"
            )

    def match(
        self, context: Mapping[str, Any]
    ) -> tuple[LLMSiblingGroup, LLMSiblingMember] | None:
        context = normalize_ame_context(context)
        key = (
            context["problem_id"],
            context["root_id"],
            context["semantic_epoch"],
            context["continuation_id"],
            tuple(context["join_path"]),
        )
        for group in self.groups:
            for member in group.members:
                if key == (
                    group.problem_id,
                    group.root_id,
                    group.semantic_epoch,
                    member.continuation_id,
                    member.join_path,
                ):
                    return group, member
        return None

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": AME_GROUP_PLAN_SCHEMA,
            "component_instance_id": self.component_instance_id,
            "catalog_binding_digest": self.catalog_binding_digest,
            "shadow_plan_digest": self.shadow_plan_digest,
            "groups": [item.to_mapping() for item in self.groups],
            "plan_digest": self.plan_digest,
        }


@functools.lru_cache(maxsize=8)
def load_ame_group_plan(path: str) -> LLMSiblingGroupPlan:
    plan_path = Path(path).expanduser().resolve()
    if not plan_path.is_file():
        raise AMEGroupProjectionError(f"AME sibling plan does not exist: {path}")
    try:
        value = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AMEGroupProjectionError("cannot read AME sibling plan") from exc
    return LLMSiblingGroupPlan.from_mapping(value)


def configured_ame_group_plan() -> LLMSiblingGroupPlan | None:
    path = os.getenv("KVCACHED_AME_GROUP_PLAN", "").strip()
    return None if not path else load_ame_group_plan(path)


def ame_group_plan_required() -> bool:
    return os.getenv("KVCACHED_AME_GROUP_PLAN_REQUIRED", "false").lower() in (
        "true",
        "1",
    )


def ame_group_log_enabled() -> bool:
    return os.getenv("KVCACHED_AME_GROUP_LOG", "false").lower() in (
        "true",
        "1",
    )


class LLMGroupDemandRegistry:
    """First-materialization registry scoped to one component process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._groups: dict[
            tuple[str, str], dict[str, Mapping[str, Any]]
        ] = {}
        self._generation: dict[tuple[str, str], int] = {}

    def materialize(
        self,
        *,
        plan: LLMSiblingGroupPlan,
        group: LLMSiblingGroup,
        member: LLMSiblingMember,
        demand: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], int, bool]:
        key = (plan.plan_digest, group.group_id)
        with self._lock:
            members = self._groups.setdefault(key, {})
            if member.factor_id in members:
                return dict(members), self._generation[key], False
            members[member.factor_id] = dict(demand)
            self._generation[key] = self._generation.get(key, 0) + 1
            return dict(members), self._generation[key], True


def _registry(adder: Any) -> LLMGroupDemandRegistry:
    allocator = getattr(
        getattr(adder, "token_to_kv_pool_allocator", None),
        "kvcached_allocator",
        None,
    )
    if allocator is None:
        raise AMEGroupProjectionError("KVCached allocator is unavailable")
    registry = getattr(allocator, _GROUP_REGISTRY_ATTR, None)
    if registry is None:
        registry = LLMGroupDemandRegistry()
        setattr(allocator, _GROUP_REGISTRY_ATTR, registry)
    return registry


def _catalog_key(
    *,
    plan: LLMSiblingGroupPlan,
    group: LLMSiblingGroup,
    shadow_plan: LLMShadowPlan,
    demands: Mapping[str, Mapping[str, Any]],
    candidate_vector_digest: str,
) -> str:
    signature = {
        "schema_version": "ame.llm-sibling-catalog-key.v1",
        "component_instance_id": plan.component_instance_id,
        "catalog_binding_digest": plan.catalog_binding_digest,
        "shadow_plan_digest": shadow_plan.plan_digest,
        "group_digest": group.group_digest,
        "join_operator": group.join_operator,
        "candidate_vector_digest": candidate_vector_digest,
        "members": [
            {
                "factor_id": member.factor_id,
                "effect_source_digest": member.effect_source_digest,
                "exact_prompt_tokens": demands[member.factor_id][
                    "exact_prompt_tokens"
                ],
                "requested_generation_bound_tokens": demands[member.factor_id][
                    "requested_generation_bound_tokens"
                ],
            }
            for member in group.members
        ],
    }
    return _digest(signature)


def observe_sibling_group(
    *,
    adder: Any,
    req: Any,
    demand: Mapping[str, Any],
    shadow_plan: LLMShadowPlan,
    group_plan: LLMSiblingGroupPlan,
    state_stamp: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    """Materialize one member and project the complete declared group."""

    group_plan.validate_shadow_plan(shadow_plan)
    context = getattr(req, AME_CONTEXT_ATTR, None)
    if context is None:
        raise AMEGroupProjectionError("sibling observation requires AME context")
    context = normalize_ame_context(context)
    for field in (
        "problem_id",
        "root_id",
        "continuation_id",
        "semantic_epoch",
    ):
        if demand.get(field) != context[field]:
            raise AMEGroupProjectionError(
                f"joint demand and request context disagree on {field}"
            )
    if str(demand.get("rid", "")) != str(getattr(req, "rid", "")):
        raise AMEGroupProjectionError("joint demand and request disagree on rid")
    matched = group_plan.match(context)
    if matched is None:
        return ()
    group, member = matched
    demands, generation, inserted = _registry(adder).materialize(
        plan=group_plan,
        group=group,
        member=member,
        demand=demand,
    )
    if not inserted:
        return ()

    expected_ids = {item.factor_id for item in group.members}
    materialized_ids = set(demands)
    complete = materialized_ids == expected_ids
    declared_rids = {str(item["rid"]) for item in demands.values()}
    physical = state_stamp["physical_state"]
    observed_live_rids = set(physical["running_rids"]) | set(
        physical["selected_prefill_rids"]
    )
    observed_live_rids.add(str(demand["rid"]))
    foreign_rids = sorted(observed_live_rids - declared_rids)
    missing_live_rids = sorted(declared_rids - observed_live_rids)
    all_members_live = complete and not missing_live_rids
    controlled_group = all_members_live and not foreign_rids

    member_demand_set = [
        {
            "factor_id": item.factor_id,
            "continuation_id": item.continuation_id,
            "rid": demands[item.factor_id]["rid"],
            "demand_digest": demands[item.factor_id]["demand_digest"],
            "exact_prompt_tokens": demands[item.factor_id][
                "exact_prompt_tokens"
            ],
            "requested_generation_bound_tokens": demands[item.factor_id][
                "requested_generation_bound_tokens"
            ],
        }
        for item in group.members
        if item.factor_id in demands
    ]
    member_demand_set_digest = _digest(member_demand_set)
    geometry = physical["geometry"]
    page_group_bytes = _positive_int(
        "page_group_bytes", geometry["page_group_bytes"]
    )
    tokens_per_page = _positive_int(
        "tokens_per_page_group", geometry["tokens_per_page_group"]
    )
    fixed_reserved = _nonnegative_int(
        "fixed_reserved_token_blocks", physical["fixed_reserved_token_blocks"]
    )
    minimum_tokens = None
    projected_tokens = None
    minimum_pages = None
    projected_pages = None
    if complete:
        minimum_tokens = fixed_reserved + sum(
            _nonnegative_int(
                "exact_prompt_tokens", item["exact_prompt_tokens"]
            )
            for item in demands.values()
        )
        projected_tokens = minimum_tokens + sum(
            _nonnegative_int(
                "requested_generation_bound_tokens",
                item["requested_generation_bound_tokens"],
            )
            for item in demands.values()
        )
        minimum_pages = math.ceil(minimum_tokens / tokens_per_page)
        projected_pages = math.ceil(projected_tokens / tokens_per_page)

    records = []
    for candidate in shadow_plan.candidates:
        candidate_pages = candidate.candidate_budget_bytes // page_group_bytes
        if not complete:
            feasibility = "UNKNOWN"
            proof_class = "UNKNOWN"
            reason = "DECLARED_SIBLING_GROUP_INCOMPLETE"
        elif not all_members_live:
            feasibility = "UNKNOWN"
            proof_class = "UNKNOWN"
            reason = "DECLARED_MEMBERS_NOT_SIMULTANEOUSLY_LIVE"
        elif minimum_pages is not None and minimum_pages > candidate_pages:
            feasibility = "INFEASIBLE"
            proof_class = "HARD_GROUP_INPUT_FLOOR"
            reason = "JOINT_PAGE_ROUNDED_INPUT_FLOOR_EXCEEDS_CANDIDATE"
        elif bool(state_stamp["transition_active"]):
            feasibility = "UNKNOWN"
            proof_class = "UNKNOWN"
            reason = "PHYSICAL_TRANSITION_ACTIVE"
        elif foreign_rids:
            feasibility = "UNKNOWN"
            proof_class = "UNKNOWN"
            reason = "UNDECLARED_CONCURRENT_INTERFERENCE"
        elif projected_pages is not None and projected_pages <= candidate_pages:
            feasibility = "FEASIBLE"
            proof_class = "JOINT_BOUND_GUARANTEE"
            reason = "DECLARED_SIBLING_JOINT_BOUND_FITS_CANDIDATE"
        else:
            feasibility = "UNKNOWN"
            proof_class = "UNKNOWN"
            reason = "JOINT_INPUT_FITS_BUT_REQUESTED_BOUNDS_DO_NOT"

        lookup_ready = bool(
            controlled_group
            and not state_stamp["transition_active"]
            and state_stamp["strong_budget_terminal"]
        )
        body = {
            "schema_version": "ame.llm-sibling-group-projection.v1",
            "projection_scope": "SCORING_ONLY",
            "component_instance_id": group_plan.component_instance_id,
            "catalog_binding_digest": group_plan.catalog_binding_digest,
            "shadow_plan_digest": shadow_plan.plan_digest,
            "group_plan_digest": group_plan.plan_digest,
            "group_id": group.group_id,
            "group_digest": group.group_digest,
            "problem_id": group.problem_id,
            "root_id": group.root_id,
            "semantic_epoch": group.semantic_epoch,
            "join_operator": group.join_operator,
            "materialization_generation": generation,
            "materialized_member_count": len(materialized_ids),
            "expected_member_count": len(expected_ids),
            "group_complete": complete,
            "all_declared_members_live": all_members_live,
            "controlled_sibling_group": controlled_group,
            "member_demands": member_demand_set,
            "member_demand_set_digest": member_demand_set_digest,
            "declared_rids": sorted(declared_rids),
            "observed_live_rids": sorted(observed_live_rids),
            "missing_live_rids": missing_live_rids,
            "foreign_rids": foreign_rids,
            "candidate_id": candidate.candidate_id,
            "candidate_vector_digest": candidate.candidate_vector_digest,
            "candidate_budget_bytes": candidate.candidate_budget_bytes,
            "candidate_page_groups": candidate_pages,
            "tokens_per_page_group": tokens_per_page,
            "fixed_reserved_token_blocks": fixed_reserved,
            "minimum_required_token_blocks": minimum_tokens,
            "projected_required_token_blocks": projected_tokens,
            "minimum_required_page_groups": minimum_pages,
            "projected_required_page_groups": projected_pages,
            "state_stamp_digest": state_stamp["state_stamp_digest"],
            "budget_terminal_digest": state_stamp["budget_terminal_digest"],
            "strong_budget_terminal": state_stamp["strong_budget_terminal"],
            "catalog_lookup_status": (
                "READY_FOR_CATALOG_LOOKUP"
                if lookup_ready
                else "NOT_READY_FOR_CATALOG_LOOKUP"
            ),
            "catalog_lookup_key_digest": (
                _catalog_key(
                    plan=group_plan,
                    group=group,
                    shadow_plan=shadow_plan,
                    demands=demands,
                    candidate_vector_digest=candidate.candidate_vector_digest,
                )
                if complete
                else None
            ),
            "feasibility": feasibility,
            "proof_class": proof_class,
            "reason": reason,
            "member_response_samples": None,
            "allocator_input_admitted": False,
            "actuation": None,
            "side_effects": False,
            "paper_performance_evidence": False,
        }
        records.append({**body, "projection_digest": _digest(body)})
    return tuple(records)
