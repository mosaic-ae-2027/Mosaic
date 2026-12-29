from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from gmm.online.projection import (
    ProjectedTransactionError,
    compile_projected_budget_transaction,
)
from kvcached.cmm_adapter.transition import bind_kvcached_transitions


MIB = 1024 * 1024


def _stamp(component, current, target):
    digest = f"digest-{component}"
    previews = []
    if target < current:
        previews.append(
            {
                "target_budget_bytes": target,
                "source_state_digest": digest,
                "status": "EXACT_EVICTABLE_ONLY",
                "public_phys": {
                    "complete_scan": True,
                    "requires_running_request_retraction": False,
                    "requested_reclaim_pages": 1,
                    "selected_page_count": 1,
                    "affected_group_count": 1,
                    "displaced_unique_tokens": 1024,
                },
            }
        )
    return {
        "status": "OBSERVED",
        "state_stamp": {
            "component_instance_id": component,
            "physical_state_digest": digest,
            "physical_state": {
                "budget": {
                    "desired_bytes": current,
                    "actual_bytes": current,
                    "applied_budget_generation": 3,
                }
            },
            "candidate_shrink_previews": previews,
        },
    }


def _observed(current, target):
    return {
        "component_observations": {
            name: _stamp(name, current[name], target[name])
            for name in sorted(current)
        }
    }


def _bindings(current, target):
    observed = _observed(current, target)
    states = {
        name: terminal["state_stamp"]
        for name, terminal in observed["component_observations"].items()
    }
    return bind_kvcached_transitions(states, target)


def test_lowers_geometry_projected_cut_to_existing_exact_transaction():
    current = {"child": 1000 * MIB, "parent": 2000 * MIB}
    target = {"child": 800 * MIB, "parent": 2144 * MIB}
    pool = 3100 * MIB
    binding = compile_projected_budget_transaction(
        projected_candidate={
            "candidate_id": "projected:q56:g2:d2",
            "budgets": target,
            "reserve_bytes": 156 * MIB,
        },
        current_budgets=current,
        pool_budget_bytes=pool,
        transition_bindings=_bindings(current, target),
    )

    assert binding.execution_candidate_id.startswith("exec:")
    assert binding.runtime_vector.by_component == target
    assert dict(binding.transaction.target_budgets) == target
    assert binding.transaction.allocation_ledger == (
        ("child", "parent", 144 * MIB),
        ("child", "__reserve__", 56 * MIB),
    )
    assert binding.transaction.target_reserve_bytes == 156 * MIB
    assert binding.public_projection()["side_effects"] is False


def test_public_binding_exposes_no_cmm_or_session_identity():
    current = {"child": 1000 * MIB, "parent": 2000 * MIB}
    target = {"child": 800 * MIB, "parent": 2144 * MIB}
    observed = _observed(current, target)
    observed["component_observations"]["child"]["state_stamp"][
        "candidate_shrink_previews"
    ][0]["private_groups"] = [
        {
            "state_group_digest": "private-group-digest",
            "resource_scope_ids": ["private-session-scope"],
        }
    ]
    binding = compile_projected_budget_transaction(
        projected_candidate={
            "candidate_id": "projected:q56:g2:d2",
            "budgets": target,
            "reserve_bytes": 156 * MIB,
        },
        current_budgets=current,
        pool_budget_bytes=3100 * MIB,
        transition_bindings=bind_kvcached_transitions(
            {
                name: terminal["state_stamp"]
                for name, terminal in observed["component_observations"].items()
            },
            target,
        ),
    )

    public = json.dumps(binding.public_projection(), sort_keys=True)
    assert "private-session-scope" not in public
    assert "private-group-digest" not in public
    assert "source_state_digest" not in public


def test_progress_preserving_donor_is_bound_without_native_semantics():
    current = {"child": 1000 * MIB, "parent": 2000 * MIB}
    target = {"child": 800 * MIB, "parent": 2144 * MIB}
    observed = _observed(current, target)
    donor = observed["component_observations"]["child"]["state_stamp"][
        "candidate_shrink_previews"
    ][0]
    donor["status"] = "EXACT_PROGRESS_PRESERVING"
    donor["public_phys"]["complete_scan"] = False
    donor["public_phys"].pop("requires_running_request_retraction")
    donor["public_phys"]["transition_safety"] = {
        "schema_version": "ame.component-transition-safety.v1",
        "feasible": True,
        "minimum_target_budget_bytes": target["child"],
        "target_budget_bytes": target["child"],
        "completion_guarantee": "PROGRESS_PRESERVED",
        "target_reachability": "COMPONENT_GUARANTEED",
        "component_native_state_exposed": False,
    }

    bindings = bind_kvcached_transitions(
        {
            name: terminal["state_stamp"]
            for name, terminal in observed["component_observations"].items()
        },
        target,
    )

    assert bindings["child"].feasibility == "EXACT"
    public = json.dumps(asdict(bindings["child"]), sort_keys=True).lower()
    for forbidden in ("request", "session", "prefill", "retract", "kv"):
        assert forbidden not in public


def test_rejects_reserve_drift_before_transaction_compilation():
    current = {"child": 1000 * MIB, "parent": 2000 * MIB}
    target = {"child": 800 * MIB, "parent": 2144 * MIB}
    with pytest.raises(ProjectedTransactionError, match="conserve"):
        compile_projected_budget_transaction(
            projected_candidate={
                "candidate_id": "projected:q56:g2:d2",
                "budgets": target,
                "reserve_bytes": 0,
            },
            current_budgets=current,
            pool_budget_bytes=3100 * MIB,
            transition_bindings=_bindings(current, target),
        )
