from kvcached.cmm_adapter.sampler import OnlineCMMEndpoint
from experiments.ame.runtime_shadow_decision import canonical_digest
from kvcached.cmm_adapter.preview_lattice import (
    capture_kvcached_candidate_preview_lattice,
)


COMPONENTS = ("child", "parent")
CURRENT = {"child": 40, "parent": 60}
CANDIDATES = {
    "current": {"child": 40, "parent": 60},
    "childward": {"child": 60, "parent": 40},
}


def _materialized():
    body = {
        "capture_id": "cut-11",
        "semantic_run_id": "run-1",
        "semantic_sequence": 11,
        "semantic_generation": 7,
        "semantic_entry_digest": "entry-11",
        "resource_scope_bindings": {},
        "controller_materialized_at_monotonic_ns": 100,
        "actuation": None,
    }
    return {**body, "materialized_digest": canonical_digest(body)}


def _epoch():
    return {
        "run_id": "run-1",
        "sequence": 11,
        "semantic_generation": 7,
        "entry_digest": "entry-11",
    }


def _endpoints():
    return tuple(
        OnlineCMMEndpoint(
            name=component,
            ipc_name=f"ipc-{component}",
            component_instance_id=component,
        )
        for component in COMPONENTS
    )


def _sample(materialized, endpoints):
    assert materialized["capture_id"].startswith("cut-11:quotes:")
    observations = {}
    for endpoint in endpoints:
        assert endpoint.candidate_target_budget_bytes == (40, 60)
        current = CURRENT[endpoint.component_instance_id]
        previews = []
        for target in endpoint.candidate_target_budget_bytes:
            shrinking = target < current
            previews.append(
                {
                    "target_budget_bytes": target,
                    "status": "EXACT_EVICTABLE_ONLY" if shrinking else "NOOP",
                    "public_phys": {
                        "affected_group_count": int(shrinking),
                        "host_backup_may_reduce_recovery_debt": False,
                    },
                    "private_groups": (
                        [
                            {
                                "state_group_digest": "a" * 64,
                                "physically_unique_tokens": 100,
                                "resource_scope_ids": ["secret-session"],
                            }
                        ]
                        if shrinking
                        else []
                    ),
                    "source_state_digest": f"physical-{endpoint.name}",
                }
            )
        observations[endpoint.name] = {
            "status": "OBSERVED",
            "state_stamp": {
                "component_instance_id": endpoint.component_instance_id,
                "physical_state": {
                    "budget": {
                        "desired_bytes": current,
                        "actual_bytes": current,
                    }
                },
                "candidate_shrink_previews": previews,
            },
        }
    return {"component_observations": observations}


def test_one_cut_captures_complete_private_candidate_lattice() -> None:
    capture = capture_kvcached_candidate_preview_lattice(
        materialized=_materialized(),
        candidate_budgets=CANDIDATES,
        current_budgets=CURRENT,
        base_endpoints=_endpoints(),
        read_semantic_epoch=_epoch,
        read_semantic_generation=lambda: 7,
        sample_cmm_state=_sample,
    )

    assert capture.eligible is True
    assert len(capture.private_previews) == 4
    assert {
        (item.candidate_id, item.component_instance_id)
        for item in capture.private_previews
    } == {
        ("current", "child"),
        ("current", "parent"),
        ("childward", "child"),
        ("childward", "parent"),
    }
    public = str(capture.to_mapping())
    assert "secret-session" not in public
    assert "physically_unique_tokens" not in public
    assert capture.to_mapping()["actuation"] is None


def test_semantic_drift_discards_private_lattice() -> None:
    generations = iter((7, 8))
    capture = capture_kvcached_candidate_preview_lattice(
        materialized=_materialized(),
        candidate_budgets=CANDIDATES,
        current_budgets=CURRENT,
        base_endpoints=_endpoints(),
        read_semantic_epoch=_epoch,
        read_semantic_generation=lambda: next(generations),
        sample_cmm_state=_sample,
    )

    assert capture.eligible is False
    assert capture.status == "SEMANTIC_EPOCH_DRIFT_DURING_PREVIEW_LATTICE"
    assert capture.private_previews == ()


def test_unavailable_target_does_not_destroy_same_epoch_lattice() -> None:
    def sample_with_unavailable(materialized, endpoints):
        observed = _sample(materialized, endpoints)
        rows = observed["component_observations"]["child"]["state_stamp"][
            "candidate_shrink_previews"
        ]
        rows[0]["status"] = "INSUFFICIENT_EVICTABLE_ONLY"
        return observed

    capture = capture_kvcached_candidate_preview_lattice(
        materialized=_materialized(),
        candidate_budgets=CANDIDATES,
        current_budgets=CURRENT,
        base_endpoints=_endpoints(),
        read_semantic_epoch=_epoch,
        read_semantic_generation=lambda: 7,
        sample_cmm_state=sample_with_unavailable,
    )

    assert capture.eligible is False
    assert capture.coherent is True
    assert capture.status == "CANDIDATE_PREVIEW_LATTICE_HAS_UNAVAILABLE_TARGET"
    assert len(capture.private_previews) == 4


def test_advisory_policy_cut_does_not_request_scheduler_shrink_previews() -> None:
    def sample_advisory(materialized, endpoints):
        observations = {}
        for endpoint in endpoints:
            assert endpoint.candidate_target_budget_bytes == ()
            component = endpoint.component_instance_id
            current = CURRENT[component]
            observations[endpoint.name] = {
                "status": "OBSERVED",
                "state_stamp": {
                    "component_instance_id": component,
                    "physical_state_digest": f"physical-{component}",
                    "physical_state": {
                        "budget": {
                            "desired_bytes": current,
                            "actual_bytes": current,
                        },
                        "service_progress": {
                            "minimum_service_budget_bytes": 30,
                        },
                    },
                    "candidate_shrink_previews": [],
                },
            }
        return {"component_observations": observations}

    capture = capture_kvcached_candidate_preview_lattice(
        materialized=_materialized(),
        candidate_budgets=CANDIDATES,
        current_budgets=CURRENT,
        base_endpoints=_endpoints(),
        read_semantic_epoch=_epoch,
        read_semantic_generation=lambda: 7,
        sample_cmm_state=sample_advisory,
        advisory_policy_cut=True,
    )

    assert capture.eligible is True
    assert capture.status == "ADVISORY_BUDGET_LATTICE_CAPTURED"
    by_key = {
        (item.candidate_id, item.component_instance_id): item.raw_preview
        for item in capture.private_previews
    }
    assert by_key[("childward", "parent")]["status"] == "ADMISSION_SAFE_BOUND"
    assert by_key[("childward", "parent")]["public_phys"][
        "exact_action_preview_required"
    ] is True
    assert all(not item.raw_preview["private_groups"] for item in capture.private_previews)


def test_advisory_capacity_shortage_is_soft_while_component_progresses() -> None:
    def sample_advisory(materialized, endpoints):
        observations = {}
        for endpoint in endpoints:
            component = endpoint.component_instance_id
            current = CURRENT[component]
            observations[endpoint.name] = {
                "status": "OBSERVED",
                "state_stamp": {
                    "component_instance_id": component,
                    "physical_state_digest": f"physical-{component}",
                    "physical_state": {
                        "budget": {"desired_bytes": current, "actual_bytes": current},
                        "service_progress": {
                            "status": "CAPACITY_CONSTRAINED",
                            "minimum_service_budget_bytes": current + 10,
                        },
                    },
                    "candidate_shrink_previews": [],
                },
            }
        return {"component_observations": observations}

    capture = capture_kvcached_candidate_preview_lattice(
        materialized=_materialized(),
        candidate_budgets=CANDIDATES,
        current_budgets=CURRENT,
        base_endpoints=_endpoints(),
        read_semantic_epoch=_epoch,
        read_semantic_generation=lambda: 7,
        sample_cmm_state=sample_advisory,
        advisory_policy_cut=True,
    )

    by_key = {
        (item.candidate_id, item.component_instance_id): item.raw_preview
        for item in capture.private_previews
    }
    assert by_key[("childward", "parent")]["status"] == "ADMISSION_SAFE_BOUND"
    assert by_key[("childward", "parent")]["public_phys"][
        "minimum_service_budget_bytes"
    ] == 0
