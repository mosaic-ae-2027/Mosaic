from types import SimpleNamespace

from orchestration.online_quote_controller import (
    _current_candidate_is_quotable,
    _frontier_public,
    _materialized_os_cut,
    _runtime_pool_gate_status,
    _semantic_lease_race,
    representative_candidates,
)
from orchestration.io import canonical_digest
from orchestration.semantic.frontier import (
    RuntimeFrontierError,
    compile_runtime_frontier,
)
from gmm.online.pool import (
    ACTIVE,
    PREPARED,
    RECONCILIATION_REQUIRED,
)
from orchestration.model_pair import (
    experiment_candidates,
)
from gmm.runtime_scaling import RuntimeBudgetVector


def _contract() -> dict:
    """Controller fixture containing only public component budget geometry."""

    return {
        "budget_geometry": {
            "parent": {"page_group_bytes": 150_994_944},
            "child": {"page_group_bytes": 117_440_512},
        },
        "phase_0_initialization_calibration": {
            "fixed_total_bytes": 25_769_803_776,
            "initialization": {
                "parent_budget_bytes": 14_495_514_624,
                "child_budget_bytes": 11_274_289_152,
            },
            "exact_bracket_for_later_use_only": {
                "parentward": {
                    "parent_budget_bytes": 15_552_479_232,
                    "child_budget_bytes": 10_217_324_544,
                },
                "childward": {
                    "parent_budget_bytes": 13_438_550_016,
                    "child_budget_bytes": 12_331_253_760,
                },
            },
            "dynamic_candidate_bounds": {
                "parentward": {
                    "parent_budget_bytes": 19_780_337_664,
                    "child_budget_bytes": 5_989_466_112,
                },
                "childward": {
                    "parent_budget_bytes": 10_267_656_192,
                    "child_budget_bytes": 15_502_147_584,
                },
            },
            "reserve_aware_directed_candidates": {
                "parentward": {
                    "parent_budget_bytes": 14_646_509_568,
                    "child_budget_bytes": 11_039_408_128,
                    "reserve_bytes": 83_886_080,
                },
                "childward": {
                    "parent_budget_bytes": 14_344_519_680,
                    "child_budget_bytes": 11_391_729_664,
                    "reserve_bytes": 33_554_432,
                },
            },
        },
    }


def test_os_cut_has_no_program_bindings_and_is_self_consistent() -> None:
    identity, materialized = _materialized_os_cut(run_id="run", tick=7)

    assert identity["sequence"] == 7
    assert identity["semantic_generation"] == 0
    assert materialized["resource_scope_bindings"] == {}
    assert materialized["proxy_active_requests"] == ()
    claimed = materialized["materialized_digest"]
    assert claimed == canonical_digest(
        {key: value for key, value in materialized.items() if key != "materialized_digest"}
    )


def test_representative_domain_keeps_control_and_both_extremes() -> None:
    candidates = tuple(
        RuntimeBudgetVector.create(candidate, {"parent": parent, "child": 100 - parent})
        for candidate, parent in (
            ("control", 50),
            ("parentward", 60),
            ("parentward_q4", 80),
            ("childward", 40),
            ("childward_q4", 20),
        )
    )

    selected = representative_candidates(
        candidates, parent_component_id="parent"
    )

    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward",
        "childward",
    }


def test_wide_domain_adds_source_safe_near_endpoint_scale() -> None:
    contract = _contract()
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    domain = experiment_candidates(
        contract, components, candidate_domain="geometric"
    )
    selected = representative_candidates(
        domain, parent_component_id="parent", profile="wide"
    )
    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward_q8",
        "parentward_q16",
        "parentward_q32",
        "childward_q8",
        "childward_q16",
        "childward_q32",
    }


def test_local_q16_domain_keeps_adjacent_reversible_scales() -> None:
    contract = _contract()
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    domain = experiment_candidates(
        contract, components, candidate_domain="geometric"
    )
    selected = representative_candidates(
        domain,
        parent_component_id="parent",
        profile="local_geometric_q16",
    )
    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward",
        "parentward_q2",
        "parentward_q4",
        "parentward_q8",
        "parentward_q16",
        "childward",
        "childward_q2",
        "childward_q4",
        "childward_q8",
        "childward_q16",
    }


def test_local_q32_domain_extends_the_reversible_local_lattice() -> None:
    contract = _contract()
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    domain = experiment_candidates(
        contract, components, candidate_domain="geometric"
    )
    selected = representative_candidates(
        domain,
        parent_component_id="parent",
        profile="local_geometric_q32",
    )
    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward",
        "parentward_q2",
        "parentward_q4",
        "parentward_q8",
        "parentward_q16",
        "parentward_q32",
        "childward",
        "childward_q2",
        "childward_q4",
        "childward_q8",
        "childward_q16",
        "childward_q32",
    }


def test_local_q64_domain_extends_the_reversible_local_lattice() -> None:
    contract = _contract()
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    domain = experiment_candidates(
        contract,
        components,
        candidate_domain="geometric",
        runtime_pool={
            "pool_budget_bytes": 57982058496,
            "component_budgets": {
                "parent": 28840034304,
                "child": 29125246976,
            },
        },
        minimum_budget_bytes_by_component={
            "parent": 8 * 2**30,
            "child": 8 * 2**30,
        },
    )
    selected = representative_candidates(
        domain,
        parent_component_id="parent",
        profile="local_geometric_q64",
    )
    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward",
        "parentward_q2",
        "parentward_q4",
        "parentward_q8",
        "parentward_q16",
        "parentward_q32",
        "parentward_q64",
        "childward",
        "childward_q2",
        "childward_q4",
        "childward_q8",
        "childward_q16",
        "childward_q32",
        "childward_q64",
    }


def test_runtime_domain_accepts_public_floor_off_current_lattice() -> None:
    contract = _contract()
    contract["budget_geometry"] = {
        "parent": {"page_group_bytes": 150_994_944},
        "child": {"page_group_bytes": 150_994_944},
    }
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    current = 45 * 2**29  # 22.5 GiB, exactly 160 page groups.
    pool = 45 * 2**30

    domain = experiment_candidates(
        contract,
        components,
        candidate_domain="geometric",
        runtime_pool={
            "pool_budget_bytes": pool,
            "component_budgets": {"parent": current, "child": current},
        },
        minimum_budget_bytes_by_component={
            "parent": 8 * 2**30,
            "child": 8 * 2**30,
        },
    )

    control = next(item for item in domain if item.candidate_id == "control")
    assert control.by_component == {"parent": current, "child": current}
    assert all(
        budget >= 8 * 2**30
        for item in domain
        for budget in item.by_component.values()
    )


def test_local_q128_domain_extends_the_reversible_local_lattice() -> None:
    contract = _contract()
    components = {
        "parent": {"component_id": "parent"},
        "child": {"component_id": "child"},
    }
    domain = experiment_candidates(
        contract,
        components,
        candidate_domain="geometric",
        runtime_pool={
            "pool_budget_bytes": 57982058496,
            "component_budgets": {
                "parent": 32614907904,
                "child": 25367150592,
            },
        },
        minimum_budget_bytes_by_component={
            "parent": 8 * 2**30,
            "child": 8 * 2**30,
        },
    )
    selected = representative_candidates(
        domain,
        parent_component_id="parent",
        profile="local_geometric_q128",
    )
    assert {item.candidate_id for item in selected} == {
        "control",
        "parentward",
        "parentward_q2",
        "parentward_q4",
        "parentward_q8",
        "parentward_q16",
        "parentward_q32",
        "parentward_q64",
        "parentward_q110",
        "childward",
        "childward_q2",
        "childward_q4",
        "childward_q8",
        "childward_q16",
        "childward_q32",
        "childward_q64",
        "childward_q128",
    }


def test_quote_support_follows_stateful_incumbent_not_bootstrap_control() -> None:
    available = {"parentward_q16"}
    assert _current_candidate_is_quotable("parentward_q16", available)
    assert not _current_candidate_is_quotable("control", available)


def test_public_frontier_carries_deidentified_attained_depth_mass() -> None:
    frontier = SimpleNamespace(
        pressure=SimpleNamespace(
            progress_mass=(("parent", 17.0), ("child", 7.0)),
            active_root_mass=24.0,
        ),
        attained_request_mass=(("parent", 17.0), ("child", 51.0)),
        residency_mass=(("parent", 7.0),),
        active_root_count=24,
        active_continuation_count=24,
        suspended_root_count=7,
        suspended_continuation_count=7,
        exact_return_root_count=7,
        exact_return_root_mass=7.0,
        exact_return_root_mass_by_edge=(("child", "parent", 7.0),),
        must_return_root_mass_by_edge=(("child", "parent", 7.0),),
        realized_return_root_mass_by_edge=(),
        must_return_attained_request_mass_by_edge=(("child", "parent", 51.0),),
        realized_return_attained_request_mass_by_edge=(),
        semantic_digest="semantic-cut",
    )

    public = _frontier_public(frontier)

    assert public["attained_request_mass"] == {"parent": 17.0, "child": 51.0}
    assert public["attained_request_mass_unit"] == (
        "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
    )
    assert public["must_return_attained_request_mass_by_edge"] == [
        {
            "source_component_id": "child",
            "target_component_id": "parent",
            "attained_request_mass": 51.0,
        }
    ]
    assert public["native_residency_units_exposed"] is False
    assert public["raw_scope_ids_exposed"] is False


def test_sidecar_distinguishes_transaction_wait_from_reconciliation() -> None:
    assert _runtime_pool_gate_status(ACTIVE) is None
    assert _runtime_pool_gate_status(PREPARED) == "WAITING_FOR_POOL_TRANSACTION"
    assert (
        _runtime_pool_gate_status(RECONCILIATION_REQUIRED)
        == "POOL_RECONCILIATION_REQUIRED"
    )


def test_sidecar_marks_only_known_frontier_lease_overlap_retryable() -> None:
    assert _semantic_lease_race(
        RuntimeFrontierError(
            "policy-visible request does not match a live AME component lease"
        )
    )
    assert _semantic_lease_race(
        RuntimeFrontierError("current event does not match a live lease")
    )
    assert not _semantic_lease_race(RuntimeFrontierError("malformed queue"))


def test_frontier_keeps_joined_semantics_when_physical_request_is_newer() -> None:
    frontier = compile_runtime_frontier(
        {
            "parent": [
                {
                    "root_id": "root-1",
                    "application_continuation_id": "continuation-1",
                    "backend_session_id": "scope-1",
                }
            ]
        },
        {
            "parent": {
                "physical_state": {
                    "component_instance_id": "parent",
                    "pending_requests": [],
                    "running_requests": [
                        {
                            "root_id": "root-1",
                            "continuation_id": "continuation-1",
                            "resource_scope_id": "scope-1",
                            "input_tokens": 128,
                        },
                        {
                            "root_id": "root-new",
                            "continuation_id": "continuation-new",
                            "resource_scope_id": "scope-new",
                            "input_tokens": 64,
                        },
                    ],
                }
            }
        },
        root_weights={"root-1": 1.0},
    )

    assert frontier.active_root_count == 1
    assert frontier.pressure.progress_mass == (("parent", 1.0),)
    assert frontier.unmatched_physical_request_count == 1
    assert frontier.to_mapping()["unmatched_physical_request_count"] == 1
