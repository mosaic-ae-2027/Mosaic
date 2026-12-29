from dataclasses import dataclass

from cmm.provider import ClosedTargetQuoteCertificate, ComponentQuoteCut
from cmm.quote import PrivateInterval, PrivateTargetBudgetPreview
from cmm.service_quote import ComponentExpectedServiceQuote
from gmm.online.candidates import ReserveAwareBudgetCandidate
from gmm.online.contracts import FEASIBLE
from gmm.types import BudgetDomain
from orchestration.component_quote_domain import assemble_component_quote_domain
from orchestration.component_quote_domain import close_private_global_quote_domain
from orchestration.component_quote_domain import compile_component_provider_domain
from orchestration.online_quote_controller import (
    _expected_cost_shadow,
    evaluate_closed_component_quote_domain,
    evaluate_component_quote_providers,
)


@dataclass(frozen=True)
class _Certificate:
    preview: PrivateTargetBudgetPreview
    service_quote: ComponentExpectedServiceQuote

    @property
    def quote(self):
        return self.service_quote


def _certificate(
    component,
    target,
    service,
    semantic_debt=0.0,
    semantic_epoch=7,
    transition_seconds=0.0,
    shared_execution_stall_fraction=0.0,
    service_work=1.0,
):
    preview = PrivateTargetBudgetPreview(
        component_instance_id=component,
        source_budget_bytes=50,
        target_budget_bytes=target,
        service_work=PrivateInterval(service_work, service_work),
        service_rate=PrivateInterval(1.0, 1.0),
        service_horizon_seconds=30.0,
        recovery_effects=(),
        transition_seconds=PrivateInterval(
            transition_seconds, transition_seconds
        ),
        feasibility=FEASIBLE,
        exact_effect_set=True,
        confidence=1.0,
        semantic_epoch=semantic_epoch,
        physical_epoch=f"physical:{component}",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
        semantic_recovery_debt=PrivateInterval(semantic_debt, semantic_debt),
        shared_execution_stall_fraction=PrivateInterval(
            shared_execution_stall_fraction,
            shared_execution_stall_fraction,
        ),
    )
    quote = ComponentExpectedServiceQuote(
        component_instance_id=component,
        source_budget_bytes=50,
        target_budget_bytes=target,
        mean_seconds=service,
        uncertainty_seconds=0.0,
        comparison_uncertainty_seconds=0.0,
        status="EXPECTED_SERVICE_COST_AVAILABLE",
        semantic_epoch=semantic_epoch,
        physical_epoch=f"physical:{component}",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
    )
    return _Certificate(preview, quote)


def _cut(component, certificates, semantic_epoch=7):
    return ComponentQuoteCut(
        component_instance_id=component,
        budget_domain=BudgetDomain(40, 60, quantum_bytes=10),
        source_budget_bytes=50,
        semantic_epoch=semantic_epoch,
        physical_epoch=f"physical:{component}",
        cut_monotonic_ns=1_000,
        certificates=certificates,
    )


def test_same_allocator_consumes_mixed_component_quote_cuts() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control",
            (("execution", 50), ("weight", 50)),
            0,
            None,
            None,
            0,
            0,
            (),
        ),
        ReserveAwareBudgetCandidate(
            "weightward",
            (("execution", 40), ("weight", 60)),
            0,
            "execution",
            "weight",
            1,
            1,
            (("execution", "weight", 10),),
        ),
    )
    cuts = {
        "execution": _cut(
            "execution",
            {
                50: _certificate("execution", 50, 2.0),
                40: _certificate("execution", 40, 2.2, semantic_debt=2.0),
            },
        ),
        "weight": _cut(
            "weight",
            {
                50: _certificate("weight", 50, 2.0),
                60: _certificate("weight", 60, 1.0),
            },
        ),
    }
    previews, certificates = assemble_component_quote_domain(candidates, cuts)
    result = _expected_cost_shadow(
        previews,
        (),
        service_certificates=certificates,
        transition_hysteresis_seconds=0.0,
    )

    assert result["ours_os"]["preferred_candidate_id"] == "weightward"
    assert result["ours_full"]["preferred_candidate_id"] == "control"
    assert result["preference_disagreement"] is True
    assert result["component_quotes"]["OURS_OS"]["weightward"]["weight"][
        "native_component_state_exposed"
    ] is False


def test_heterogeneous_cmm_local_semantic_epochs_need_not_be_equal() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control", (("execution", 50), ("weight", 50)), 0,
            None, None, 0, 0, (),
        ),
    )
    cuts = {
        "execution": _cut(
            "execution",
            {50: _certificate("execution", 50, 2.0, semantic_epoch=11)},
            semantic_epoch=11,
        ),
        "weight": _cut(
            "weight",
            {50: _certificate("weight", 50, 2.0, semantic_epoch=29)},
            semantic_epoch=29,
        ),
    }

    previews, _ = assemble_component_quote_domain(candidates, cuts)

    assert {
        item.component_instance_id: item.semantic_epoch
        for item in previews[0].component_previews
    } == {"execution": 11, "weight": 29}


@dataclass
class _Provider:
    cut: ComponentQuoteCut

    @property
    def component_instance_id(self):
        return self.cut.component_instance_id

    def get_budget_domain(self):
        return self.cut.budget_domain

    def quote_targets(self, targets, *, cut_monotonic_ns):
        assert set(targets) == set(self.cut.certificates)
        assert cut_monotonic_ns == self.cut.cut_monotonic_ns
        return self.cut


def test_provider_extension_uses_existing_os_full_policy() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control", (("execution", 50), ("weight", 50)), 0,
            None, None, 0, 0, (),
        ),
        ReserveAwareBudgetCandidate(
            "weightward", (("execution", 40), ("weight", 60)), 0,
            "execution", "weight", 1, 1,
            (("execution", "weight", 10),),
        ),
    )
    providers = (
        _Provider(_cut("execution", {
            50: _certificate("execution", 50, 2.0),
            40: _certificate("execution", 40, 2.2, semantic_debt=2.0),
        })),
        _Provider(_cut("weight", {
            50: _certificate("weight", 50, 2.0),
            60: _certificate("weight", 60, 1.0),
        })),
    )

    result = evaluate_component_quote_providers(
        candidates,
        providers,
        (),
        cut_monotonic_ns=1_000,
        transition_hysteresis_seconds=0.0,
    )

    assert result["ours_os"]["preferred_candidate_id"] == "weightward"
    assert result["ours_full"]["preferred_candidate_id"] == "control"


def test_provider_extension_keeps_semantic_service_out_of_os_arm() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control", (("execution", 50),), 0,
            None, None, 0, 0, (),
        ),
        ReserveAwareBudgetCandidate(
            "smaller", (("execution", 40),), 10,
            "execution", None, 1, 0, (),
        ),
    )
    base = _certificate("execution", 40, 1.0)
    semantic = _certificate("execution", 40, 5.0).service_quote
    cut = _cut(
        "execution",
        {
            50: _certificate("execution", 50, 2.0),
            40: ClosedTargetQuoteCertificate(
                preview=base.preview,
                service_quote=base.service_quote,
                semantic_service_quote=semantic,
            ),
        },
    )

    result = evaluate_component_quote_providers(
        candidates,
        (_Provider(cut),),
        (),
        cut_monotonic_ns=1_000,
        transition_hysteresis_seconds=0.0,
    )

    assert result["ours_os"]["preferred_candidate_id"] == "smaller"
    assert result["ours_full"]["preferred_candidate_id"] == "control"


def test_closed_provider_bridge_is_exactly_equivalent_to_direct_kv_path() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control", (("parent", 50), ("child", 50)), 0,
            None, None, 0, 0, (),
        ),
        ReserveAwareBudgetCandidate(
            "parentward", (("parent", 60), ("child", 40)), 0,
            "child", "parent", 1, 1,
            (("child", "parent", 10),),
        ),
    )
    cuts = {
        "parent": _cut("parent", {
            50: _certificate("parent", 50, 2.0),
            60: _certificate("parent", 60, 1.0),
        }),
        "child": _cut("child", {
            50: _certificate("child", 50, 2.0),
            40: _certificate("child", 40, 2.2, semantic_debt=2.0),
        }),
    }
    private_candidates, certificates = assemble_component_quote_domain(
        candidates, cuts
    )
    direct = _expected_cost_shadow(
        private_candidates,
        (),
        service_certificates=certificates,
        transition_hysteresis_seconds=0.3,
        qualified_transition_upper_charged=True,
    )
    bridged = evaluate_closed_component_quote_domain(
        private_candidates,
        (),
        service_certificates=certificates,
        transition_hysteresis_seconds=0.3,
        qualified_transition_upper_charged=True,
    )

    assert bridged == direct
    public_candidates, providers = close_private_global_quote_domain(
        private_candidates, certificates
    )
    assert [item.candidate_id for item in public_candidates] == [
        "control", "parentward"
    ]
    assert [item.component_instance_id for item in providers] == [
        "child", "parent"
    ]


def test_shared_transition_stall_is_charged_in_root_flow_time() -> None:
    candidates = (
        ReserveAwareBudgetCandidate(
            "control", (("execution", 50), ("weight", 50)), 0,
            None, None, 0, 0, (),
        ),
        ReserveAwareBudgetCandidate(
            "weightward", (("execution", 40), ("weight", 60)), 0,
            "execution", "weight", 1, 1,
            (("execution", "weight", 10),),
        ),
    )
    cuts = {
        "execution": _cut("execution", {
            50: _certificate("execution", 50, 2.0, service_work=8.0),
            40: _certificate("execution", 40, 1.0, service_work=8.0),
        }),
        "weight": _cut("weight", {
            50: _certificate("weight", 50, 2.0, service_work=2.0),
            60: _certificate(
                "weight",
                60,
                1.0,
                transition_seconds=0.25,
                shared_execution_stall_fraction=1.0,
                service_work=2.0,
            ),
        }),
    }
    previews, certificates = assemble_component_quote_domain(candidates, cuts)

    result = _expected_cost_shadow(
        previews,
        (),
        service_certificates=certificates,
        transition_hysteresis_seconds=0.0,
        qualified_transition_upper_charged=True,
    )

    # Eight anonymous active roots share the execution path, so a 250 ms
    # transition becomes 2 root-seconds.  The charge is OS state and is
    # therefore identical in both arms.
    for arm in ("OURS_OS", "OURS_FULL"):
        quote = result["component_quotes"][arm]["weightward"]["weight"]
        assert quote["transition_mean_seconds"] == 2.0
        assert result[arm.lower()]["preferred_candidate_id"] == "control"


@dataclass
class _DomainProvider:
    component_instance_id: str
    domain: BudgetDomain

    def get_budget_domain(self):
        return self.domain


def test_candidate_compiler_treats_discrete_and_interval_domains_uniformly():
    providers = (
        _DomainProvider("atomic", BudgetDomain(0, 30, discrete_points_bytes=(0, 30))),
        _DomainProvider("quantized", BudgetDomain(0, 100, quantum_bytes=10)),
    )
    candidates = compile_component_provider_domain(
        providers,
        {"atomic": 0, "quantized": 80},
        pool_budget_bytes=100,
    )

    assert candidates[0].candidate_id == "control"
    assert any(
        row.by_component == {"atomic": 30, "quantized": 70}
        for row in candidates
    )
    assert all(
        sum(row.by_component.values()) + row.reserve_bytes == 100
        for row in candidates
    )


def test_candidate_compiler_extends_unchanged_to_execution_and_two_weight_cuts():
    providers = (
        _DomainProvider("execution-state", BudgetDomain(20, 60, quantum_bytes=10)),
        _DomainProvider(
            "dense-weight",
            BudgetDomain(0, 20, discrete_points_bytes=(0, 20)),
        ),
        _DomainProvider("sparse-weight", BudgetDomain(0, 80, quantum_bytes=10)),
    )
    candidates = compile_component_provider_domain(
        providers,
        {"execution-state": 40, "dense-weight": 0, "sparse-weight": 50},
        pool_budget_bytes=100,
    )

    assert candidates[0].by_component == {
        "dense-weight": 0,
        "execution-state": 40,
        "sparse-weight": 50,
    }
    assert candidates[0].reserve_bytes == 10
    assert any(
        row.by_component == {
            "dense-weight": 20,
            "execution-state": 40,
            "sparse-weight": 40,
        }
        for row in candidates
    )
    assert all(
        sum(row.by_component.values()) + row.reserve_bytes == 100
        for row in candidates
    )
