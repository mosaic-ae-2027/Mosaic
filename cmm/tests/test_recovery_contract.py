import pytest

from cmm.recovery_contract import (
    CMMRecoveryClassContract,
    SCOPE_ATTRIBUTED,
    NormalizedCMMRecoveryGroup,
    NormalizedCMMRecoveryPreview,
    compile_normalized_live_recovery_groups,
    make_shared_component_group,
    kvcached_recovery_class_contract,
)
from cmm.recovery import RuntimeRecoveryDebtError


def _preview(component, *groups):
    return NormalizedCMMRecoveryPreview(
        component_id=component,
        source_state_digest=f"{component}-state",
        target_budget_bytes=1024,
        status="EXACT_EVICTABLE_ONLY",
        groups=tuple(groups),
    )


def test_private_kv_state_joins_exact_live_owners():
    kv = NormalizedCMMRecoveryGroup(
        state_group_digest="kv-group",
        recovery_class="HOST_WITH_DISCARD_FALLBACK",
        extent_value=8192,
        extent_unit="TOKENS",
        residency_semantics=SCOPE_ATTRIBUTED,
        resource_scope_ids=("session-a", "session-b"),
    )
    result = compile_normalized_live_recovery_groups(
        _preview("llm", kv), {"session-a": 0.5, "session-b": 1.0}
    )

    assert result.private_group_count == 1
    assert result.shared_group_count == 0
    assert result.live_private_group_count == 1
    assert result.groups[0].owner_weight == 1.5
    assert result.groups[0].extent_unit == "TOKENS"


def test_current_faiss_and_embedder_state_stays_in_physical_transition_cost():
    faiss = make_shared_component_group(
        state_group_digest="ivf-cluster-7",
        recovery_class="IVF_CLUSTER_CPU_TO_GPU",
        extent_value=2 * 1024 * 1024,
    )
    embedder = make_shared_component_group(
        state_group_digest="multilingual-e5-large",
        recovery_class="MODEL_CPU_TO_GPU",
        extent_value=2 * 1024 * 1024 * 1024,
    )

    for component, group in (("faiss", faiss), ("embedder", embedder)):
        result = compile_normalized_live_recovery_groups(
            _preview(component, group), {"some-agent-root": 100.0}
        )
        assert result.physical_group_count == 1
        assert result.shared_group_count == 1
        assert result.private_group_count == 0
        assert result.groups == ()
        assert result.to_mapping()["shared_state_PL_recovery_charge"] is None


def test_shared_state_cannot_fabricate_private_owners():
    with pytest.raises(RuntimeRecoveryDebtError, match="must not claim"):
        NormalizedCMMRecoveryGroup(
            state_group_digest="shared",
            recovery_class="RELOAD",
            extent_value=1024,
            extent_unit="BYTES",
            residency_semantics="SHARED_COMPONENT",
            resource_scope_ids=("root",),
        )


def test_recovery_class_assumptions_are_cmm_owned_and_digest_bound():
    contract = CMMRecoveryClassContract(
        component_id="llm",
        recovery_class="DISCARD_RECOMPUTE",
        extent_unit="TOKENS",
        recovery_mechanism="DISCARD_THEN_PREFIX_RECOMPUTE",
        runtime_recovery_mechanisms=("DISCARD_THEN_PREFIX_RECOMPUTE",),
        calibration_recovery_mechanism="DISCARD_THEN_PREFIX_RECOMPUTE",
        calibration_upper_bounds_all_runtime_mechanisms=True,
        monotone_non_decreasing_in_extent=True,
        monotonicity_scope=(
            "MATCHED_FRESH_SESSION_FIXED_INPUT_SHAPE_AND_ISOLATED_RECOVERY"
        ),
        matched_probe_supported=True,
    )
    mapping = contract.to_mapping()
    assert contract.key == ("llm", "DISCARD_RECOMPUTE", "TOKENS")
    assert mapping["authority"] == "COMPONENT_MEMORY_MANAGER"
    assert mapping["contract_digest"] == contract.contract_digest


def test_current_kvcached_classes_bind_mechanism_and_measurement_scope():
    contract = kvcached_recovery_class_contract(
        component_id="parent",
        recovery_class="HOST_ELIGIBLE_WITH_DISCARD_FALLBACK",
    )
    assert contract.extent_unit == "TOKENS"
    assert "HOST_RELOAD" in contract.recovery_mechanism
    assert contract.calibration_recovery_mechanism == (
        "DISCARD_THEN_PREFIX_RECOMPUTE"
    )
    assert contract.calibration_upper_bounds_all_runtime_mechanisms is True
    assert "FRESH_SESSION" in contract.monotonicity_scope
