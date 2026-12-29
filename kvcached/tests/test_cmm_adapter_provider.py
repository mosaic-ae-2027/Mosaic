import json

import pytest

from ams import SemanticResidencyIntent, make_opaque_scope_digest
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    PrivateInterval,
    lower_component_budget_quote,
)
from cmm.transition_profile import BudgetTransitionObservation
from gmm.types import BudgetDomain, ServingInfo
from kvcached.cmm_adapter.provider import (
    KVCachedExecutionCMMRuntime,
    KVCachedExecutionRuntimeConfig,
    KVCachedExecutionSemanticContext,
)


class _Connector:
    component_name = "execution"

    def __init__(self):
        self.now = 1

    def get_budget_domain(self):
        return BudgetDomain(50, 100, quantum_bytes=10)

    def get_current_budget(self):
        return 100

    def get_serving_info(self):
        value = ServingInfo(
            serving_enabled=1,
            arrival_count=2,
            completion_count=self.now - 1,
            pending_count=1,
            batch_count=self.now,
            last_update_ts_us=self.now * 1_000_000,
            component_name="execution",
        )
        self.now += 1
        return value


class _IdleConnector(_Connector):
    def get_serving_info(self):
        value = ServingInfo(
            serving_enabled=1,
            arrival_count=0,
            completion_count=0,
            pending_count=0,
            batch_count=self.now,
            last_update_ts_us=self.now * 1_000_000,
            component_name="execution",
        )
        self.now += 1
        return value


def _state(_targets):
    return {
        "component_instance_id": "execution",
        "physical_state_digest": "physical-epoch",
        "physical_state": {
            "component_instance_id": "execution",
            "physical_state_digest": "physical-epoch",
            "budget": {"actual_bytes": 100, "desired_bytes": 100},
            "geometry": {
                "page_group_bytes": 10,
                "tokens_per_page_group": 10,
            },
            "memory": {"locked_token_blocks": 0},
            "sessions": [],
            "running_requests": [
                {"input_tokens": 0, "requested_generation_bound_tokens": 100}
            ],
            "pending_requests": [],
            "service_progress": {
                "status": "PROGRESS_AVAILABLE",
                "minimum_service_budget_bytes": 0,
            },
        },
    }


def test_execution_provider_lowers_native_capacity_to_byte_seconds_quotes():
    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        semantic_epoch_reader=lambda: 7,
        state_stamp_reader=_state,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    cut = runtime.quote_targets((50, 100), cut_monotonic_ns=4_000_000_000)

    assert cut.component_instance_id == "execution"
    assert cut.semantic_epoch == 7
    assert cut.budget_domain.quantum_bytes == 10
    assert cut.certificate(50).service_quote.available
    assert (
        cut.certificate(50).service_quote.mean_seconds
        > cut.certificate(100).service_quote.mean_seconds
    )
    assert cut.certificate(50).preview.recovery_effects == ()
    assert not hasattr(cut.certificate(50).service_quote, "tokens_per_page_group")


def test_execution_provider_prices_progress_preservation_as_opaque_seconds():
    def constrained(_targets):
        value = _state(())
        value["physical_state"]["memory"] = {
            "mandatory_service_locked_token_blocks": 80,
            "locked_token_blocks": 80,
        }
        value["physical_state"]["running_requests"] = [
            {"input_tokens": 20, "requested_generation_bound_tokens": 20},
            {"input_tokens": 20, "requested_generation_bound_tokens": 20},
            {"input_tokens": 20, "requested_generation_bound_tokens": 20},
            {"input_tokens": 20, "requested_generation_bound_tokens": 20},
        ]
        return value

    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        state_stamp_reader=constrained,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    cut = runtime.quote_targets((50, 100), cut_monotonic_ns=4_000_000_000)

    shrink = cut.certificate(50).preview.transition_seconds
    current = cut.certificate(100).preview.transition_seconds
    assert shrink.lower > current.lower
    assert shrink.upper > current.upper
    mapping = cut.certificate(50).service_quote.to_mapping()
    assert mapping["native_request_bounds_exposed"] is False
    public = json.dumps(mapping, sort_keys=True).lower()
    for forbidden in ("session", "prefill", "retract", "kv"):
        assert forbidden not in public


def test_execution_provider_confines_ams_successors_to_full_service_curve():
    context = KVCachedExecutionSemanticContext(
        semantic_epoch=7,
        serialized_successor_work=PrivateInterval(8.0, 8.0),
    )
    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        semantic_epoch_reader=lambda: 7,
        semantic_context_reader=lambda: context,
        state_stamp_reader=_state,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    certificate = runtime.quote_targets(
        (50, 100), cut_monotonic_ns=4_000_000_000
    ).certificate(50)

    assert certificate.semantic_service_quote is not None
    assert (
        certificate.semantic_service_quote.mean_seconds
        > certificate.service_quote.mean_seconds
    )
    assert certificate.service_quote_for_arm(OURS_OS) == certificate.service_quote
    assert (
        certificate.service_quote_for_arm(OURS_FULL)
        == certificate.semantic_service_quote
    )


def test_execution_provider_freezes_semantic_context_at_sample_cut():
    epochs = iter((7, 8, 9))

    def changing_context():
        return KVCachedExecutionSemanticContext(semantic_epoch=next(epochs))

    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        semantic_context_reader=changing_context,
        state_stamp_reader=_state,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    cut = runtime.quote_targets((50, 100), cut_monotonic_ns=4_000_000_000)

    assert cut.semantic_epoch == 8


def test_execution_provider_exports_blocked_service_floor_only_as_bytes():
    def blocked(_targets):
        value = _state(())
        value["physical_state"]["service_progress"] = {
            "status": "PROGRESS_BLOCKED",
            "minimum_service_budget_bytes": 80,
        }
        return value

    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        state_stamp_reader=blocked,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    assert runtime.get_minimum_service_budget_bytes() == 80

    cut = runtime.quote_targets((50, 100), cut_monotonic_ns=4_000_000_000)

    assert cut.certificate(50).service_quote.service_feasible is False
    assert cut.certificate(50).service_quote.minimum_service_budget_bytes == 80
    assert cut.certificate(100).service_quote.service_feasible is True


def test_execution_provider_retains_observed_service_floor_until_work_drains():
    statuses = iter(
        (
            ("PROGRESS_BLOCKED", 80),
            ("PROGRESS_AVAILABLE", 0),
            ("PROGRESS_AVAILABLE", 0),
        )
    )

    def changing(_targets):
        value = _state(())
        status, floor = next(statuses)
        value["physical_state"]["service_progress"] = {
            "status": status,
            "minimum_service_budget_bytes": floor,
        }
        return value

    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        state_stamp_reader=changing,
    )

    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    assert runtime.get_minimum_service_budget_bytes() == 80
    # A recovery cut that reports progress does not erase the known-bad byte
    # point while the affected work cohort is still outstanding.
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)
    assert runtime.get_minimum_service_budget_bytes() == 80
    # Drain is the renewal boundary at which a future cohort may relearn.
    runtime.sample(observed_at_monotonic_ns=4_000_000_000)
    assert runtime.get_minimum_service_budget_bytes() == 0


def test_execution_provider_uses_ams_reachability_across_local_idle_gap():
    class IdleGapConnector(_Connector):
        def get_serving_info(self):
            call = self.now
            self.now += 1
            return ServingInfo(
                serving_enabled=1,
                arrival_count=1,
                completion_count=0 if call == 1 else 1,
                pending_count=0,
                batch_count=call,
                last_update_ts_us=call * 1_000_000,
                component_name="execution",
            )

    statuses = iter(
        (
            ("PROGRESS_BLOCKED", 80),
            ("PROGRESS_AVAILABLE", 0),
            ("PROGRESS_AVAILABLE", 0),
        )
    )
    contexts = iter(
        (
            KVCachedExecutionSemanticContext(semantic_epoch=1),
            KVCachedExecutionSemanticContext(
                semantic_epoch=2,
                serialized_successor_work=PrivateInterval(0.0, 1.0),
            ),
            KVCachedExecutionSemanticContext(semantic_epoch=3),
        )
    )

    def changing(_targets):
        value = _state(())
        status, floor = next(statuses)
        value["physical_state"]["service_progress"] = {
            "status": status,
            "minimum_service_budget_bytes": floor,
        }
        return value

    runtime = KVCachedExecutionCMMRuntime(
        connector=IdleGapConnector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        semantic_context_reader=lambda: next(contexts),
        state_stamp_reader=changing,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)
    assert runtime.get_minimum_service_budget_bytes() == 80
    runtime.sample(observed_at_monotonic_ns=4_000_000_000)
    assert runtime.get_minimum_service_budget_bytes() == 0


def test_execution_provider_does_not_hide_counter_backlog_behind_queue_gauges():
    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        state_stamp_reader=_state,
    )
    serving = ServingInfo(
        serving_enabled=1,
        arrival_count=10,
        completion_count=2,
        pending_count=1,
        batch_count=1,
        last_update_ts_us=1_000_000,
        component_name="execution",
    )

    assert runtime._outstanding_work(serving).lower == 8.0
    assert runtime._outstanding_work(serving).upper == 8.0


def test_execution_provider_does_not_learn_zero_rate_from_idle_time():
    runtime = KVCachedExecutionCMMRuntime(
        connector=_IdleConnector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        state_stamp_reader=_state,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    assert runtime._windows_by_budget == {}


def test_execution_provider_persists_and_reuses_strong_terminal_transition(tmp_path):
    config = KVCachedExecutionRuntimeConfig(
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        transition_upper_seconds=0.1,
        minimum_rate_samples=1,
        minimum_transition_observations=2,
    )
    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=config,
        state_stamp_reader=_state,
        profile_state_directory=tmp_path,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.observe_transition(
        BudgetTransitionObservation(
            source_budget_bytes=100,
            target_budget_bytes=50,
            elapsed_seconds=1.0,
            finished_monotonic_ns=3_000_000_000,
            shared_execution_stall_fraction=0.25,
        )
    )
    assert (
        runtime.quote_targets((50,), cut_monotonic_ns=4_000_000_000)
        .certificate(50)
        .preview.transition_seconds.upper
        == 1.0
    )
    assert (
        runtime.quote_targets((50,), cut_monotonic_ns=4_000_000_000)
        .certificate(50)
        .preview.shared_execution_stall_fraction.upper
        == 0.0
    )

    runtime.observe_transition(
        BudgetTransitionObservation(
            source_budget_bytes=100,
            target_budget_bytes=50,
            elapsed_seconds=0.8,
            finished_monotonic_ns=4_500_000_000,
            shared_execution_stall_fraction=0.20,
        )
    )
    assert (
        runtime.quote_targets((50,), cut_monotonic_ns=5_000_000_000)
        .certificate(50)
        .preview.shared_execution_stall_fraction.upper
        == 0.25
    )

    restored = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=config,
        state_stamp_reader=_state,
        profile_state_directory=tmp_path,
    )
    restored.sample(observed_at_monotonic_ns=6_000_000_000)
    assert (
        restored.quote_targets((50,), cut_monotonic_ns=7_000_000_000)
        .certificate(50)
        .preview.transition_seconds.upper
        == pytest.approx(1.3242640687119287)
    )
    assert (
        restored.quote_targets((50,), cut_monotonic_ns=7_000_000_000)
        .certificate(50)
        .preview.shared_execution_stall_fraction.upper
        == 0.25
    )


class _RecoveryPrior:
    def predict(self, tokens):
        return float(tokens) / 10.0, 0.0


def test_execution_provider_compiles_ams_retention_inside_the_cmm_boundary():
    def semantic_state(_targets):
        value = _state(())
        value["physical_state_digest"] = "a" * 64
        value["physical_state"]["physical_state_digest"] = "a" * 64
        value["physical_state"]["running_requests"] = []
        value["physical_state"]["sessions"] = [
            {
                "resource_scope_id": scope,
                "exclusive_resident_tokens": 40,
            }
            for scope in ("parent-a", "parent-b")
        ]
        return value

    intents = tuple(
        SemanticResidencyIntent(
            component_instance_id="execution",
            opaque_scope_digest=make_opaque_scope_digest(
                "execution", scope
            ),
            lifecycle="SUSPENDED",
            return_class="MUST",
            frontier_relation="BLOCKS_FRONTIER",
            root_weight=1.0,
            semantic_epoch=7,
            confidence=1.0,
        )
        for scope in ("parent-a", "parent-b")
    )
    context = KVCachedExecutionSemanticContext(
        semantic_epoch=7,
        bindings=tuple(
            {
                "backend_session_id": scope,
                "last_completed_context_tokens": 40,
            }
            for scope in ("parent-a", "parent-b")
        ),
        intents=intents,
        recovery_priors={
            ("execution", "DISCARD_ONLY", "TOKENS"): _RecoveryPrior()
        },
    )
    runtime = KVCachedExecutionCMMRuntime(
        connector=_Connector(),
        ipc_name="unused",
        config=KVCachedExecutionRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            transition_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
        semantic_epoch_reader=lambda: 7,
        semantic_context_reader=lambda: context,
        state_stamp_reader=semantic_state,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)
    runtime.sample(observed_at_monotonic_ns=3_000_000_000)

    cut = runtime.quote_targets((50, 100), cut_monotonic_ns=4_000_000_000)
    constrained = cut.certificate(50).preview
    sufficient = cut.certificate(100).preview
    constrained_os = lower_component_budget_quote(
        constrained, (), arm=OURS_OS
    ).quote
    constrained_full = lower_component_budget_quote(
        constrained, (), arm=OURS_FULL
    ).quote

    assert constrained.semantic_recovery_debt.upper > 0.0
    assert sufficient.semantic_recovery_debt.upper == 0.0
    assert constrained_os.recovery_debt.upper == 0.0
    assert constrained_full.recovery_debt.upper > 0.0
    assert not hasattr(constrained_full, "opaque_scope_digest")
