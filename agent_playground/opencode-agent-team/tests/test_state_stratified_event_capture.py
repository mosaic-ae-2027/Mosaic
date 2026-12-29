from __future__ import annotations

from pathlib import Path

from experiments.ame.opencode_state_stratified_sampler import (
    AtomicSamplingLedger,
    ClosedInterval,
    FeatureRegion,
    SemanticBin,
)
from opencode_agent_team import event_capture as base_capture
from opencode_agent_team.event_capture import CMMStateEndpoint
from opencode_agent_team.state_stratified_event_capture import (
    StateStratifiedEventCapture,
)


def _bindings(child_count: int = 2):
    return {
        "llm:parent:kv": [
            {
                "root_id": "root-a",
                "application_continuation_id": "parent-a",
                "backend_session_id": "backend-parent-a",
                "application_role": "swe-lead",
                "parent_application_continuation_id": None,
                "materialized_request_count": 2,
            },
            {
                "root_id": "root-b",
                "application_continuation_id": "parent-b",
                "backend_session_id": "backend-parent-b",
                "application_role": "swe-lead",
                "parent_application_continuation_id": None,
                "materialized_request_count": 2,
            },
        ],
        "llm:child:kv": [
            {
                "root_id": "root-a",
                "application_continuation_id": "child-a",
                "backend_session_id": "backend-child-a",
                "application_role": "investigator",
                "parent_application_continuation_id": "parent-a",
                "materialized_request_count": child_count,
            },
            {
                "root_id": "root-b",
                "application_continuation_id": "child-b",
                "backend_session_id": "backend-child-b",
                "application_role": "investigator",
                "parent_application_continuation_id": "parent-b",
                "materialized_request_count": child_count,
            },
        ],
    }


def _physical_region(maximum_child_used: float = 1.0):
    return FeatureRegion.create(
        "common-os-state-test",
        {
            "child_used_fraction": ClosedInterval(0.8, maximum_child_used),
            "child_inflight_per_root": ClosedInterval(0.0, 1.0),
            "child_pending_per_root": ClosedInterval(0.0, 1.0),
            "child_running_per_root": ClosedInterval(0.0, 1.0),
            "parent_used_fraction": ClosedInterval(0.5, 1.0),
            "parent_inflight_per_root": ClosedInterval(0.0, 1.0),
            "parent_pending_per_root": ClosedInterval(0.0, 1.0),
            "parent_running_per_root": ClosedInterval(0.0, 1.0),
        },
    )


class _CheapReader:
    def read(self):
        features = {
            "child_used_fraction": 0.9,
            "child_inflight_per_root": 1.0,
            "child_pending_per_root": 0.5,
            "child_running_per_root": 0.5,
            "parent_used_fraction": 0.6,
            "parent_inflight_per_root": 0.5,
            "parent_pending_per_root": 0.0,
            "parent_running_per_root": 0.5,
        }
        return features, "cheap-digest", {"features": features}


def _capture(tmp_path: Path, physical_region: FeatureRegion):
    semantic_bins = (
        SemanticBin(
            "LOW_PREFIX",
            FeatureRegion.create(
                "low-prefix",
                {
                    "child_materialized_request_mean": ClosedInterval(1.5, 2.5),
                    "open_root_count": ClosedInterval(2, 2),
                },
            ),
            independent_launch_quota=2,
        ),
    )
    ledger = AtomicSamplingLedger(
        tmp_path / "cohort-ledger.json",
        cohort_id="cohort-test",
        semantic_bin_quotas={"LOW_PREFIX": 2},
    )
    capture = StateStratifiedEventCapture(
        launch_id="launch-test",
        cohort_id="cohort-test",
        root_id="root-a",
        root_scale=2,
        semantic_component_id="llm:child:kv",
        eligible_component_id="llm:child:kv",
        target_semantic_bin_id="LOW_PREFIX",
        physical_stratum=physical_region,
        semantic_bins=semantic_bins,
        ledger=ledger,
        cheap_reader=_CheapReader(),
        screen_dir=tmp_path / "screens",
        sequence=-1,
        agent="__adaptive__",
        output_dir=tmp_path / "events",
        components=(
            CMMStateEndpoint("child", "child-ipc", "llm:child:kv"),
            CMMStateEndpoint("parent", "parent-ipc", "llm:parent:kv"),
        ),
        timeout_s=1,
        poll_interval_s=0.001,
        maximum_cross_component_skew_ns=1_000_000,
        max_revalidation_rounds=0,
    )
    return capture, ledger


def _install_protocol(monkeypatch, coherent_child_used: int = 90):
    def commit(ipc_name, *, capture_id, component_instance_id):
        return {"request_digest": f"request-{ipc_name}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        child = ipc_name == "child-ipc"
        base = 1_000_000 if child else 1_010_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{ipc_name}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 1_000,
                "physical_state": {
                    "component_instance_id": component_instance_id,
                    "budget": {
                        "actual_bytes": 100,
                        "desired_bytes": 100,
                        "in_shrink": False,
                    },
                    "memory": {
                        "used_bytes": coherent_child_used if child else 60
                    },
                    "queue": {
                        "running_count": 1,
                        "pending_count": 1 if child else 0,
                    },
                },
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(base_capture, "_protocol_client", lambda: (commit, wait))


def test_two_stage_capture_admits_one_coherent_no_action_sample(
    tmp_path: Path, monkeypatch
):
    _install_protocol(monkeypatch)
    capture, ledger = _capture(tmp_path, _physical_region())

    reference = capture.capture_if_target(
        completed_request_count=3,
        agent="investigator",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings=_bindings(),
        request_shape={"message_count": 3, "serialized_chars": 100},
    )

    assert reference is not None
    sampling = reference["state_stratified_sampling"]
    assert sampling["coherent_disposition"] == "ADMIT_NO_ACTION_COHORT"
    assert sampling["budget_action"] is None
    assert ledger.admitted_counts() == {"LOW_PREFIX": 1}
    assert len(list((tmp_path / "events").glob("*.observed.json"))) == 1

    assert (
        capture.capture_if_target(
            completed_request_count=4,
            agent="investigator",
            application_id="child-a",
            parent_application_id="parent-a",
            target_component_id="llm:child:kv",
            resource_scope_bindings=_bindings(child_count=3),
        )
        is None
    )
    assert len(ledger.snapshot()["launches"]) == 1


def test_coherent_revalidation_miss_consumes_launch_without_filling_bin(
    tmp_path: Path, monkeypatch
):
    _install_protocol(monkeypatch, coherent_child_used=90)
    capture, ledger = _capture(tmp_path, _physical_region(maximum_child_used=0.85))
    capture.cheap_reader.read = lambda: (
        {
            **_CheapReader().read()[0],
            "child_used_fraction": 0.84,
        },
        "cheap-digest",
        {},
    )

    reference = capture.capture_if_target(
        completed_request_count=3,
        agent="investigator",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings=_bindings(),
    )

    assert reference is not None
    assert (
        reference["state_stratified_sampling"]["coherent_disposition"]
        == "OUTSIDE_PHYSICAL_STRATUM"
    )
    assert ledger.admitted_counts() == {}
    launch = ledger.snapshot()["launches"]["launch-test"]
    assert launch["state"] == "COHERENT_MISS_NO_ACTION"
    assert launch["budget_action"] is None
