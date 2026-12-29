from __future__ import annotations

from pathlib import Path

from experiments.ame.opencode_g2_admission_sampler import AtomicG2AdmissionLedger
from experiments.ame.opencode_state_stratified_sampler import (
    ClosedInterval,
    FeatureRegion,
    SemanticBin,
)
from opencode_agent_team import event_capture as base_capture
from opencode_agent_team.event_capture import CMMStateEndpoint
from opencode_agent_team.g2_state_stratified_event_capture import (
    G2StateStratifiedEventCapture,
)


def _bindings():
    return {
        "llm:parent:kv": [
            {
                "root_id": root,
                "application_continuation_id": f"parent-{root}",
                "backend_session_id": f"backend-parent-{root}",
                "application_role": "swe-lead",
                "parent_application_continuation_id": None,
                "materialized_request_count": 2,
            }
            for root in ("a", "b")
        ],
        "llm:child:kv": [
            {
                "root_id": root,
                "application_continuation_id": f"child-{root}",
                "backend_session_id": f"backend-child-{root}",
                "application_role": "investigator",
                "parent_application_continuation_id": f"parent-{root}",
                "materialized_request_count": 2,
            }
            for root in ("a", "b")
        ],
    }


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
        return features, "cheap", {"features": features}


class _Waiter:
    def __init__(self):
        self.calls = []

    def wait(self, *, capture_id, event_state_digest):
        self.calls.append((capture_id, event_state_digest))
        return {
            "candidate_id": "P56_C104",
            "terminal_status": "NO_ACTION_CONFIRMED",
            "terminal_digest": "treatment-terminal",
        }


def _region():
    return FeatureRegion.create(
        "phys",
        {
            "child_used_fraction": ClosedInterval(0.8, 1.0),
            "child_inflight_per_root": ClosedInterval(0.0, 1.0),
            "child_pending_per_root": ClosedInterval(0.0, 1.0),
            "child_running_per_root": ClosedInterval(0.0, 1.0),
            "parent_used_fraction": ClosedInterval(0.5, 1.0),
            "parent_inflight_per_root": ClosedInterval(0.0, 1.0),
            "parent_pending_per_root": ClosedInterval(0.0, 1.0),
            "parent_running_per_root": ClosedInterval(0.0, 1.0),
        },
    )


def _install_protocol(monkeypatch):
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
                    "memory": {"used_bytes": 90 if child else 60},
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


def test_G2_admission_is_candidate_blind_then_waits_for_treatment(
    tmp_path: Path, monkeypatch
):
    _install_protocol(monkeypatch)
    waiter = _Waiter()
    ledger = AtomicG2AdmissionLedger(
        tmp_path / "admission.json",
        experiment_id="g2",
        frozen_targets={"opaque-launch": "LOW_PREFIX"},
        maximum_attempts_per_cell=2,
    )
    capture = G2StateStratifiedEventCapture(
        attempt=0,
        G2_treatment_waiter=waiter,
        launch_id="opaque-launch",
        cohort_id="g2",
        root_id="a",
        root_scale=2,
        semantic_component_id="llm:child:kv",
        eligible_component_id="llm:child:kv",
        target_semantic_bin_id="LOW_PREFIX",
        physical_stratum=_region(),
        semantic_bins=(
            SemanticBin(
                "LOW_PREFIX",
                FeatureRegion.create(
                    "low",
                    {
                        "child_materialized_request_mean": ClosedInterval(1.5, 2.5),
                        "open_root_count": ClosedInterval(2, 2),
                    },
                ),
                independent_launch_quota=1,
            ),
        ),
        ledger=ledger,
        cheap_reader=_CheapReader(),
        screen_dir=tmp_path / "screens",
        sequence=-1,
        agent="__adaptive_g2__",
        output_dir=tmp_path / "events",
        components=(
            CMMStateEndpoint("child", "child-ipc", "llm:child:kv"),
            CMMStateEndpoint("parent", "parent-ipc", "llm:parent:kv"),
        ),
        timeout_s=1,
        poll_interval_s=0.001,
        maximum_cross_component_skew_ns=1_000_000,
        max_revalidation_rounds=0,
        treatment_waiter=None,
    )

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
    admission = reference["G2_state_stratified_admission"]
    assert admission["coherent_disposition"] == "ADMIT_RESPONSE_COHORT"
    assert admission["candidate_assignment_at_admission"] is None
    assert admission["budget_action_at_admission"] is None
    assert reference["actuation"]["candidate_id"] == "P56_C104"
    assert len(waiter.calls) == 1
    entry = next(iter(ledger.snapshot()["attempts"].values()))
    assert entry["state"] == "ADMITTED_RESPONSE"
    assert entry["candidate_assignment"] is None
    decision_path = Path(admission["decision_path"])
    decision = __import__("json").loads(decision_path.read_text())
    assert decision["semantic_projection"]["semantic_digest"] == decision[
        "semantic_digest"
    ]
    assert decision["candidate_assignment"] is None

