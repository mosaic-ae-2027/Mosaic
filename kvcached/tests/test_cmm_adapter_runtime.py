from __future__ import annotations

import pytest

import kvcached.cmm_adapter.runtime as runtime
from kvcached.cmm_adapter.runtime import (
    KVCachedComponentBinding,
    KVCachedRuntimeAdapter,
    KVCachedRuntimeAdapterError,
)


def _terminal(component: str, budget: int = 100):
    return {
        "component_instance_id": component,
        "terminal_status": "CONVERGED",
        "strong_terminal": True,
        "requested_total_bytes": budget,
        "applied_budget_generation": 1,
        "terminal_digest": f"terminal-{component}",
    }


def _donor_stamp(component: str, target: int):
    return {
        "component_instance_id": component,
        "physical_state_digest": f"state-{component}",
        "physical_state": {
            "budget": {
                "desired_bytes": 100,
                "actual_bytes": 100,
                "applied_budget_generation": 1,
            }
        },
        "candidate_shrink_previews": [
            {
                "target_budget_bytes": target,
                "source_state_digest": f"state-{component}",
                "status": "NOOP",
                "public_phys": {
                    "complete_scan": True,
                    "requires_running_request_retraction": False,
                    "requested_reclaim_pages": 0,
                    "selected_page_count": 0,
                    "affected_group_count": 0,
                    "displaced_unique_tokens": 0,
                },
            }
        ],
    }


def _adapter():
    return KVCachedRuntimeAdapter(
        (
            KVCachedComponentBinding("donor", "ipc-donor"),
            KVCachedComponentBinding("receiver", "ipc-receiver"),
        ),
        semantic_epoch=3,
        capture_id_prefix="test",
    )


def test_revalidation_requests_scheduler_state_only_from_donors(monkeypatch):
    commits = []
    monkeypatch.setattr(
        runtime,
        "read_budget_terminal",
        lambda ipc: _terminal(ipc.removeprefix("ipc-")),
    )
    monkeypatch.setattr(
        runtime,
        "commit_cmm_state_request",
        lambda ipc, **kwargs: commits.append((ipc, kwargs)),
    )
    monkeypatch.setattr(
        runtime,
        "wait_cmm_state_terminal",
        lambda ipc, **kwargs: {
            "status": "OBSERVED",
            "state_stamp": _donor_stamp("donor", 80),
        },
    )

    bindings = _adapter().capture_transition_bindings(
        {"donor": 80, "receiver": 120}
    )

    assert [ipc for ipc, _ in commits] == ["ipc-donor"]
    assert bindings["donor"].action_certificate is not None
    assert bindings["receiver"].action_certificate is None
    assert bindings["receiver"].source_budget_bytes == 100


def test_revalidation_fails_before_scheduler_work_on_unresolved_budget(monkeypatch):
    commits = []
    monkeypatch.setattr(
        runtime,
        "read_budget_terminal",
        lambda _ipc: {"terminal_status": "FAILED", "strong_terminal": False},
    )
    monkeypatch.setattr(
        runtime,
        "commit_cmm_state_request",
        lambda *args, **kwargs: commits.append((args, kwargs)),
    )

    try:
        _adapter().capture_transition_bindings({"donor": 80, "receiver": 120})
    except KVCachedRuntimeAdapterError as exc:
        assert "not converged" in str(exc)
    else:
        raise AssertionError("unresolved component budget was accepted")
    assert commits == []


def test_transition_progress_lowers_anonymous_shared_stall(monkeypatch):
    class _Command:
        def to_mapping(self):
            return {"command_digest": "digest"}

    samples = iter(
        (
            {
                "completion_count": 10,
                "outstanding_work": 20,
                "expected_rate": 2.0,
            },
            {
                "completion_count": 11,
                "outstanding_work": 19,
                "expected_rate": 2.0,
            },
        )
    )
    observed = []
    adapter = KVCachedRuntimeAdapter(
        (KVCachedComponentBinding("receiver", "ipc-receiver"),),
        semantic_epoch=3,
        capture_id_prefix="test",
        transition_observers={"receiver": observed.append},
        transition_progress_probes={"receiver": lambda: next(samples)},
    )
    monkeypatch.setattr(runtime, "commit_budget_command", lambda *a, **k: _Command())

    adapter.commit_budget("receiver", 120, 2, "decision")
    adapter.observe_transition_terminal(
        "receiver",
        source_budget_bytes=100,
        target_budget_bytes=120,
        started_at_monotonic_ns=1_000_000_000,
        finished_at_monotonic_ns=3_000_000_000,
    )

    assert len(observed) == 1
    # At 2 work/s, four completions were expected during the two-second
    # transition; one completed, so the anonymous shared stall is 75%.
    assert observed[0].shared_execution_stall_fraction == 0.75


def test_adapter_rebinds_authorized_semantic_epoch():
    adapter = _adapter()

    adapter.semantic_epoch = 7

    assert adapter.semantic_epoch == 7


def test_action_progress_certificate_lowers_private_relief_breakpoint():
    adapter = _adapter()
    stamps = {
        component: {
            "physical_state_digest": f"digest-{component}",
            "physical_state": {
                "budget": {"actual_bytes": 100},
                "service_progress": {
                    "status": "CAPACITY_CONSTRAINED",
                    "minimum_service_budget_bytes": 130,
                    "pending_work_count": 2,
                    "admission_relief_frontier": {
                        "live_paused_root_count": 2,
                        "points": [
                            {
                                "target_budget_bytes": 110,
                                "additional_admissible_root_count": 1,
                            }
                        ],
                    },
                },
            },
        }
        for component in ("donor", "receiver")
    }

    certificates = adapter.certify_action_progress(
        source_budgets={"donor": 100, "receiver": 100},
        target_budgets={"donor": 90, "receiver": 110},
        state_stamps=stamps,
    )

    assert len(certificates) == 1
    assert certificates[0].component_instance_id == "receiver"
    assert certificates[0].material_service_breakpoint_crossed is True
    assert certificates[0].next_service_breakpoint_progress_fraction == 1.0
    assert certificates[0].relieved_waiting_fraction_lower == 0.5
    assert certificates[0].to_public_mapping()["native_capacity_exposed"] is False


def test_action_progress_reports_waiting_demand_before_breakpoint():
    adapter = KVCachedRuntimeAdapter(
        (KVCachedComponentBinding("receiver", "ipc-receiver"),),
        semantic_epoch=9,
        capture_id_prefix="test",
    )
    stamp = {
        "physical_state_digest": "digest-receiver",
        "physical_state": {
            "budget": {"actual_bytes": 100},
            "service_progress": {
                "status": "CAPACITY_CONSTRAINED",
                "minimum_service_budget_bytes": 130,
                "pending_work_count": 1,
                "admission_relief_frontier": {
                    "live_paused_root_count": 1,
                    "points": [
                        {
                            "target_budget_bytes": 130,
                            "additional_admissible_root_count": 1,
                        }
                    ],
                },
            },
        },
    }
    certificate = adapter.certify_action_progress(
        source_budgets={"receiver": 100},
        target_budgets={"receiver": 110},
        state_stamps={"receiver": stamp},
    )[0]
    assert certificate.material_service_breakpoint_crossed is False
    assert certificate.next_service_breakpoint_progress_fraction == pytest.approx(
        1.0 / 3.0
    )
    assert certificate.relieved_waiting_fraction_lower == 0.0
