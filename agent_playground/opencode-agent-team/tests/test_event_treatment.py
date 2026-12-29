from __future__ import annotations

from pathlib import Path

import pytest

from opencode_agent_team.event_treatment import (
    EventTreatmentError,
    EventTreatmentFailed,
    FileEventTreatmentWaiter,
    commit_event_treatment_terminal,
    validate_event_treatment_terminal,
)


def _terminal(**updates):
    value = {
        "schema_version": "ame.opencode-event-treatment-terminal.v1",
        "run_id": "f1-test",
        "capture_id": "capture-4",
        "event_state_digest": "state-4",
        "candidate_id": "P56_C104",
        "assignment_digest": "assignment",
        "terminal_status": "NO_ACTION_CONFIRMED",
        "action_kind": "NO_ACTION",
        "no_budget_command": True,
        "component_terminals": [],
        "budget_generations_before": {"parent": 1, "child": 1},
        "budget_generations_after": {"parent": 1, "child": 1},
    }
    value.update(updates)
    return value


def test_no_action_terminal_is_immutable_and_waiter_validates_identity(tmp_path: Path):
    committed = commit_event_treatment_terminal(tmp_path, _terminal())
    waiter = FileEventTreatmentWaiter("f1-test", tmp_path, 1, 0.001)
    observed = waiter.wait(capture_id="capture-4", event_state_digest="state-4")

    assert observed["terminal_status"] == "NO_ACTION_CONFIRMED"
    assert observed["no_budget_command"] is True
    assert observed["terminal_digest"] == committed["terminal_digest"]
    with pytest.raises(EventTreatmentError, match="immutable"):
        commit_event_treatment_terminal(tmp_path, _terminal())


def test_active_terminal_requires_donor_then_receiver_strong_convergence(tmp_path: Path):
    components = [
        {
            "order": 1,
            "role": "donor",
            "component": "child",
            "terminal_status": "CONVERGED",
            "strong_terminal": True,
        },
        {
            "order": 2,
            "role": "receiver",
            "component": "parent",
            "terminal_status": "CONVERGED",
            "strong_terminal": True,
        },
    ]
    committed = commit_event_treatment_terminal(
        tmp_path,
        _terminal(
            candidate_id="P64_C96",
            terminal_status="ACTIVE_TRANSFER_CONVERGED",
            action_kind="ACTIVE_TRANSFER",
            no_budget_command=False,
            component_terminals=components,
        ),
    )
    validated = validate_event_treatment_terminal(
        committed,
        expected_run_id="f1-test",
        expected_capture_id="capture-4",
        expected_event_state_digest="state-4",
    )
    assert validated["component_terminals"][0]["role"] == "donor"

    broken = dict(committed)
    broken.pop("terminal_path")
    broken["component_terminals"] = list(reversed(components))
    broken.pop("terminal_digest")
    broken = commit_event_treatment_terminal(
        tmp_path / "broken",
        broken,
    )
    with pytest.raises(EventTreatmentError, match="donor-release"):
        validate_event_treatment_terminal(
            broken,
            expected_run_id="f1-test",
            expected_capture_id="capture-4",
            expected_event_state_digest="state-4",
        )


def test_failure_terminal_aborts_trigger_request(tmp_path: Path):
    commit_event_treatment_terminal(
        tmp_path,
        _terminal(
            terminal_status="PRE_ACTUATION_FAILED",
            action_kind="NO_ACTION",
            no_budget_command=True,
        ),
    )
    waiter = FileEventTreatmentWaiter("f1-test", tmp_path, 1, 0.001)
    with pytest.raises(EventTreatmentFailed, match="failed closed"):
        waiter.wait(capture_id="capture-4", event_state_digest="state-4")
