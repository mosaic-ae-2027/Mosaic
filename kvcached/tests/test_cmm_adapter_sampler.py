from kvcached.cmm_adapter.sampler import (
    OnlineCMMEndpoint,
    capture_online_cmm_state,
)
from experiments.ame.runtime_shadow_decision import canonical_digest


def _materialized():
    body = {"capture_id": "capture-1", "value": "semantic-cut"}
    return {**body, "materialized_digest": canonical_digest(body)}


def test_sampler_commits_all_requests_before_waiting_and_uses_one_deadline():
    calls = []

    def commit(ipc_name, **values):
        calls.append(("commit", ipc_name, values))
        return {"request_digest": f"request-{ipc_name}"}

    def wait(ipc_name, **values):
        calls.append(("wait", ipc_name, values))
        component = values["component_instance_id"]
        offset = 0 if component == "parent" else 10
        return {
            "status": "OBSERVED",
            "state_stamp": {
                "component_instance_id": component,
                "capture_started_monotonic_ns": 100 + offset,
                "capture_finished_monotonic_ns": 120 + offset,
            },
        }

    observed = capture_online_cmm_state(
        _materialized(),
        (
            OnlineCMMEndpoint("parent", "ipc-parent", "parent", (90, 100)),
            OnlineCMMEndpoint("child", "ipc-child", "child", (90, 100)),
        ),
        timeout_s=1,
        maximum_cross_component_skew_ms=1,
        commit=commit,
        wait=wait,
    )

    assert [item[0] for item in calls] == ["commit", "commit", "wait", "wait"]
    assert observed["skew_converged"] is True
    assert observed["cross_component_snapshot_skew_ns"] == 10
    assert observed["actuation"] is None
    body = {
        key: value for key, value in observed.items() if key != "event_state_digest"
    }
    assert observed["event_state_digest"] == canonical_digest(body)
