import json

import pytest

from ams.beacon import SemanticGenerationBeaconWriter
from ams.journal import AppendOnlyOnlineSemanticEpochJournal
from ams.publisher import build_publisher_config
from experiments.ame.tests.test_runtime_frontier_residency_intents import _binding, _state
from orchestration import hybrid_component_controller as hybrid


def fixture_cut(tmp_path, monkeypatch):
    publishers = []
    writers = []
    snapshots = [
        {"parent": [_binding("code-root", "p", "scope-p")],
         "child": [_binding("code-root", "c", "scope-c", parent="p", ordinal=7)]},
        {"search": [_binding("search-root", "s", "scope-s", next_request_obligation="MUST_RESUME_AFTER_TOOL")]},
    ]
    for index, snapshot in enumerate(snapshots):
        config = build_publisher_config(run_id=f"framework-{index}",
            semantic_journal_path=tmp_path / f"journal-{index}.json",
            generation_beacon_path=tmp_path / f"beacon-{index}", journal_storage="APPEND_ONLY_LATEST_V2")
        path = tmp_path / f"publisher-{index}.json"
        path.write_text(json.dumps(config))
        journal = AppendOnlyOnlineSemanticEpochJournal(tmp_path / f"journal-{index}.json", run_id=f"framework-{index}")
        journal.publish(semantic_generation=3, event_id=f"event-{index}", event_kind="REQUEST_COMPLETED",
                        resource_scope_bindings=snapshot, proxy_active_requests=[])
        writer = SemanticGenerationBeaconWriter(tmp_path / f"beacon-{index}")
        writer.write(3)
        writers.append(writer)
        publishers.append(path)
    states = {"parent": _state("parent"), "child": _state("child", running=(("code-root", "c"),)), "search": _state("search")}
    monkeypatch.setattr(hybrid, "commit_cmm_state_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(hybrid, "wait_cmm_state_terminal", lambda *args, **kwargs:
                        {"status": "OBSERVED", "state_stamp": states[kwargs["component_instance_id"]]})
    cut = hybrid.HybridPrivateExecutionCut(
        bindings=[{"component_id": c, "ipc_name": c, "submitted_generation_bound_tokens": 2048} for c in states],
        publisher_configs=publishers, recovery_priors={("test", "test", "test"): object()},
        demand_path=tmp_path / "demand.json", plan_directory=tmp_path / "plans")
    return cut, writers


def test_two_frameworks_compile_one_root_conserving_frontier(tmp_path, monkeypatch):
    cut, writers = fixture_cut(tmp_path, monkeypatch)
    try:
        report = cut.prepare()
        assert report["live_root_count"] == 2
        assert report["semantic_epoch"] == 6
        parent = [intent for intent in cut.contexts["parent"].intents if intent.component_instance_id == "parent"]
        assert len(parent) == 1
        assert parent[0].root_weight == 1.0
        assert parent[0].return_class == "MUST"
        assert parent[0].attained_progress_ordinal == 7
        assert {row["root_id"] for row in cut.contexts["search"].bindings} == {"search-root"}
        assert cut.contexts["parent"].semantic_epoch == cut.contexts["search"].semantic_epoch
        cut.validate()
    finally:
        for writer in writers:
            writer.close()


def test_either_framework_invalidates_the_whole_cut(tmp_path, monkeypatch):
    cut, writers = fixture_cut(tmp_path, monkeypatch)
    try:
        cut.prepare()
        writers[1].write(4)
        with pytest.raises(RuntimeError, match="changed"):
            cut.validate()
        with pytest.raises(RuntimeError, match="in flight"):
            cut.prepare()
    finally:
        for writer in writers:
            writer.close()


def test_semantic_change_during_physical_capture_is_rejected(tmp_path, monkeypatch):
    cut, writers = fixture_cut(tmp_path, monkeypatch)
    original = hybrid.wait_cmm_state_terminal
    def capture(*args, **kwargs):
        writers[0].write(4)
        return original(*args, **kwargs)
    monkeypatch.setattr(hybrid, "wait_cmm_state_terminal", capture)
    try:
        with pytest.raises(RuntimeError, match="changed during state capture"):
            cut.prepare()
        assert cut.contexts == {}
    finally:
        for writer in writers:
            writer.close()


def test_actuation_waits_for_published_shared_monotonic_origin(tmp_path, monkeypatch):
    path = tmp_path / "t0.json"
    monkeypatch.setattr(hybrid.time, "monotonic_ns", lambda: 50)
    assert hybrid.arrival_origin_reached(path) is False
    path.write_text(json.dumps({"monotonic_ns": 51, "unix_s": 0}))
    assert hybrid.arrival_origin_reached(path) is False
    path.write_text(json.dumps({"monotonic_ns": 50, "unix_s": 999999999999}))
    assert hybrid.arrival_origin_reached(path) is True


def _priced_move_shadow(*, move_cost, preferred="move"):
    # The full quote cost includes both service and transition costs.
    quotes = {
        "control": {"a": {"source_budget_bytes": 50, "target_budget_bytes": 50},
                    "b": {"source_budget_bytes": 50, "target_budget_bytes": 50}},
        "move": {"a": {"source_budget_bytes": 50, "target_budget_bytes": 40},
                 "b": {"source_budget_bytes": 50, "target_budget_bytes": 60}},
    }
    scores = [{"candidate_id": "control", "expected_total_seconds": 10.0,
               "movement_bytes": 0, "admitted": True},
              {"candidate_id": "move", "expected_total_seconds": move_cost,
               "movement_bytes": 20, "admitted": True}]
    return {"ours_full": {"current_candidate_id": "control", "preferred_candidate_id": preferred,
                          "authorized_candidate_id": preferred, "scores": scores},
            "component_quotes": {"OURS_FULL": quotes}, "transition_upper_seconds": 0.0}


def test_priced_profitable_move_has_no_second_fixed_setup_floor():
    from gmm.online.policy import RecedingExpectedCostPolicy
    value = _priced_move_shadow(move_cost=9.0)  # 1 second net of component costs
    value["ours_full"]["authorized_candidate_id"] = "control"  # uncertain probe still needs stable cuts
    old = RecedingExpectedCostPolicy(required_stable_cuts=2, minimum_dwell_seconds=6,
        transition_mean_seconds=5, maximum_evidence_gap_seconds=10,
        action_projection=hybrid.CONFIDENCE_BOUNDED_BYTE_PROBE)
    policy = hybrid.hybrid_receding_policy()
    for tick in (1, 2):
        kwargs = {"tick": tick, "observed_at_monotonic_ns": tick * 3_000_000_000,
                  "expected_cost_shadow": value, "arm": "OURS_FULL"}
        assert old.observe(**kwargs).action_candidate_id is None
        decision = policy.observe(**kwargs)
        if tick == 1:
            assert decision.action_candidate_id is None
    assert decision.action_candidate_id == "move"
    assert decision.expected_improvement_seconds == 1.0


def test_component_transition_cost_still_blocks_an_unprofitable_move():
    value = _priced_move_shadow(move_cost=12.0, preferred="control")
    policy = hybrid.hybrid_receding_policy()
    for tick in (1, 2, 3):
        decision = policy.observe(tick=tick, observed_at_monotonic_ns=tick*3_000_000_000,
                                  expected_cost_shadow=value, arm="OURS_FULL")
        assert decision.action_candidate_id is None


def test_priced_move_still_requires_fresh_evidence():
    value = _priced_move_shadow(move_cost=9.0)
    value["ours_full"]["authorized_candidate_id"] = "control"
    policy = hybrid.hybrid_receding_policy()
    for tick, stamp in ((1, 1_000_000_000), (2, 20_000_000_000)):
        decision = policy.observe(tick=tick, observed_at_monotonic_ns=stamp,
                                  expected_cost_shadow=value, arm="OURS_FULL")
        assert decision.action_candidate_id is None
