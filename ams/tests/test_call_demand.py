import json

from ams import AMSCallHooks, read_component_demand_summary
from ams.call_demand import read_component_demand_summary_or_empty


def test_component_call_publishes_only_aggregate_successor_mass(tmp_path):
    path = tmp_path / "demand.json"
    hooks = AMSCallHooks(path, ("embedder", "vector-index"))
    hooks.flush()

    hooks.enter(
        root_id="secret-root-a",
        call_id="secret-call-a",
        component_ids=("embedder", "vector-index"),
    )
    hooks.enter(
        root_id="secret-root-a",
        call_id="secret-call-b",
        component_ids=("embedder", "vector-index"),
    )
    hooks.flush()

    embedder = read_component_demand_summary(path, "embedder")
    assert embedder["materialized_call_count"] == 2
    assert embedder["successor_root_count"] == 1
    assert embedder["announced_call_count"] == 2
    assert embedder["completed_call_count"] == 0
    serialized = path.read_text(encoding="utf-8")
    assert "secret-root-a" not in serialized
    assert "secret-call-a" not in serialized

    hooks.exit(root_id="secret-root-a", call_id="secret-call-a")
    hooks.exit(root_id="secret-root-a", call_id="secret-call-b")
    hooks.close()
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final["components"]["embedder"]["successor_root_count"] == 0
    assert final["components"]["embedder"]["completed_call_count"] == 2


def test_logical_retrieval_call_updates_both_weight_components(tmp_path):
    path = tmp_path / "demand.json"
    hooks = AMSCallHooks(path, ("embedder", "vector-index"))
    with hooks.component_call(root_id="r", call_id="c"):
        hooks.flush()
        for component in ("embedder", "vector-index"):
            row = read_component_demand_summary(path, component)
            assert row["successor_root_count"] == 1
    hooks.close()


def test_missing_program_journal_is_an_empty_os_only_cut(tmp_path):
    row = read_component_demand_summary_or_empty(
        tmp_path / "not-published.json", "arbitrary-component"
    )
    assert row["component_instance_id"] == "arbitrary-component"
    assert row["successor_root_count"] == 0
    assert row["semantic_generation"] == 0


def test_live_route_publishes_reachability_and_causal_hit_rate(tmp_path):
    path = tmp_path / "demand.json"
    hooks = AMSCallHooks(path, ("embedder", "vector-index"))

    with hooks.program_route(root_id="private-root-a"):
        hooks.flush()
        row = read_component_demand_summary(path, "embedder")
        assert row["reachable_root_count"] == 1
        assert row["route_started_root_count"] == 1
        assert row["route_completed_root_count"] == 0
        with hooks.component_call(root_id="private-root-a", call_id="private-call"):
            pass
        hooks.flush()
        row = read_component_demand_summary(path, "embedder")
        assert row["route_hit_root_count"] == 1
        assert row["route_completed_hit_root_count"] == 0

    hooks.flush()
    row = read_component_demand_summary(path, "embedder")
    assert row["reachable_root_count"] == 0
    assert row["route_completed_root_count"] == 1
    assert row["route_hit_root_count"] == 1
    assert row["route_completed_hit_root_count"] == 1
    assert "private-root-a" not in path.read_text(encoding="utf-8")
    hooks.close()


def test_completed_route_without_call_is_a_causal_miss(tmp_path):
    path = tmp_path / "demand.json"
    hooks = AMSCallHooks(path, ("embedder",))

    with hooks.program_route(root_id="root-without-call"):
        pass
    hooks.flush()

    row = read_component_demand_summary(path, "embedder")
    assert row["route_completed_root_count"] == 1
    assert row["route_hit_root_count"] == 0
    assert row["route_completed_hit_root_count"] == 0
    hooks.close()


def test_route_lifetime_summary_separates_live_censoring_from_completed_work(
    tmp_path,
):
    path = tmp_path / "demand.json"
    hooks = AMSCallHooks(path, ("vector-index",))
    hooks.enter_route(root_id="private-root")
    for call in ("first", "second"):
        with hooks.component_call(
            root_id="private-root",
            call_id=call,
            component_ids=("vector-index",),
        ):
            pass
    hooks.flush()

    live = read_component_demand_summary(path, "vector-index")
    assert live["active_hit_root_count"] == 1
    assert live["active_route_call_count"] == 2
    assert live["completed_route_call_count"] == 0
    assert live["route_lifetime_counters_present"] is True

    hooks.exit_route(root_id="private-root")
    hooks.flush()
    completed = read_component_demand_summary(path, "vector-index")
    assert completed["active_hit_root_count"] == 0
    assert completed["active_route_call_count"] == 0
    assert completed["completed_route_call_count"] == 2
    assert completed["completed_route_call_square_sum"] == 4
    assert "private-root" not in path.read_text(encoding="utf-8")
    hooks.close()
