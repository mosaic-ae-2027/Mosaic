from dataclasses import dataclass
import json
from types import SimpleNamespace

from gmm.types import BudgetDomain
from orchestration import component_provider_controller as controller


def test_execution_semantic_context_uses_only_unmaterialized_live_roots(tmp_path):
    path = tmp_path / "demand.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "ams.component-demand-summary.v1",
                "semantic_generation": 9,
                "components": {
                    "execution": {
                        "materialized_call_count": 3,
                        "successor_root_count": 3,
                        "reachable_root_count": 10,
                        "route_started_root_count": 12,
                        "route_completed_root_count": 2,
                        "route_hit_root_count": 11,
                        "route_completed_hit_root_count": 2,
                    }
                },
                "raw_root_ids_exposed": False,
                "raw_call_ids_exposed": False,
            }
        )
    )

    context = controller._execution_semantic_context(path, "execution")

    assert context.semantic_epoch == 9
    assert 0.0 <= context.serialized_successor_work.lower
    assert context.serialized_successor_work.upper <= 7.0
    assert context.serialized_successor_work.upper > 0.0


@dataclass(frozen=True)
class _Observation:
    budget_bytes: int


@dataclass
class _Provider:
    component_instance_id: str
    budget: int
    domain: BudgetDomain
    minimum_service_budget: int = 0

    def sample(self, *, observed_at_monotonic_ns):
        assert observed_at_monotonic_ns > 0
        return _Observation(self.budget)

    def get_budget_domain(self):
        return self.domain

    def get_minimum_service_budget_bytes(self):
        return self.minimum_service_budget


class _HoldPolicy:
    def observe(self, *, expected_cost_shadow, arm, **_kwargs):
        allocation = expected_cost_shadow[
            {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}[arm]
        ]
        incumbent = allocation["authorized_candidate_id"]
        return SimpleNamespace(
            action_candidate_id=None,
            incumbent_candidate_id=incumbent,
            to_mapping=lambda: {
                "status": "RECEDING_HOLD",
                "action_candidate_id": None,
            },
        )

    def mark_action_committed(self, **_kwargs):
        raise AssertionError("hold policy cannot commit an action")

    def mark_action_rejected(self):
        raise AssertionError("hold policy cannot reject an action")


def test_online_shell_uses_existing_policy_and_holds_control(monkeypatch, tmp_path):
    providers = (
        _Provider("dense", 10, BudgetDomain(0, 20, discrete_points_bytes=(0, 10, 20))),
        _Provider("sparse", 20, BudgetDomain(0, 30, quantum_bytes=10)),
    )

    def evaluate(candidates, observed_providers, intents, **_kwargs):
        assert observed_providers == providers
        assert intents == ()
        return {
            "available": True,
            "ours_full": {"authorized_candidate_id": "control"},
        }

    monkeypatch.setattr(controller, "evaluate_component_quote_providers", evaluate)
    output = tmp_path / "controller.json"
    result = controller.control(
        providers=providers,
        runtime_adapter=object(),
        pool_budget_bytes=30,
        output_path=output,
        control_interval_seconds=0.001,
        timeout_seconds=1.0,
        maximum_ticks=1,
        receding_policy=_HoldPolicy(),
    )

    assert result["valid"] is True
    assert result["decisions"][0]["status"] == "HOLD"
    assert result["policy_core"] == (
        "EXISTING_OURS_OS_OURS_FULL_RECEDING_EXPECTED_COST"
    )
    assert result["actuation_arm"] == "ours_full"
    assert result["native_component_state_exposed"] is False
    assert output.is_file()


def test_online_shell_can_actuate_os_ablation_without_a_second_policy(
    monkeypatch, tmp_path
):
    providers = (
        _Provider("dense", 10, BudgetDomain(0, 20, discrete_points_bytes=(0, 10, 20))),
        _Provider("sparse", 20, BudgetDomain(0, 30, quantum_bytes=10)),
    )

    def evaluate(candidates, observed_providers, intents, **_kwargs):
        assert observed_providers == providers
        return {
            "available": True,
            "ours_os": {"authorized_candidate_id": "control"},
            "ours_full": {"authorized_candidate_id": "candidate-0"},
        }

    monkeypatch.setattr(controller, "evaluate_component_quote_providers", evaluate)
    result = controller.control(
        providers=providers,
        runtime_adapter=object(),
        pool_budget_bytes=30,
        output_path=tmp_path / "controller.json",
        control_interval_seconds=0.001,
        timeout_seconds=1.0,
        actuation_arm="ours_os",
        maximum_ticks=1,
        receding_policy=_HoldPolicy(),
    )

    assert result["valid"] is True
    assert result["actuation_arm"] == "ours_os"
    assert result["decisions"][0]["status"] == "HOLD"


def test_online_shell_adds_exact_opaque_service_floor_candidate(
    monkeypatch, tmp_path
):
    providers = (
        _Provider(
            "receiver",
            20,
            BudgetDomain(0, 100, quantum_bytes=10),
            minimum_service_budget=67,
        ),
        _Provider("donor", 80, BudgetDomain(0, 100, quantum_bytes=10)),
    )

    def evaluate(candidates, observed_providers, intents, **_kwargs):
        assert observed_providers == providers
        assert intents == ()
        exact = [
            candidate
            for candidate in candidates
            if candidate.receiver_component_id == "receiver"
            and candidate.by_component["receiver"] == 70
        ]
        assert len(exact) == 1
        return {
            "available": True,
            "ours_full": {"authorized_candidate_id": "control"},
        }

    monkeypatch.setattr(controller, "evaluate_component_quote_providers", evaluate)
    result = controller.control(
        providers=providers,
        runtime_adapter=object(),
        pool_budget_bytes=100,
        output_path=tmp_path / "controller.json",
        control_interval_seconds=0.001,
        timeout_seconds=1.0,
        maximum_ticks=1,
        receding_policy=_HoldPolicy(),
    )

    assert result["decisions"][0]["minimum_service_budgets"] == {
        "donor": 0,
        "receiver": 67,
    }


def test_append_journal_keeps_all_ticks_before_bounded_live_reports(monkeypatch, tmp_path):
    providers = (
        _Provider("dense", 10, BudgetDomain(0, 20, discrete_points_bytes=(0, 10, 20))),
        _Provider("sparse", 20, BudgetDomain(0, 30, quantum_bytes=10)),
    )
    monkeypatch.setattr(controller, "evaluate_component_quote_providers", lambda *_args, **_kwargs: {
        "available": True, "ours_full": {"authorized_candidate_id": "control"},
    })
    journal = tmp_path / "decisions.jsonl"
    reports = []
    original_write = controller.atomic_write_json
    def write(path, payload):
        persisted = [json.loads(line) for line in journal.read_text().splitlines()]
        assert len(persisted) == payload["decision_count"]
        assert [row["tick"] for row in persisted] == list(range(1, len(persisted) + 1))
        reports.append((payload["decisions_complete"], len(payload["decisions"]), payload["decision_count"]))
        original_write(path, payload)
    monkeypatch.setattr(controller, "atomic_write_json", write)
    result = controller.control(
        providers=providers, runtime_adapter=object(), pool_budget_bytes=30,
        output_path=tmp_path / "controller.json", decision_journal_path=journal,
        control_interval_seconds=0.001, timeout_seconds=2.0, maximum_ticks=12,
        receding_policy=_HoldPolicy(),
    )
    assert result["valid"] is True
    assert reports[-2] == (False, 8, 12)
    assert reports[-1] == (True, 12, 12)
    assert all(length <= 8 for complete, length, _count in reports if not complete)
    assert json.loads((tmp_path / "controller.json").read_text())["decisions_complete"] is True


def test_closed_startup_gate_does_not_prime_policy_or_actuate(monkeypatch, tmp_path):
    providers = (_Provider("dense", 10, BudgetDomain(0, 20, quantum_bytes=10)),)
    monkeypatch.setattr(controller, "evaluate_component_quote_providers", lambda *_args, **_kwargs: {
        "available": True, "ours_full": {"authorized_candidate_id": "control"},
    })
    class Policy(_HoldPolicy):
        calls = 0
        def observe(self, **kwargs):
            self.calls += 1
            return super().observe(**kwargs)
    policy = Policy()
    gate = iter((False, True))
    result = controller.control(
        providers=providers, runtime_adapter=object(), pool_budget_bytes=20,
        output_path=tmp_path / "controller.json", control_interval_seconds=0.001,
        timeout_seconds=1, maximum_ticks=2, receding_policy=policy,
        actuation_gate=lambda: next(gate),
    )
    assert [row["status"] for row in result["decisions"]] == ["STARTUP_SHADOW_ONLY", "HOLD"]
    assert policy.calls == 1
    assert "receding_decision" not in result["decisions"][0]
