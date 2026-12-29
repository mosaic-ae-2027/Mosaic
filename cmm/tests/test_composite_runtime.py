from dataclasses import dataclass

import pytest

from cmm.composite_runtime import (
    CompositeRuntimeTransactionAdapter,
    CompositeRuntimeTransactionAdapterError,
)
from gmm.online.transaction import ComponentTransitionBinding, EXACT


@dataclass
class _Adapter:
    components: tuple[str, ...]

    def __post_init__(self):
        self.captures = []
        self.commits = []

    def capture_transition_bindings(self, targets):
        self.captures.append(dict(targets))
        assert set(targets) == set(self.components)
        return {
            component: ComponentTransitionBinding(
                component_id=component,
                source_budget_bytes=10,
                target_budget_bytes=target,
                budget_generation=0,
                physical_epoch=f"epoch:{component}",
                feasibility=EXACT,
                action_certificate=("a" * 64 if target < 10 else None),
            )
            for component, target in targets.items()
        }

    def commit_budget(self, component, target, generation, decision):
        self.commits.append((component, target, generation, decision))
        return {"component_instance_id": component}

    def wait_budget(self, component, command):
        return {"component_instance_id": component, "command": command}

    def read_existing_command(self, component):
        return None

    def read_existing_terminal(self, component):
        return None


def test_composite_groups_one_capture_per_local_cmm_adapter():
    execution = _Adapter(("llm-a", "llm-b"))
    weights = _Adapter(("embedder", "vector-index"))
    composite = CompositeRuntimeTransactionAdapter(
        (
            (("llm-a", "llm-b"), execution),
            (("embedder", "vector-index"), weights),
        )
    )

    bindings = composite.capture_transition_bindings(
        {"llm-a": 8, "llm-b": 12, "embedder": 0, "vector-index": 20}
    )

    assert set(bindings) == {"llm-a", "llm-b", "embedder", "vector-index"}
    assert execution.captures == [{"llm-a": 8, "llm-b": 12}]
    assert weights.captures == [{"embedder": 0, "vector-index": 20}]
    composite.commit_budget("embedder", 0, 1, "decision")
    assert weights.commits == [("embedder", 0, 1, "decision")]
    assert execution.commits == []


def test_composite_rejects_missing_and_duplicate_ownership():
    adapter = _Adapter(("a",))
    with pytest.raises(CompositeRuntimeTransactionAdapterError):
        CompositeRuntimeTransactionAdapter(((("a",), adapter), (("a",), adapter)))
    composite = CompositeRuntimeTransactionAdapter(((("a",), adapter),))
    with pytest.raises(CompositeRuntimeTransactionAdapterError):
        composite.capture_transition_bindings({"b": 10})
