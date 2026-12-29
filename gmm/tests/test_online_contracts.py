import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from gmm.online.contracts import (
    BOUNDED,
    EXACT,
    FEASIBLE,
    BudgetQuoteCurve,
    BudgetQuoteError,
    ComponentBudgetQuote,
    GlobalBudgetCandidate,
    ObjectiveInterval,
    rank_global_budget_candidates,
)
from ams import SemanticResidencyIntent


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _quote(
    component: str,
    source: int,
    target: int,
    *,
    service: tuple[float, float],
    recovery: tuple[float, float] = (0.0, 0.0),
    transition: tuple[float, float] = (0.0, 0.0),
) -> ComponentBudgetQuote:
    return ComponentBudgetQuote(
        component_instance_id=component,
        source_budget_bytes=source,
        target_budget_bytes=target,
        service_debt=ObjectiveInterval(*service),
        recovery_debt=ObjectiveInterval(*recovery),
        transition_cost=ObjectiveInterval(*transition),
        feasibility=FEASIBLE,
        exactness=EXACT,
        confidence=0.95,
        semantic_epoch=7,
        physical_epoch="physical-11",
        private_effect_set_digest=_hash(f"{component}:{target}"),
    )


def _candidate(
    candidate_id: str,
    *,
    parent_target: int,
    child_target: int,
    parent_cost: tuple[float, float],
    child_cost: tuple[float, float],
) -> GlobalBudgetCandidate:
    return GlobalBudgetCandidate(
        candidate_id=candidate_id,
        pool_budget_bytes=200,
        reserve_bytes=0,
        quotes=(
            _quote("component-a", 100, parent_target, service=parent_cost),
            _quote("component-b", 100, child_target, service=child_cost),
        ),
    )


def _all_keys(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield str(key)
            yield from _all_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _all_keys(nested)


def test_semantic_intent_is_component_neutral_and_uses_opaque_scope_digest():
    intent = SemanticResidencyIntent(
        component_instance_id="component-a",
        opaque_scope_digest=_hash("scope-a"),
        lifecycle="SUSPENDED",
        return_class="MUST",
        frontier_relation="BLOCKS_FRONTIER",
        root_weight=1.0,
        semantic_epoch=3,
        confidence=1.0,
    )

    mapping = intent.to_mapping()
    assert mapping["opaque_scope_digest"] == _hash("scope-a")
    assert "scope_id" not in mapping
    assert set(mapping) == {
        "schema_version",
        "component_instance_id",
        "opaque_scope_digest",
        "lifecycle",
        "return_class",
        "frontier_relation",
        "root_weight",
        "semantic_epoch",
        "confidence",
        "attained_progress_ordinal",
    }


def test_budget_quote_round_trip_uses_a_closed_public_schema():
    quote = _quote(
        "component-a",
        100,
        90,
        service=(0.1, 0.2),
        recovery=(0.3, 0.5),
        transition=(0.01, 0.02),
    )
    mapping = quote.to_mapping()

    assert ComponentBudgetQuote.from_mapping(mapping) == quote
    assert mapping["quote_digest"] == quote.quote_digest
    assert mapping["side_effects"] is False

    leaked = copy.deepcopy(mapping)
    leaked["evicted_tokens"] = 4096
    with pytest.raises(BudgetQuoteError, match="closed schema"):
        ComponentBudgetQuote.from_mapping(leaked)


def test_public_quote_and_allocator_output_have_no_component_private_keys():
    current = _candidate(
        "control",
        parent_target=100,
        child_target=100,
        parent_cost=(5.0, 5.1),
        child_cost=(5.0, 5.1),
    )
    alternative = _candidate(
        "alternative",
        parent_target=120,
        child_target=80,
        parent_cost=(1.0, 1.1),
        child_cost=(1.0, 1.1),
    )
    result = rank_global_budget_candidates(
        (current, alternative), current_candidate_id="control"
    )
    mapping = result.to_mapping()
    forbidden_fragments = {
        "token",
        "prefix",
        "radix",
        "cluster",
        "model_layer",
        "recovery_class",
        "scope_id",
    }

    assert result.selected_candidate_id == "alternative"
    assert result.reason == "ROBUST_COMPONENT_NEUTRAL_QUOTE_DOMINANCE"
    for key in _all_keys(mapping):
        assert all(fragment not in key.lower() for fragment in forbidden_fragments)
    json.dumps(mapping, allow_nan=False)


def test_allocator_holds_current_when_cost_intervals_overlap():
    current = _candidate(
        "control",
        parent_target=100,
        child_target=100,
        parent_cost=(1.0, 2.0),
        child_cost=(1.0, 2.0),
    )
    alternative = _candidate(
        "alternative",
        parent_target=120,
        child_target=80,
        parent_cost=(0.5, 2.1),
        child_cost=(0.5, 2.1),
    )

    result = rank_global_budget_candidates(
        (current, alternative), current_candidate_id="control"
    )

    assert result.selected_candidate_id == "control"
    assert result.robust_winner_candidate_id is None
    assert result.reason == "OVERLAPPING_COST_INTERVALS_HOLD_CURRENT"


def test_quote_curve_binds_one_component_and_one_coherent_epoch():
    curve = BudgetQuoteCurve(
        component_instance_id="component-a",
        quotes=(
            _quote("component-a", 100, 90, service=(1.0, 2.0)),
            _quote("component-a", 100, 100, service=(0.0, 0.0)),
        ),
    )

    assert len(curve.curve_digest) == 64
    assert [item["target_budget_bytes"] for item in curve.to_mapping()["quotes"]] == [
        90,
        100,
    ]


def test_generic_allocator_module_has_no_component_implementation_imports():
    source = Path("gmm/gmm/online/contracts.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    assert all("kvcached" not in name.lower() for name in imports)
    assert all("faiss" not in name.lower() for name in imports)
    assert all("embed" not in name.lower() for name in imports)
    assert all("llm" not in name.lower() for name in imports)


def test_quote_digest_detects_mutation():
    mapping = _quote("component-a", 100, 90, service=(0.0, 0.0)).to_mapping()
    mutated = copy.deepcopy(mapping)
    mutated["confidence"] = 0.5

    with pytest.raises(BudgetQuoteError, match="digest mismatch"):
        ComponentBudgetQuote.from_mapping(mutated)


def test_component_private_objective_unit_is_rejected():
    with pytest.raises(BudgetQuoteError, match="component-neutral objective unit"):
        ObjectiveInterval(0.0, 1.0, unit="TOKENS")


def test_bounded_quote_is_valid_but_unknown_exactness_is_not():
    quote = _quote("component-a", 100, 100, service=(0.0, 1.0))
    bounded = ComponentBudgetQuote(
        **{
            **quote.__dict__,
            "exactness": BOUNDED,
        }
    )
    assert bounded.exactness == BOUNDED

    with pytest.raises(BudgetQuoteError, match="unknown exactness"):
        ComponentBudgetQuote(
            **{
                **quote.__dict__,
                "exactness": "UNKNOWN",
            }
        )
