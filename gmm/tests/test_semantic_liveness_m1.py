from __future__ import annotations

import pytest

from gmm.semantic import (
    CompiledCut,
    CompiledExpression,
    CompiledRoot,
    EffectOp,
    ResourceScopeBinding,
    SemanticError,
    compile_component_leases,
)


def _root(root_id, protected=(), released=()):
    return CompiledRoot(
        root_id=root_id,
        semantic_epoch=1,
        root_weight=1.0,
        expression=CompiledExpression(
            op=EffectOp.FIXED, fixed_duration_ms=0
        ),
        members=(),
        protected_continuations=tuple(protected),
        release_authorized_continuations=tuple(released),
        digest=f"digest-{root_id}",
    )


def _cut(*roots):
    return CompiledCut(
        cut_id="cut",
        source_cut_digest="source",
        roots=tuple(roots),
        members=(),
        digest="compiled-cut",
    )


def test_c1_children_quiescent_while_parent_remains_protected() -> None:
    cut = _cut(_root("r", protected=("parent",), released=("c1", "c2")))
    leases = compile_component_leases(
        cut,
        [
            ResourceScopeBinding("r", "parent", "llm8", "parent-kv"),
            ResourceScopeBinding("r", "c1", "llm4", "child-kv-1"),
            ResourceScopeBinding("r", "c2", "llm4", "child-kv-2"),
        ],
        covered_component_instance_ids=("llm8", "llm4"),
    )
    by_component = {
        item.component_instance_id: item for item in leases.components
    }

    assert by_component["llm4"].component_retirement_authorized is True
    assert by_component["llm4"].protected_scope_ids == ()
    assert by_component["llm8"].component_retirement_authorized is False
    assert by_component["llm8"].protected_scope_ids == ("parent-kv",)


def test_shared_scope_stays_protected_until_last_root_releases() -> None:
    cut = _cut(
        _root("r1", protected=("live",)),
        _root("r2", released=("dead",)),
    )
    leases = compile_component_leases(
        cut,
        [
            ResourceScopeBinding("r1", "live", "faiss", "shared-index"),
            ResourceScopeBinding("r2", "dead", "faiss", "shared-index"),
        ],
        covered_component_instance_ids=("faiss",),
    )
    state = leases.components[0]

    assert state.protected_scope_ids == ("shared-index",)
    assert state.release_authorized_scope_ids == ()
    assert state.component_quiescent is False
    assert state.component_retirement_authorized is False


def test_incomplete_cut_binding_fails_closed() -> None:
    cut = _cut(_root("r", protected=("bound", "missing")))

    with pytest.raises(SemanticError, match="unbound continuations"):
        compile_component_leases(
            cut,
            [ResourceScopeBinding("r", "bound", "embedder", "model")],
            covered_component_instance_ids=("embedder",),
        )
