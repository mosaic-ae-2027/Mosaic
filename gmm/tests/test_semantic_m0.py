"""Conformance tests for the read-only AME semantic M0 core."""

import inspect
import json

import pytest

from gmm.semantic import (
    ContinuationState,
    EffectNode,
    RequestContext,
    SemanticCoreService,
    SemanticCutStore,
    SemanticError,
    SemanticEvent,
    SemanticEventDraft,
    ValueStatus,
    compile_cut,
)


def _context(epoch=0, continuation="parent", weight=1.0):
    return RequestContext(
        problem_id="problem-1",
        root_id="root-1",
        continuation_id=continuation,
        semantic_epoch=epoch,
        root_weight=weight,
    )


def _open_store(effect, state=ContinuationState.SUSPENDED_LIVE):
    store = SemanticCutStore()
    context = _context()
    store.ingest(SemanticEvent.root_open("e1", 1, context))
    store.ingest(
        SemanticEvent.continuation_state_change("e2", 2, context, state)
    )
    store.ingest(SemanticEvent.root_effect("e3", 3, context, effect))
    return store


def test_nested_join_composes_recursively_and_counts_one_root():
    effect = EffectNode.from_mapping(
        {
            "op": "all",
            "children": [
                {
                    "op": "any",
                    "children": [
                        {"op": "stage", "stage_id": "a"},
                        {"op": "stage", "stage_id": "b"},
                    ],
                },
                {"op": "stage", "stage_id": "c"},
            ],
        }
    )
    compiled = compile_cut(_open_store(effect).capture_cut("cut-1"))
    assert len(compiled.roots) == 1
    assert len(compiled.members) == 3
    samples = {
        "root-1:0.0": [1.0],
        "root-1:0.1": [100.0],
        "root-1:1": [10.0],
    }
    assert compiled.roots[0].compose(samples) == (10.0,)


def test_latent_suffix_is_composable_but_has_no_exact_response_authority():
    effect = EffectNode.from_mapping(
        {
            "op": "seq",
            "children": [
                {"op": "stage", "component_class": "LLM"},
                {"op": "stage", "component_class": "Faiss"},
            ],
        },
        default_value_status=ValueStatus.DISTRIBUTION,
        default_materialized=False,
    )
    root = compile_cut(_open_store(effect).capture_cut("latent-cut")).roots[0]
    assert root.compose(
        {member.factor_id: [2.0] for member in root.members}
    ) == (4.0,)
    assert all(not member.response_value_admissible for member in root.members)
    assert root.protected_continuations == ("parent",)
    assert root.release_authorized_continuations == ()


def test_materialized_distribution_is_estimable_but_does_not_release_live_state():
    effect = EffectNode.from_mapping(
        {
            "op": "stage",
            "component_class": "LLM",
            "operation_class": "agent.generate",
            "value_status": "DISTRIBUTION",
            "materialized": True,
            "control_shape": {
                "prompt_tokens": 4096,
                "requested_generation_bound": 1024,
            },
        }
    )
    root = compile_cut(_open_store(effect).capture_cut("llm-distribution")).roots[0]
    assert root.members[0].response_value_admissible is True
    assert root.members[0].value_status is ValueStatus.DISTRIBUTION
    assert root.protected_continuations == ("parent",)
    assert root.release_authorized_continuations == ()


def test_horizon_admitted_suffix_is_estimable_without_becoming_materialized():
    effect = EffectNode.from_mapping(
        {
            "op": "stage",
            "component_class": "LLM[parent]",
            "operation_class": "opencode.parent.resume_after_child",
            "value_status": "DISTRIBUTION",
            "materialized": False,
            "horizon_admitted": True,
        }
    )
    root = compile_cut(_open_store(effect).capture_cut("admitted-horizon")).roots[0]
    member = root.members[0]

    assert member.materialized is False
    assert member.horizon_admitted is True
    assert member.response_value_admissible is True
    assert member.value_status is ValueStatus.DISTRIBUTION
    assert root.protected_continuations == ("parent",)
    assert root.release_authorized_continuations == ()


@pytest.mark.parametrize(
    "materialized,value_status",
    [(True, "DISTRIBUTION"), (False, "EXACT"), (False, "UNKNOWN")],
)
def test_horizon_admission_rejects_invalid_provenance(materialized, value_status):
    with pytest.raises(SemanticError):
        EffectNode.from_mapping(
            {
                "op": "stage",
                "component_class": "LLM[parent]",
                "value_status": value_status,
                "materialized": materialized,
                "horizon_admitted": True,
            }
        )


def test_any_loser_remains_protected_until_cleanup_terminal():
    effect = EffectNode.from_mapping(
        {
            "op": "any",
            "children": [
                {
                    "op": "stage",
                    "stage_id": "winner",
                    "continuation_id": "winner",
                },
                {
                    "op": "stage",
                    "stage_id": "loser",
                    "continuation_id": "loser",
                },
            ],
        }
    )
    store = SemanticCutStore()
    parent = _context()
    winner = _context(continuation="winner")
    loser = _context(continuation="loser")
    store.ingest(SemanticEvent.root_open("e1", 1, parent))
    store.ingest(
        SemanticEvent.continuation_state_change(
            "e2", 2, winner, ContinuationState.RUNNING
        )
    )
    store.ingest(
        SemanticEvent.continuation_state_change(
            "e3", 3, loser, ContinuationState.CANCEL_PENDING
        )
    )
    store.ingest(SemanticEvent.root_effect("e4", 4, parent, effect))
    before = compile_cut(store.capture_cut("before-cleanup")).roots[0]
    assert "loser" in before.protected_continuations
    assert "loser" not in before.release_authorized_continuations

    cleanup_context = _context(epoch=1, continuation="loser")
    store.ingest(
        SemanticEvent.continuation_state_change(
            "e5", 5, cleanup_context, ContinuationState.DEAD
        )
    )
    refined = EffectNode.from_mapping(
        {
            "op": "stage",
            "stage_id": "winner",
            "continuation_id": "winner",
        }
    )
    parent_epoch_1 = _context(epoch=1)
    store.ingest(SemanticEvent.root_effect("e6", 6, parent_epoch_1, refined))
    after = compile_cut(store.capture_cut("after-cleanup")).roots[0]
    assert "loser" in after.release_authorized_continuations
    assert all(member.continuation_id != "loser" for member in after.members)


def test_dead_continuation_cannot_remain_as_an_active_factor():
    effect = EffectNode.from_mapping(
        {
            "op": "stage",
            "stage_id": "stale",
            "continuation_id": "parent",
        }
    )
    store = _open_store(effect, state=ContinuationState.DEAD)
    with pytest.raises(SemanticError, match="DEAD continuation"):
        compile_cut(store.capture_cut("stale-cut"))


def test_store_rejects_sequence_gaps_epoch_regression_and_weight_drift():
    store = SemanticCutStore()
    store.ingest(SemanticEvent.root_open("e1", 1, _context(epoch=2)))
    with pytest.raises(SemanticError, match="sequence gap"):
        store.ingest(
            SemanticEvent.continuation_state_change(
                "e3", 3, _context(epoch=2), ContinuationState.READY
            )
        )
    with pytest.raises(SemanticError, match="moved backwards"):
        store.ingest(
            SemanticEvent.continuation_state_change(
                "e2", 2, _context(epoch=1), ContinuationState.READY
            )
        )
    with pytest.raises(SemanticError, match="root_weight changed"):
        store.ingest(
            SemanticEvent.continuation_state_change(
                "e2b", 2, _context(epoch=2, weight=2.0), ContinuationState.READY
            )
        )


def test_effect_source_round_trip_digest_is_lossless():
    source = {
        "op": "seq",
        "operation_class": "rag.retrieve_wave",
        "children": [
            {
                "op": "stage",
                "component_class": "Embedder",
                "request_shape": {"qbatch": 2, "padded_token_length": 16},
            },
            {
                "op": "stage",
                "component_class": "Faiss",
                "request_shape": {"qbatch": 2, "nprobe": 512, "top_k": 5},
            },
        ],
    }
    effect = EffectNode.from_mapping(source)
    assert effect.to_mapping() == source
    assert EffectNode.from_mapping(effect.to_mapping()).source_digest == effect.source_digest

    member = compile_cut(_open_store(effect).capture_cut("shape-cut")).members[0]
    assert member.effect_payload["request_shape"] == {
        "qbatch": 2,
        "padded_token_length": 16,
    }
    assert member.join_path == ("seq[0]",)
    assert len(member.join_path_digest) == 64


def test_same_cut_snapshot_is_deterministic():
    effect = EffectNode.from_mapping(
        {"op": "stage", "component_class": "LLM"}
    )
    store = _open_store(effect)
    first = store.capture_cut("stable-cut")
    second = store.capture_cut("stable-cut")
    assert first == second
    assert compile_cut(first) == compile_cut(second)


def test_append_only_service_logs_validated_events_and_compiled_cut(tmp_path):
    effect = EffectNode.from_mapping(
        {
            "op": "stage",
            "component_class": "LLM",
            "operation_class": "agent.resume",
            "continuation_id": "parent",
        }
    )
    context = _context()
    trace_path = tmp_path / "semantic.jsonl"
    with SemanticCoreService(trace_path=trace_path) as service:
        service.ingest(SemanticEvent.root_open("e1", 1, context))
        service.ingest(
            SemanticEvent.continuation_state_change(
                "e2", 2, context, ContinuationState.SUSPENDED_LIVE
            )
        )
        service.ingest(SemanticEvent.root_effect("e3", 3, context, effect))
        compiled = service.capture_and_compile("live-cut")
    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert [record["record_type"] for record in records] == [
        "EVENT",
        "EVENT",
        "EVENT",
        "CUT",
    ]
    assert [record["record_sequence"] for record in records] == [1, 2, 3, 4]
    assert records[-1]["payload"]["compiled_cut"]["digest"] == compiled.digest
    assert all(len(record["payload_digest"]) == 64 for record in records)

    replay = SemanticCutStore()
    for record in records:
        if record["record_type"] == "EVENT":
            replay.ingest(SemanticEvent.from_mapping(record["payload"]))
    replayed = compile_cut(replay.capture_cut("live-cut"))
    assert replayed.digest == compiled.digest


def test_service_constructor_exposes_no_actuation_authority():
    parameters = inspect.signature(SemanticCoreService).parameters
    assert "registry" not in parameters
    assert "connector" not in parameters
    assert "budget_applier" not in parameters
    assert "executor" not in parameters


def test_multi_producer_ingress_assigns_global_order_and_deduplicates(tmp_path):
    trace_path = tmp_path / "ingress.jsonl"
    service = SemanticCoreService(trace_path=trace_path)
    context = _context()
    opened = SemanticEventDraft.root_open("open", "rag-client", 1, context)
    accepted_open = service.submit(opened)
    accepted_retry = service.submit(
        SemanticEventDraft.from_mapping(opened.to_mapping())
    )
    assert accepted_retry == accepted_open

    effect = EffectNode.from_mapping(
        {
            "op": "seq",
            "children": [
                {"op": "stage", "component_class": "Embedder"},
                {"op": "stage", "component_class": "Faiss"},
            ],
        }
    )
    accepted_effect = service.submit(
        SemanticEventDraft.root_effect(
            "effect", "retrieval-server", 1, context, effect
        )
    )
    assert accepted_open.sequence == 1
    assert accepted_effect.sequence == 2
    assert service.store.event_high_watermark == 2

    with pytest.raises(SemanticError, match="producer sequence gap"):
        service.submit(
            SemanticEventDraft.continuation_state_change(
                "gap",
                "rag-client",
                3,
                context,
                ContinuationState.READY,
            )
        )
    conflicting = SemanticEventDraft.root_close(
        "open", "rag-client", 2, context
    )
    with pytest.raises(SemanticError, match="conflicting retry"):
        service.submit(conflicting)
    service.close()

    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert len(records) == 2
    assert [row["payload"]["sequence"] for row in records] == [1, 2]
    assert [row["payload"]["producer_id"] for row in records] == [
        "rag-client",
        "retrieval-server",
    ]
