"""Conformance tests for the M1 CMM-response join boundary."""

import ast
import inspect
from pathlib import Path

import pytest

from gmm.semantic import (
    CandidateDisposition,
    CandidateEnvelopeJoiner,
    CandidateVector,
    ComponentEstimateRequest,
    ComponentEstimateTerminal,
    ComponentResponseSample,
    ContinuationState,
    EffectNode,
    EstimateFeasibility,
    EstimatorError,
    ExactShadowAllocator,
    RequestContext,
    SemanticCutStore,
    SemanticEvent,
    TransitionCoverage,
    TransitionResponseSample,
    VectorTransitionEstimate,
    compile_cut,
)


def _compiled(materialized=True):
    context = RequestContext(
        problem_id="rag:fixture",
        root_id="rag-root",
        continuation_id="caller",
        semantic_epoch=0,
    )
    store = SemanticCutStore()
    store.ingest(SemanticEvent.root_open("open", 1, context))
    store.ingest(
        SemanticEvent.continuation_state_change(
            "live", 2, context, ContinuationState.RUNNING
        )
    )
    effect = EffectNode.from_mapping(
        {
            "op": "seq",
            "children": [
                {"op": "stage", "component_class": "LLM"},
                {"op": "stage", "component_class": "Embedder"},
                {"op": "stage", "component_class": "Faiss"},
                {"op": "stage", "component_class": "LLM"},
            ],
            "materialized": materialized,
            "value_status": "EXACT" if materialized else "DISTRIBUTION",
        }
    )
    store.ingest(SemanticEvent.root_effect("effect", 3, context, effect))
    return compile_cut(store.capture_cut("rag-cut"))


def _vector(candidate_id="current", llm_budget=6144):
    return CandidateVector.create(
        candidate_id,
        {
            "llm:0": {"budget_bytes": llm_budget, "placement": "GPU"},
            "embedder:0": {"budget_bytes": 2048, "placement": "GPU"},
            "faiss:0": {"budget_bytes": 4096, "placement": "GPU_CPU_ELASTIC"},
        },
    )


def _request(compiled, vector, component_id, component_class):
    return ComponentEstimateRequest.create(
        estimate_id="estimate:%s" % component_id,
        compiled_cut=compiled,
        vector=vector,
        component_instance_id=component_id,
        component_class=component_class,
        state_stamp_digest="state:%s" % component_id,
        catalog_binding_digest="catalog:%s:v1" % component_id,
        members=[
            member
            for member in compiled.members
            if member.component_class == component_class
        ],
    )


def _terminal(request, values_by_block, profile_ids=("p0", "p1")):
    samples = tuple(
        ComponentResponseSample.create(
            scenario_id="scenario:0",
            profile_block_id=profile_id,
            probability=0.5,
            member_response_ms=values,
        )
        for profile_id, values in zip(profile_ids, values_by_block)
    )
    return ComponentEstimateTerminal.from_request(
        request,
        feasibility=EstimateFeasibility.FEASIBLE,
        proof_class="ADMITTED_EMPIRICAL_CELL",
        uncertainty_kind="NONE",
        samples=samples,
    )


def _transition(
    compiled,
    vector,
    coverage=TransitionCoverage.ACCOUNTED,
    component_ready_at=None,
):
    samples = ()
    feasibility = EstimateFeasibility.UNKNOWN
    if coverage is TransitionCoverage.ACCOUNTED:
        feasibility = EstimateFeasibility.FEASIBLE
        samples = (
            TransitionResponseSample.create(
                scenario_id="scenario:0",
                profile_block_id="p0",
                probability=0.5,
                root_transition_delay_ms={"rag-root": 1.0},
                component_ready_at_ms=component_ready_at,
            ),
            TransitionResponseSample.create(
                scenario_id="scenario:0",
                profile_block_id="p1",
                probability=0.5,
                root_transition_delay_ms={"rag-root": 2.0},
                component_ready_at_ms=component_ready_at,
            ),
        )
    return VectorTransitionEstimate(
        estimate_id="transition:%s" % vector.candidate_id,
        compiled_cut_digest=compiled.digest,
        candidate_vector_digest=vector.digest,
        source_state_stamp_digest="global-state:0",
        catalog_binding_digest="transition-catalog:v1",
        transition_plan_digest="release-before-grow:v1",
        feasibility=feasibility,
        coverage=coverage,
        reason="missing canonical shrink terminal" if not samples else "accounted",
        samples=samples,
    )


def _component_terminals(compiled, vector, embed_profiles=("p0", "p1")):
    llm = _request(compiled, vector, "llm:0", "LLM")
    embedder = _request(compiled, vector, "embedder:0", "Embedder")
    faiss = _request(compiled, vector, "faiss:0", "Faiss")
    llm_ids = [member.factor_id for member in llm.members]
    embed_id = embedder.members[0].factor_id
    faiss_id = faiss.members[0].factor_id
    return (
        _terminal(
            llm,
            ({llm_ids[0]: 10.0, llm_ids[1]: 5.0}, {llm_ids[0]: 20.0, llm_ids[1]: 10.0}),
        ),
        _terminal(embedder, ({embed_id: 2.0}, {embed_id: 4.0}), embed_profiles),
        _terminal(faiss, ({faiss_id: 3.0}, {faiss_id: 6.0})),
    )


def test_three_component_member_vectors_join_and_score_one_root():
    compiled = _compiled()
    vector = _vector()
    envelope = CandidateEnvelopeJoiner().join(
        compiled,
        vector,
        component_terminals=_component_terminals(compiled, vector),
        transition=_transition(compiled, vector),
    )
    assert envelope.feasibility is EstimateFeasibility.FEASIBLE
    assert envelope.transition_coverage is TransitionCoverage.ACCOUNTED
    assert len(envelope.samples) == 2
    assert all(
        set(sample.member_response_ms) == {member.factor_id for member in compiled.members}
        for sample in envelope.samples
    )

    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=vector.digest,
        envelopes=(envelope,),
    )
    score = result.best_score
    assert score is not None
    assert score.expected_progress_ms == pytest.approx((20.0 + 40.0) / 2)
    assert score.expected_transition_delay_ms == pytest.approx(1.5)
    assert score.expected_objective_ms == pytest.approx(31.5)


def test_component_readiness_is_lowered_only_to_owned_factor_members():
    compiled = _compiled()
    vector = _vector()
    envelope = CandidateEnvelopeJoiner().join(
        compiled,
        vector,
        component_terminals=_component_terminals(compiled, vector),
        transition=_transition(
            compiled,
            vector,
            component_ready_at={"embedder:0": 50.0},
        ),
    )

    llm_members = [
        member.factor_id
        for member in compiled.members
        if member.component_class == "LLM"
    ]
    embedder_member = next(
        member.factor_id
        for member in compiled.members
        if member.component_class == "Embedder"
    )
    faiss_member = next(
        member.factor_id
        for member in compiled.members
        if member.component_class == "Faiss"
    )
    for sample in envelope.samples:
        assert sample.member_ready_at_ms[embedder_member] == 50.0
        assert sample.member_ready_at_ms[faiss_member] == 0.0
        assert all(sample.member_ready_at_ms[item] == 0.0 for item in llm_members)

    score = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=vector.digest,
        envelopes=(envelope,),
    ).best_score
    assert score is not None
    # SEQ LLM(10/20) hides the first part of the 50-ms embedder transition.
    assert score.expected_progress_ms == pytest.approx(30.0)
    assert score.expected_transition_delay_ms == pytest.approx(36.5)
    assert score.expected_objective_ms == pytest.approx(66.5)


def test_unmatched_component_profile_blocks_become_unknown():
    compiled = _compiled()
    vector = _vector()
    envelope = CandidateEnvelopeJoiner().join(
        compiled,
        vector,
        component_terminals=_component_terminals(
            compiled, vector, embed_profiles=("different-0", "different-1")
        ),
        transition=_transition(compiled, vector),
    )
    assert envelope.feasibility is EstimateFeasibility.UNKNOWN
    assert envelope.reason == "UNMATCHED_COMPONENT_SAMPLE_SUPPORT"
    assert not envelope.samples


def test_unknown_transition_preserves_response_evidence_but_blocks_allocator():
    compiled = _compiled()
    vector = _vector()
    envelope = CandidateEnvelopeJoiner().join(
        compiled,
        vector,
        component_terminals=_component_terminals(compiled, vector),
        transition=_transition(compiled, vector, TransitionCoverage.UNKNOWN),
    )
    assert envelope.feasibility is EstimateFeasibility.FEASIBLE
    assert envelope.transition_coverage is TransitionCoverage.UNKNOWN
    assert len(envelope.samples) == 2
    assert all(not sample.root_transition_delay_ms for sample in envelope.samples)

    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=vector.digest,
        envelopes=(envelope,),
    )
    assert result.best_admitted_vector_digest is None
    assert result.scores[0].disposition is CandidateDisposition.UNKNOWN
    assert "TRANSITION_RESPONSE_GAP" in result.scores[0].reasons


def test_infeasible_component_filters_whole_candidate_before_cost():
    compiled = _compiled()
    vector = _vector()
    terminals = list(_component_terminals(compiled, vector))
    embed_request = _request(compiled, vector, "embedder:0", "Embedder")
    terminals[1] = ComponentEstimateTerminal.from_request(
        embed_request,
        feasibility=EstimateFeasibility.INFEASIBLE,
        proof_class="HARD_INPUT_FLOOR",
        uncertainty_kind="NONE",
        reason="model does not fit",
    )
    envelope = CandidateEnvelopeJoiner().join(
        compiled,
        vector,
        component_terminals=terminals,
        transition=_transition(compiled, vector),
    )
    assert envelope.feasibility is EstimateFeasibility.INFEASIBLE
    assert not envelope.samples


def test_request_rejects_forecast_only_factor_response_authority():
    compiled = _compiled(materialized=False)
    vector = _vector()
    with pytest.raises(EstimatorError, match="no response-estimation authority"):
        _request(compiled, vector, "llm:0", "LLM")


def test_joiner_rejects_candidate_identity_drift():
    compiled = _compiled()
    first = _vector("first", 6144)
    second = _vector("second", 5120)
    with pytest.raises(EstimatorError, match="candidate-vector digest mismatch"):
        CandidateEnvelopeJoiner().join(
            compiled,
            second,
            component_terminals=_component_terminals(compiled, first),
            transition=_transition(compiled, first),
        )


def test_estimator_boundary_has_no_connector_or_actuation_symbol():
    module_path = Path(inspect.getfile(CandidateEnvelopeJoiner))
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imports = []
    symbols = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(("." * node.level) + (node.module or ""))
        elif isinstance(node, ast.Name):
            symbols.add(node.id)
        elif isinstance(node, ast.Attribute):
            symbols.add(node.attr)
    assert not any(
        fragment in name
        for name in imports
        for fragment in ("connector", "manager", "runtime_scaling", "orchestrator")
    )
    assert not symbols.intersection(
        {"RuntimeScalingDecision", "set_memory_budget", "apply_component_target"}
    )
