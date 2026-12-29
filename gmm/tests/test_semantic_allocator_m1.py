"""Conformance tests for the non-actuating AME M1 exact allocator."""

import ast
import inspect
from pathlib import Path

import pytest

from gmm.semantic import (
    AllocatorError,
    CandidateDisposition,
    CandidateResponseEnvelope,
    CandidateVector,
    ContinuationState,
    EffectNode,
    EstimateFeasibility,
    ExactShadowAllocator,
    MatchedResponseSample,
    RequestContext,
    SemanticCutStore,
    SemanticEvent,
    ShadowPreference,
    TransitionCoverage,
    ValueStatus,
    compile_cut,
)


def _compiled(*roots):
    store = SemanticCutStore()
    sequence = 0
    for root_id, weight, effect_mapping in roots:
        context = RequestContext(
            problem_id="problem:%s" % root_id,
            root_id=root_id,
            continuation_id="%s:caller" % root_id,
            semantic_epoch=0,
            root_weight=weight,
        )
        sequence += 1
        store.ingest(SemanticEvent.root_open("%s:open" % root_id, sequence, context))
        sequence += 1
        store.ingest(
            SemanticEvent.continuation_state_change(
                "%s:live" % root_id,
                sequence,
                context,
                ContinuationState.RUNNING,
            )
        )
        sequence += 1
        store.ingest(
            SemanticEvent.root_effect(
                "%s:effect" % root_id,
                sequence,
                context,
                EffectNode.from_mapping(effect_mapping),
            )
        )
    return compile_cut(store.capture_cut("allocator-cut"))


def _vector(candidate_id, llm_budget):
    return CandidateVector.create(
        candidate_id,
        {
            "llm:parent": {
                "budget_bytes": llm_budget,
                "placement": "GPU",
                "kv_pages": llm_budget // 1024,
            },
            "embedder:e5": {
                "budget_bytes": 2 * 1024,
                "placement": "CPU_CUDA_WARM",
            },
        },
    )


def _envelope(
    compiled,
    vector,
    member_values,
    root_delays=None,
    *,
    feasibility=EstimateFeasibility.FEASIBLE,
    scenario_id="scenario:0",
    profile_block_id="profile:0",
    probability=1.0,
    state="physical:0",
    member_ready_at=None,
):
    samples = ()
    if feasibility is EstimateFeasibility.FEASIBLE:
        samples = (
            MatchedResponseSample.create(
                scenario_id=scenario_id,
                profile_block_id=profile_block_id,
                probability=probability,
                member_response_ms=member_values,
                root_transition_delay_ms=(
                    {root.root_id: 0.0 for root in compiled.roots}
                    if root_delays is None
                    else root_delays
                ),
                member_ready_at_ms=member_ready_at,
            ),
        )
    return CandidateResponseEnvelope(
        estimate_id="estimate:%s" % vector.candidate_id,
        compiled_cut_digest=compiled.digest,
        vector=vector,
        physical_state_digest=state,
        response_catalog_digest="catalog:v1",
        feasibility=feasibility,
        proof_class=(
            "ADMITTED_EMPIRICAL_CELL"
            if feasibility is EstimateFeasibility.FEASIBLE
            else "HARD_INPUT_FLOOR"
        ),
        uncertainty_kind=(
            "NONE"
            if feasibility is not EstimateFeasibility.UNKNOWN
            else "EPISTEMIC_RESPONSE"
        ),
        reason="fixture",
        samples=samples,
    )


def test_candidate_digest_identifies_physical_vector_not_label():
    first = _vector("first-label", 6144)
    second = _vector("second-label", 6144)
    assert first.digest == second.digest
    assert first.to_mapping()["candidate_id"] != second.to_mapping()["candidate_id"]


def test_all_slack_counterexample_changes_flat_ranking_not_root_ranking():
    compiled = _compiled(
        (
            "root-all",
            1.0,
            {
                "op": "all",
                "children": [
                    {"op": "stage", "component_class": "LLM"},
                    {"op": "stage", "component_class": "LLM"},
                ],
            },
        )
    )
    slow, fast = [member.factor_id for member in compiled.members]
    current = _vector("current", 6144)
    shift = _vector("shift-to-noncritical-branch", 5120)
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(compiled, current, {slow: 100.0, fast: 20.0}),
            _envelope(
                compiled,
                shift,
                {slow: 100.0, fast: 1.0},
                {"root-all": 5.0},
            ),
        ),
    )
    scores = {score.candidate_id: score for score in result.scores}
    assert scores["current"].expected_objective_ms == pytest.approx(100.0)
    assert scores["shift-to-noncritical-branch"].expected_objective_ms == pytest.approx(
        105.0
    )
    assert 100.0 + 20.0 > 100.0 + 1.0 + 5.0  # forbidden flat ranking
    assert result.preference is ShadowPreference.CURRENT_BEST_ADMITTED
    assert result.best_admitted_vector_digest == current.digest


def test_heterogeneous_seq_is_composed_before_root_weighting():
    compiled = _compiled(
        (
            "rag-root",
            2.0,
            {
                "op": "seq",
                "children": [
                    {"op": "stage", "component_class": "LLM"},
                    {"op": "stage", "component_class": "Embedder"},
                    {"op": "stage", "component_class": "Faiss"},
                    {"op": "stage", "component_class": "LLM"},
                ],
            },
        )
    )
    values = dict(zip((member.factor_id for member in compiled.members), (10, 2, 3, 5)))
    current = _vector("current", 6144)
    score = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(_envelope(compiled, current, values),),
    ).best_score
    assert score is not None
    assert score.expected_progress_ms == pytest.approx(40.0)
    assert dict(score.per_root_expected_completion_ms)["rag-root"] == pytest.approx(20.0)


def test_root_weight_and_vector_transition_delay_are_each_applied_once():
    compiled = _compiled(
        (
            "root-all",
            2.0,
            {
                "op": "all",
                "children": [
                    {"op": "stage", "component_class": "LLM"},
                    {"op": "stage", "component_class": "LLM"},
                ],
            },
        ),
        ("root-faiss", 3.0, {"op": "stage", "component_class": "Faiss"}),
    )
    values = {
        compiled.roots[0].members[0].factor_id: 10.0,
        compiled.roots[0].members[1].factor_id: 20.0,
        compiled.roots[1].members[0].factor_id: 5.0,
    }
    current = _vector("current", 6144)
    score = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(
                compiled,
                current,
                values,
                {"root-all": 1.0, "root-faiss": 2.0},
            ),
        ),
    ).best_score
    assert score is not None
    assert score.expected_progress_ms == pytest.approx(2 * 20 + 3 * 5)
    assert score.expected_transition_delay_ms == pytest.approx(2 * 1 + 3 * 2)
    assert score.expected_objective_ms == pytest.approx(63.0)


def test_all_hides_shared_component_readiness_behind_critical_branch_slack():
    compiled = _compiled(
        (
            "root-all",
            1.0,
            {
                "op": "all",
                "children": [
                    {"op": "stage", "component_class": "LLM"},
                    {"op": "stage", "component_class": "Embedder"},
                ],
            },
        )
    )
    llm, embedder = [member.factor_id for member in compiled.members]
    current = _vector("current", 6144)
    score = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(
                compiled,
                current,
                {llm: 100.0, embedder: 1.0},
                member_ready_at={llm: 0.0, embedder: 50.0},
            ),
        ),
    ).best_score

    assert score is not None
    assert score.expected_progress_ms == pytest.approx(100.0)
    assert score.expected_transition_delay_ms == pytest.approx(0.0)
    assert score.expected_objective_ms == pytest.approx(100.0)


def test_seq_reuses_one_component_readiness_barrier_without_double_charge():
    compiled = _compiled(
        (
            "root-seq",
            1.0,
            {
                "op": "seq",
                "children": [
                    {"op": "stage", "component_class": "Embedder"},
                    {"op": "stage", "component_class": "Embedder"},
                ],
            },
        )
    )
    first, second = [member.factor_id for member in compiled.members]
    current = _vector("current", 6144)
    score = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(
                compiled,
                current,
                {first: 1.0, second: 1.0},
                member_ready_at={first: 50.0, second: 50.0},
            ),
        ),
    ).best_score

    assert score is not None
    assert score.expected_progress_ms == pytest.approx(2.0)
    assert score.expected_transition_delay_ms == pytest.approx(50.0)
    assert score.expected_objective_ms == pytest.approx(52.0)


def test_forecast_only_factor_cannot_be_scored_as_exact_response():
    compiled = _compiled(
        (
            "future-root",
            1.0,
            {
                "op": "stage",
                "component_class": "Faiss",
                "value_status": ValueStatus.DISTRIBUTION.value,
                "materialized": False,
            },
        )
    )
    current = _vector("current", 6144)
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(
                compiled,
                current,
                {compiled.members[0].factor_id: 1.0},
            ),
        ),
    )
    assert result.preference is ShadowPreference.NO_ADMITTED_CURRENT
    assert result.best_admitted_vector_digest is None
    assert result.scores[0].disposition is CandidateDisposition.UNKNOWN
    assert "FACTOR_WITHOUT_RESPONSE_AUTHORITY" in result.scores[0].reasons


def test_horizon_admitted_distribution_can_change_value_not_liveness():
    compiled = _compiled(
        (
            "future-root",
            1.0,
            {
                "op": "stage",
                "component_class": "LLM[parent]",
                "value_status": ValueStatus.DISTRIBUTION.value,
                "materialized": False,
                "horizon_admitted": True,
            },
        )
    )
    current = _vector("current", 6144)
    factor = compiled.members[0]
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(compiled, current, {factor.factor_id: 7.0}),
        ),
    )

    assert result.best_score is not None
    assert result.best_score.expected_objective_ms == pytest.approx(7.0)
    assert factor.materialized is False
    assert factor.horizon_admitted is True
    assert factor.response_value_admissible is True
    assert compiled.roots[0].protected_continuations == ("future-root:caller",)


def test_unmatched_profile_support_fails_closed_without_hiding_known_best():
    compiled = _compiled(
        ("root", 1.0, {"op": "stage", "component_class": "LLM"}),
    )
    factor = compiled.members[0].factor_id
    current = _vector("current", 6144)
    unmatched = _vector("unmatched", 5120)
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(compiled, current, {factor: 10.0}),
            _envelope(
                compiled,
                unmatched,
                {factor: 1.0},
                profile_block_id="different-profile",
            ),
        ),
    )
    scores = {score.candidate_id: score for score in result.scores}
    assert scores["unmatched"].disposition is CandidateDisposition.UNKNOWN
    assert "UNMATCHED_SCENARIO_PROFILE_SUPPORT" in scores["unmatched"].reasons
    assert result.enumeration_complete is False
    assert result.complete_over_declared_lattice is False
    assert result.best_admitted_vector_digest == current.digest


def test_infeasible_candidate_is_filtered_before_response_comparison():
    compiled = _compiled(
        ("root", 1.0, {"op": "stage", "component_class": "LLM"}),
    )
    factor = compiled.members[0].factor_id
    current = _vector("current", 6144)
    too_small = _vector("too-small", 1024)
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(compiled, current, {factor: 10.0}),
            _envelope(
                compiled,
                too_small,
                {},
                feasibility=EstimateFeasibility.INFEASIBLE,
            ),
        ),
    )
    scores = {score.candidate_id: score for score in result.scores}
    assert scores["too-small"].disposition is CandidateDisposition.INFEASIBLE
    assert scores["too-small"].expected_objective_ms is None
    assert result.enumeration_complete is True
    assert result.complete_over_declared_lattice is True


def test_missing_joined_transition_terminal_blocks_full_objective_claim():
    compiled = _compiled(
        ("root", 1.0, {"op": "stage", "component_class": "LLM"}),
    )
    factor = compiled.members[0].factor_id
    current = _vector("current", 6144)
    alternative = _vector("response-only-alternative", 5120)
    response_only = _envelope(compiled, alternative, {factor: 1.0})
    response_only = CandidateResponseEnvelope(
        estimate_id=response_only.estimate_id,
        compiled_cut_digest=response_only.compiled_cut_digest,
        vector=response_only.vector,
        physical_state_digest=response_only.physical_state_digest,
        response_catalog_digest=response_only.response_catalog_digest,
        feasibility=response_only.feasibility,
        proof_class=response_only.proof_class,
        uncertainty_kind=response_only.uncertainty_kind,
        transition_coverage=TransitionCoverage.UNKNOWN,
        transition_reason="canonical donor shrink terminal missing",
        samples=response_only.samples,
    )
    result = ExactShadowAllocator().evaluate(
        compiled,
        current_vector_digest=current.digest,
        envelopes=(
            _envelope(compiled, current, {factor: 10.0}),
            response_only,
        ),
    )
    scores = {score.candidate_id: score for score in result.scores}
    assert scores["response-only-alternative"].disposition is CandidateDisposition.UNKNOWN
    assert "TRANSITION_RESPONSE_GAP" in scores["response-only-alternative"].reasons
    assert result.best_admitted_vector_digest == current.digest
    assert result.complete_over_declared_lattice is False


def test_shadow_allocator_has_no_connector_or_actuation_authority():
    module_path = Path(inspect.getfile(ExactShadowAllocator))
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
    assert set(inspect.signature(ExactShadowAllocator).parameters) == set()
    assert set(inspect.signature(ExactShadowAllocator.evaluate).parameters) == {
        "self",
        "compiled_cut",
        "current_vector_digest",
        "envelopes",
    }


def test_duplicate_physical_vector_is_not_enumerated_twice():
    compiled = _compiled(
        ("root", 1.0, {"op": "stage", "component_class": "LLM"}),
    )
    factor = compiled.members[0].factor_id
    first = _vector("first", 6144)
    alias = _vector("alias", 6144)
    with pytest.raises(AllocatorError, match="duplicate candidate vector digest"):
        ExactShadowAllocator().evaluate(
            compiled,
            current_vector_digest=first.digest,
            envelopes=(
                _envelope(compiled, first, {factor: 10.0}),
                _envelope(compiled, alias, {factor: 10.0}),
            ),
        )
