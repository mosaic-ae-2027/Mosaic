import copy

import pytest

from gmm.semantic import (
    CandidateVector,
    ComponentEstimateRequest,
    ComponentResponseSample,
    ContinuationState,
    EffectNode,
    EstimateFeasibility,
    EstimatorError,
    LLMProjectionEstimator,
    RequestContext,
    SemanticCutStore,
    SemanticEvent,
    compile_cut,
)


def _request():
    context = RequestContext(
        problem_id="opencode:test",
        root_id="root:test",
        continuation_id="child:test",
        semantic_epoch=7,
    )
    store = SemanticCutStore()
    store.ingest(SemanticEvent.root_open("open", 1, context))
    store.ingest(
        SemanticEvent.continuation_state_change(
            "live", 2, context, ContinuationState.RUNNING
        )
    )
    store.ingest(
        SemanticEvent.root_effect(
            "effect",
            3,
            context,
            EffectNode.from_mapping(
                {
                    "op": "stage",
                    "component_class": "LLM",
                    "materialized": True,
                    "value_status": "EXACT",
                }
            ),
        )
    )
    compiled = compile_cut(store.capture_cut("cut:test"))
    vector = CandidateVector.create(
        "candidate:test",
        {"llm:test": {"budget_bytes": 400, "placement": "GPU"}},
    )
    request = ComponentEstimateRequest.create(
        estimate_id="estimate:test",
        compiled_cut=compiled,
        vector=vector,
        component_instance_id="llm:test",
        component_class="LLM",
        state_stamp_digest="state:test",
        catalog_binding_digest="catalog:test",
        members=compiled.members,
    )
    return request


def _projection(request, *, feasibility="FEASIBLE", strong=True):
    proof = {
        "FEASIBLE": "BOUND_GUARANTEE",
        "INFEASIBLE": "HARD_INPUT_FLOOR",
        "UNKNOWN": "UNKNOWN",
    }[feasibility]
    return {
        "projection_scope": "SCORING_ONLY",
        "component_instance_id": request.component_instance_id,
        "candidate_vector_digest": request.candidate_vector_digest,
        "state_stamp_digest": request.state_stamp_digest,
        "catalog_binding_digest": request.catalog_binding_digest,
        "feasibility": feasibility,
        "proof_class": proof,
        "reason": "fixture",
        "strong_budget_terminal": strong,
        "actuation": None,
        "side_effects": False,
    }


def _sample(request):
    return ComponentResponseSample.create(
        scenario_id="scenario:test",
        profile_block_id="profile:test",
        probability=1.0,
        member_response_ms={request.members[0].factor_id: 12.5},
    )


def test_feasible_projection_requires_strong_source_and_bound_response_cell():
    request = _request()
    projection = _projection(request)
    estimator = LLMProjectionEstimator(
        projections_by_vector={request.candidate_vector_digest: projection},
        response_samples_by_vector={
            request.candidate_vector_digest: [_sample(request)]
        },
    )
    terminal = estimator.estimate(request)
    assert terminal.feasibility is EstimateFeasibility.FEASIBLE
    assert terminal.proof_class == "BOUND_GUARANTEE_WITH_BOUND_RESPONSE_CELL"
    assert terminal.samples[0].member_response_ms[request.members[0].factor_id] == 12.5


def test_feasible_local_observation_is_unknown_not_a_false_terminal():
    request = _request()
    estimator = LLMProjectionEstimator(
        projections_by_vector={
            request.candidate_vector_digest: _projection(request, strong=False)
        },
        response_samples_by_vector={
            request.candidate_vector_digest: [_sample(request)]
        },
    )
    terminal = estimator.estimate(request)
    assert terminal.feasibility is EstimateFeasibility.UNKNOWN
    assert terminal.reason == "SOURCE_BUDGET_GENERATION_NOT_CAUSALLY_BOUND"
    assert not terminal.samples


def test_hard_floor_does_not_require_a_strong_source_terminal():
    request = _request()
    estimator = LLMProjectionEstimator(
        projections_by_vector={
            request.candidate_vector_digest: _projection(
                request, feasibility="INFEASIBLE", strong=False
            )
        },
        response_samples_by_vector={},
    )
    terminal = estimator.estimate(request)
    assert terminal.feasibility is EstimateFeasibility.INFEASIBLE
    assert terminal.proof_class == "HARD_INPUT_FLOOR"


def test_identity_mismatch_is_rejected_instead_of_rebound():
    request = _request()
    projection = copy.deepcopy(_projection(request))
    projection["state_stamp_digest"] = "stale"
    estimator = LLMProjectionEstimator(
        projections_by_vector={request.candidate_vector_digest: projection},
        response_samples_by_vector={},
    )
    with pytest.raises(EstimatorError, match="STATE_STAMP"):
        estimator.estimate(request)
