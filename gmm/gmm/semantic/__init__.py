"""Non-actuating Agent Memory Effects (AME) research core.

M0 turns typed agent events into root-preserving factor expressions.  M1
exhaustively evaluates a supplied finite candidate lattice in shadow mode.
Neither layer has a connector or budget-actuation dependency.
"""

from .allocator import (
    AllocatorError,
    CandidateDisposition,
    CandidateResponseEnvelope,
    CandidateScore,
    CandidateVector,
    EstimateFeasibility,
    ExactAllocationResult,
    ExactShadowAllocator,
    MatchedResponseSample,
    ShadowPreference,
    TransitionCoverage,
)
from .compiler import (
    CompiledCut,
    CompiledExpression,
    CompiledRoot,
    FactorMember,
    compile_cut,
)
from .estimator import (
    CandidateEnvelopeJoiner,
    CMMEstimator,
    ComponentEstimateRequest,
    ComponentEstimateTerminal,
    ComponentResponseSample,
    EstimatorError,
    TransitionResponseSample,
    VectorTransitionEstimate,
)
from .liveness import (
    CompiledLeaseCut,
    ComponentLeaseState,
    ResourceScopeBinding,
    compile_component_leases,
)
from .llm_estimator import LLMProjectionEstimator
from .projection import (
    PrefixSemanticProjection,
    SemanticProjectionError,
    compile_prefix_semantic_projection,
)
from .service import SemanticCoreService, SemanticTraceWriter
from .store import SemanticCutStore
from .types import (
    ContinuationSnapshot,
    ContinuationState,
    EffectNode,
    EffectOp,
    RequestContext,
    RootSnapshot,
    SemanticCut,
    SemanticError,
    SemanticEvent,
    SemanticEventDraft,
    SemanticEventKind,
    ValueStatus,
    canonical_digest,
)

__all__ = [
    "AllocatorError",
    "CandidateDisposition",
    "CandidateResponseEnvelope",
    "CandidateScore",
    "CandidateVector",
    "CMMEstimator",
    "CompiledCut",
    "CompiledExpression",
    "CompiledLeaseCut",
    "CompiledRoot",
    "ContinuationSnapshot",
    "ContinuationState",
    "CandidateEnvelopeJoiner",
    "ComponentEstimateRequest",
    "ComponentEstimateTerminal",
    "ComponentLeaseState",
    "ComponentResponseSample",
    "EffectNode",
    "EffectOp",
    "EstimateFeasibility",
    "EstimatorError",
    "ExactAllocationResult",
    "ExactShadowAllocator",
    "FactorMember",
    "MatchedResponseSample",
    "LLMProjectionEstimator",
    "PrefixSemanticProjection",
    "RequestContext",
    "ResourceScopeBinding",
    "RootSnapshot",
    "SemanticCut",
    "SemanticCutStore",
    "SemanticCoreService",
    "SemanticError",
    "SemanticProjectionError",
    "SemanticEvent",
    "SemanticEventDraft",
    "SemanticEventKind",
    "SemanticTraceWriter",
    "ShadowPreference",
    "TransitionCoverage",
    "TransitionResponseSample",
    "VectorTransitionEstimate",
    "ValueStatus",
    "canonical_digest",
    "compile_cut",
    "compile_component_leases",
    "compile_prefix_semantic_projection",
]
