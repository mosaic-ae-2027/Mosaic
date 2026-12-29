"""Agent Memory Semantics runtime contracts.

AMS carries program-lifecycle facts. It deliberately imports neither a GMM
policy nor a component memory manager, keeping agent instrumentation
independent from global allocation and component-local mechanisms.
"""

from .runtime import (
    ContinuationLease,
    ContinuationLeaseCoordinator,
    LeaseReleaseDecision,
)
from .publisher import (
    SemanticEpochSink,
    SemanticPublisherError,
    SemanticSnapshotPublisher,
    build_publisher_config,
)
from .hooks import AMSProgramHooks
from .call_demand import (
    AMSCallDemandError,
    AMSCallHooks,
    read_component_demand_summary,
)
from .weight_state import ActiveWeightCall, WeightCallTracker
from .authorization import semantic_authorization_is_current
from .intent import (
    SemanticIntentError,
    SemanticResidencyIntent,
    make_opaque_scope_digest,
)
from .beacon import (
    SemanticGenerationBeaconError,
    SemanticGenerationBeaconWriter,
    read_semantic_generation,
)
from .journal import (
    AppendOnlyOnlineSemanticEpochJournal,
    FileOnlineSemanticEpochJournal,
    OnlineSemanticEpoch,
    OnlineSemanticEpochJournalError,
)

__all__ = [
    "ContinuationLease",
    "ContinuationLeaseCoordinator",
    "AMSProgramHooks",
    "AMSCallDemandError",
    "AMSCallHooks",
    "read_component_demand_summary",
    "ActiveWeightCall",
    "WeightCallTracker",
    "semantic_authorization_is_current",
    "SemanticIntentError",
    "SemanticResidencyIntent",
    "make_opaque_scope_digest",
    "SemanticEpochSink",
    "SemanticPublisherError",
    "SemanticSnapshotPublisher",
    "build_publisher_config",
    "LeaseReleaseDecision",
    "AppendOnlyOnlineSemanticEpochJournal",
    "FileOnlineSemanticEpochJournal",
    "OnlineSemanticEpoch",
    "OnlineSemanticEpochJournalError",
    "SemanticGenerationBeaconError",
    "SemanticGenerationBeaconWriter",
    "read_semantic_generation",
]
