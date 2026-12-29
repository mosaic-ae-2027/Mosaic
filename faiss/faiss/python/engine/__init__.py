"""
Faiss Engine module for search and retrieval operations.
"""
from .engine import (
    BaseEngine,
    FaissEngine,
    FaissEnginConfig,
    EngineError,
    AsyncNotEnabledError,
    AsyncAlreadyEnabledError,
    AsyncShutdownError,
    EvictionPolicyError,
)
from .scheduler import (
    BaseScheduler,
    FifoScheduler,
    RoundRobinScheduler,
    PriorityScheduler,
    IvfAffinityScheduler,
    DynamicSessionFairSchedulerV1,
    SchedulerRequest,
    SchedulerError,
    SchedulingContext,
)
from .placement import (
    BasePlacementStrategy,
    NonePlacementStrategy,
    RandomPlacementStrategy,
    LargestPlacementStrategy,
    FrequencyPlacementStrategy,
    StatsRestorePlacementStrategy,
    PLACEMENT_REGISTRY,
    get_placement_strategy,
)
from .scheduling import (
    SCHEDULING_STRATEGY_REGISTRY,
    validate_scheduling_strategy,
    resolve_strategy_from_legacy,
    get_strategy_defaults,
)
from .request_enrichment import (
    RequestEnrichment,
    RequestEnrichmentBuffer,
    set_global_buffer,
    get_global_buffer,
    notify_swap,
)

__all__ = [
    # engine
    "BaseEngine",
    "FaissEngine",
    "FaissEnginConfig",
    "EngineError",
    "AsyncNotEnabledError",
    "AsyncAlreadyEnabledError",
    "AsyncShutdownError",
    "EvictionPolicyError",
    # scheduler
    "BaseScheduler",
    "FifoScheduler",
    "RoundRobinScheduler",
    "PriorityScheduler",
    "IvfAffinityScheduler",
    "DynamicSessionFairSchedulerV1",
    "SchedulerRequest",
    "SchedulerError",
    "SchedulingContext",
    # placement
    "BasePlacementStrategy",
    "NonePlacementStrategy",
    "RandomPlacementStrategy",
    "LargestPlacementStrategy",
    "FrequencyPlacementStrategy",
    "StatsRestorePlacementStrategy",
    "PLACEMENT_REGISTRY",
    "get_placement_strategy",
    # scheduling
    "SCHEDULING_STRATEGY_REGISTRY",
    "validate_scheduling_strategy",
    "resolve_strategy_from_legacy",
    "get_strategy_defaults",
    # request enrichment (per-request search/swap/budget capture; ENR-*)
    "RequestEnrichment",
    "RequestEnrichmentBuffer",
    "set_global_buffer",
    "get_global_buffer",
    "notify_swap",
]
