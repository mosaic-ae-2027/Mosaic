"""
Type definitions for GMM Manager.

NOTE: Removed: ServiceInfoStruct, SERVICE_INFO_FIELDS (never populated),
PriorityPolicy/Policy (redundant with MemoryConfig), AllocationResult (no more
allocate_memory flow), RebalancePlan/RebalanceAction/RebalanceTrigger (rebalance
returns Dict[str, int]).
"""

from abc import ABC
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum
from typing import Any, Dict, FrozenSet, List, Optional


class ComponentType(Enum):
    """Types of components that can be registered."""
    FAISS = "faiss"
    KVCACHED = "kvcached"
    CUSTOM = "custom"


class LLMBackendType(Enum):
    """Backend types for KVCached components.

    Determines the SHM naming convention:
    - MemInfo: /dev/shm/kvcached_{backend}_{id}
    - HotnessCtrlInfo: /dev/shm/kvcached_{backend}_{id}_hotness_ctrl
    """
    SGLANG = "SGLang"
    VLLM = "vLLM"


class Granularity(Enum):
    """Memory granularity of a component's budget.

    - ELASTIC_BLOCK: divisible byte pool that can grow/shrink continuously
      (e.g. an LLM KV-cache or a GPU vector index).
    - ATOMIC_MONOLITH: whole-weight residency with no CPU/GPU chunking; the
      feasible budget set is a small discrete set (e.g. the CPU-offloaded and
      GPU-resident footprints of an embedding model).
    """
    ELASTIC_BLOCK = "elastic_block"
    ATOMIC_MONOLITH = "atomic_monolith"


class MemoryEffect(Enum):
    """A declared memory-effect a component may exercise when its budget moves.

    Policy dispatch reads these effects instead of a component-type identity:
    e.g. the coordinated plan->evict->migrate shrink path is selected by the
    presence of ``MIGRATORY_SHRINK`` rather than by "is this Faiss?".
    """
    SYNC_SHRINK = "sync_shrink"            # shrink applied synchronously in place
    ASYNC_SHRINK = "async_shrink"          # shrink converges asynchronously
    MIGRATORY_SHRINK = "migratory_shrink"  # shrink coordinates evict + inter-GPU migrate
    LOSSY_EVICT = "lossy_evict"            # eviction discards recomputable state
    REVERSIBLE_EVICT = "reversible_evict"  # eviction is reversible without loss
    PINNED_NONEVICTABLE = "pinned_nonevictable"  # residency cannot be evicted


class BottleneckClass(Enum):
    """The resource a component is primarily bottlenecked on.

    Lets the allocator refuse to hand GPU memory to a component whose backlog is
    not actually GPU-memory-bound.
    """
    GPU_MEM = "gpu_mem"
    CPU = "cpu"
    IO = "io"
    NET = "net"


@dataclass(frozen=True)
class CapabilityProfile:
    """Declared capability contract for a registered component.

    Every component onboards by declaring one of these; all memory-management
    policy dispatches from these traits rather than from a closed component-type
    enum. The reserve-obligation flags are declared *obligations* (not type
    identities); a later milestone promotes this profile into a checked
    ``MemoryContract``.
    """
    granularity: Granularity = Granularity.ELASTIC_BLOCK
    effects: FrozenSet[MemoryEffect] = frozenset(
        {MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}
    )
    migratable: bool = False
    bottleneck_class: BottleneckClass = BottleneckClass.GPU_MEM
    # Declared reserve obligations (per-capability policy hooks).
    donor_reserve: bool = False       # reserve headroom while acting as a donor
    donor_floor: bool = False         # enforce a hard donor floor
    receiver_reserve: bool = False    # reserve burst headroom while receiving

    def has_effect(self, effect: MemoryEffect) -> bool:
        """Return True if the component declares ``effect``."""
        return effect in self.effects

    @property
    def is_elastic(self) -> bool:
        """True for divisible byte-pool components."""
        return self.granularity == Granularity.ELASTIC_BLOCK

    @property
    def is_atomic(self) -> bool:
        """True for components with a discrete whole-object budget domain."""
        return self.granularity == Granularity.ATOMIC_MONOLITH

    @property
    def participates_in_elastic_transfer(self) -> bool:
        """True if the component takes part in continuous byte-transfer."""
        return self.granularity == Granularity.ELASTIC_BLOCK

    @property
    def routes_coordinated_shrink(self) -> bool:
        """True if a shrink must go through the coordinated evict->migrate path.

        Selected by the declared migratory-shrink effect, not by identity.
        """
        return MemoryEffect.MIGRATORY_SHRINK in self.effects

    @property
    def uses_per_device_budget(self) -> bool:
        """True if the component reports/consumes per-GPU (multi-device) budget.

        Per-device budget telemetry is a property of migratory-shrink components.
        """
        return self.migratable or MemoryEffect.MIGRATORY_SHRINK in self.effects


# Reference profiles for the two components carried over from the legacy model.
# faiss: divisible GPU vector index, migratable, coordinated evict+migrate shrink.
FAISS_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.MIGRATORY_SHRINK, MemoryEffect.LOSSY_EVICT}),
    migratable=True,
    bottleneck_class=BottleneckClass.GPU_MEM,
    donor_floor=True,
)
# kvcached: divisible KV-cache pool, non-migratable, synchronous lossy shrink.
KVCACHED_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    migratable=False,
    bottleneck_class=BottleneckClass.GPU_MEM,
    donor_reserve=True,
    receiver_reserve=True,
)
DEFAULT_CAPABILITIES = CapabilityProfile()


@dataclass
class AgentWorkloadSignal:
    """Agent-workload evidence fed into the scheduler to modulate admission.

    A component may carry this signal from the resource monitor or the manager's
    serving observation path. Active continuation or tool-stall signals change
    the scheduler's memory value for the relevant component; inactive channels
    are neutral. ``bottleneck_class`` overrides the component's static profile
    when set (allowing runtime bottleneck reclassification).
    """

    continuation_active: bool = False
    tool_stall_active: bool = False
    bottleneck_class: Optional[BottleneckClass] = None

# LLM inference engine (a second elastic KV-cache-style engine, distinct from
# kvcached): divisible pool, non-migratable, asynchronous lossy shrink.
LLM_ENGINE_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.ASYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    migratable=False,
    bottleneck_class=BottleneckClass.GPU_MEM,
    receiver_reserve=True,
)
# Embedding model: whole-weight residency with a discrete {offloaded, resident}
# budget domain.  The weights move as one reversible object and convergence is
# asynchronous with respect to the GMM budget write.
EMBEDDING_CAPABILITIES = CapabilityProfile(
    granularity=Granularity.ATOMIC_MONOLITH,
    effects=frozenset({MemoryEffect.ASYNC_SHRINK, MemoryEffect.REVERSIBLE_EVICT}),
    migratable=False,
    bottleneck_class=BottleneckClass.GPU_MEM,
)


def capability_profile_problems(caps: "CapabilityProfile") -> List[str]:
    """Return a list of well-formedness problems for ``caps`` (empty if valid).

    Enforces that a declared profile is internally consistent so contradictory
    capabilities are rejected at registration rather than silently accepted.
    """
    problems: List[str] = []
    if not isinstance(caps, CapabilityProfile):
        return [f"expected CapabilityProfile, got {type(caps).__name__}"]
    if not caps.effects:
        problems.append("effects set is empty; declare at least one memory effect")
    if caps.granularity == Granularity.ATOMIC_MONOLITH:
        if caps.migratable:
            problems.append(
                "atomic-monolith component cannot be migratable "
                "(whole-weight residency has no block migration)"
            )
        if MemoryEffect.MIGRATORY_SHRINK in caps.effects:
            problems.append(
                "atomic-monolith component cannot declare MIGRATORY_SHRINK "
                "(its feasible budget domain is discrete, not block-divisible)"
            )
    if caps.migratable and MemoryEffect.MIGRATORY_SHRINK not in caps.effects:
        problems.append(
            "migratable component must declare the MIGRATORY_SHRINK effect"
        )
    return problems


@dataclass(frozen=True)
class BudgetDomain:
    """Component-neutral feasible set for one CMM's public GPU budget.

    Elastic execution-state pools expose an interval and a transfer quantum.
    Whole-weight CMMs expose explicit discrete points.  The GMM consumes only
    this domain; it does not learn whether a point means an offloaded model, KV
    pages, IVF units, or another component-private representation.
    """

    minimum_bytes: int
    maximum_bytes: int
    quantum_bytes: int = 1
    discrete_points_bytes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        lo = int(self.minimum_bytes)
        hi = int(self.maximum_bytes)
        quantum = int(self.quantum_bytes)
        if lo < 0 or hi < lo:
            raise ValueError("budget domain requires 0 <= minimum <= maximum")
        if quantum <= 0:
            raise ValueError("budget domain quantum must be positive")
        points = tuple(int(value) for value in self.discrete_points_bytes)
        if points:
            if points != tuple(sorted(set(points))):
                raise ValueError("discrete budget points must be sorted and unique")
            if points[0] != lo or points[-1] != hi:
                raise ValueError("discrete budget points must include both bounds")
            if any(value < lo or value > hi for value in points):
                raise ValueError("discrete budget point lies outside the bounds")

    @property
    def is_discrete(self) -> bool:
        return bool(self.discrete_points_bytes)

    def contains(self, budget_bytes: int) -> bool:
        value = int(budget_bytes)
        if self.is_discrete:
            return value in self.discrete_points_bytes
        return (
            self.minimum_bytes <= value <= self.maximum_bytes
            and (value - self.minimum_bytes) % self.quantum_bytes == 0
        )


# Data-driven default capability for a legacy component type. This is a lookup
# table (not a policy branch); policy code dispatches from CapabilityProfile
# traits, while this table only supplies a default profile for connectors that
# do not declare one explicitly.
DEFAULT_CAPABILITIES_BY_TYPE: Dict["ComponentType", CapabilityProfile] = {
    ComponentType.FAISS: FAISS_CAPABILITIES,
    ComponentType.KVCACHED: KVCACHED_CAPABILITIES,
}


def default_capabilities_for(component_type: "ComponentType") -> CapabilityProfile:
    """Return the default capability profile for a legacy component type.

    A data lookup used only when a connector does not declare its own
    capabilities; not a policy dispatch site.
    """
    return DEFAULT_CAPABILITIES_BY_TYPE.get(component_type, DEFAULT_CAPABILITIES)


class PriorityTier(IntEnum):
    """Priority tiers for components.

    Lower values indicate higher priority.
    """
    CRITICAL = 0    # Cannot be preempted, guaranteed memory
    HIGH = 1        # Can preempt NORMAL and LOW
    NORMAL = 2      # Default priority
    LOW = 3         # First to be evicted in memory pressure


@dataclass
class IpcConfig(ABC):
    """Base class for IPC configurations."""
    pass


@dataclass
class ShmStateField:
    """Description of an SHM state field.

    Defines the layout information of a single field in the shared memory state region.

    Attributes:
        name: Field name
        offset: Byte offset (relative to the start of the state region)
        size: Field size (bytes)
        dtype: Data type, supports 'int8', 'int16', 'int32', 'int64',
               'uint8', 'uint16', 'uint32', 'uint64',
               'float32', 'float64', 'bool'
    """
    name: str
    offset: int
    size: int
    dtype: str


@dataclass
class ShmStateLayout:
    """Definition of an SHM state region layout.

    Describes the memory layout of MemInfoStruct + custom fields.

    Attributes:
        mem_info_fields: List of MemInfoStruct fields (required fields)
        custom_fields: List of custom fields (optional, component-specific)
        total_size: Total size of the state region (bytes), 0 means automatic calculation
    """
    mem_info_fields: List[ShmStateField] = field(default_factory=list)
    custom_fields: List[ShmStateField] = field(default_factory=list)
    total_size: int = 0

    def __post_init__(self):
        if self.total_size == 0:
            all_fields = self.mem_info_fields + self.custom_fields
            if all_fields:
                last = max(all_fields, key=lambda f: f.offset + f.size)
                self.total_size = last.offset + last.size

        # Validate protocol contract: mem_info_fields must match MEM_INFO_FIELDS
        self._validate_mem_info_contract()

    def _validate_mem_info_contract(self):
        """Ensure mem_info_fields conforms to MEM_INFO_FIELDS protocol"""
        expected = MEM_INFO_FIELDS
        if len(self.mem_info_fields) != len(expected):
            raise TypeError(
                f"mem_info_fields must have {len(expected)} fields, "
                f"got {len(self.mem_info_fields)}"
            )
        for actual, exp in zip(self.mem_info_fields, expected):
            if actual.offset != exp.offset or actual.size != exp.size or actual.dtype != exp.dtype:
                raise TypeError(
                    f"Field {exp.name} mismatch: "
                    f"expected (offset={exp.offset}, size={exp.size}, dtype={exp.dtype}), "
                    f"got (offset={actual.offset}, size={actual.size}, dtype={actual.dtype})"
                )

    def get_field(self, name: str) -> Optional[ShmStateField]:
        """Find the field definition by name"""
        for f in self.mem_info_fields + self.custom_fields:
            if f.name == name:
                return f
        return None


@dataclass
class MemoryInfo:
    """Unified memory information type - Single Source of Truth

    Budget semantic unification (2025-05):
    - total_bytes = elastic budget (pool-only, subject to rebalancing)
    - fixed_bytes = temp_mem + pinned (constant after startup)
    - utilization = (used + fixed) / (total + fixed)

    Attributes:
        total_bytes: Elastic memory budget (bytes, pool-only)
        used_bytes: Currently used pool memory (bytes)
        prealloc_bytes: Preallocated/free pool memory (bytes)
        fixed_bytes: Fixed overhead (temp + pinned, constant after startup)
        pinned_bytes: Fixed pinned bytes outside an elastic pool
        utilization_hint: Faiss-published utilization * 10000
        timestamp: Optional, for snapshot scenarios
        component_name: Optional, for snapshot scenarios
    """
    total_bytes: int = 0
    used_bytes: int = 0
    prealloc_bytes: int = 0
    fixed_bytes: int = 0
    pinned_bytes: int = 0
    utilization_hint: int = 0
    timestamp: Optional[datetime] = None
    component_name: Optional[str] = None

    @property
    def available_bytes(self) -> int:
        """Available pool memory (total - used)"""
        return self.total_bytes - self.used_bytes

    @property
    def elastic_budget_bytes(self) -> int:
        """Elastic budget = total_bytes (pool-only, directly)"""
        return self.total_bytes

    @property
    def utilization(self) -> float:
        """Utilization ratio (0.0 - 1.0) including fixed overhead"""
        denom = self.total_bytes + self.fixed_bytes
        if denom == 0:
            return 0.0
        return (self.used_bytes + self.fixed_bytes) / denom

    # Backward-compatible aliases for MemInfoStruct field names
    @property
    def total_size(self) -> int:
        return self.total_bytes

    @property
    def used_size(self) -> int:
        return self.used_bytes

    @property
    def prealloc_size(self) -> int:
        return self.prealloc_bytes

    # Deprecated alias: reserved_bytes -> fixed_bytes
    @property
    def reserved_bytes(self) -> int:
        return self.fixed_bytes

    @classmethod
    def from_shm_meminfo(
        cls,
        total_size: int,
        used_size: int,
        prealloc_size: int,
        upper_bound_size: int = 0,
        fixed_size: int = 0,
        pinned_size: int = 0,
        utilization_hint: int = 0,
    ) -> "MemoryInfo":
        """Create MemoryInfo from raw SHM MemInfoStruct fields"""
        return cls(
            total_bytes=total_size,
            used_bytes=used_size,
            prealloc_bytes=prealloc_size,
            fixed_bytes=fixed_size,
            pinned_bytes=pinned_size,
            utilization_hint=utilization_hint,
        )


# =============================================================================
# SHM State Layout: Required MemInfoStruct fields (protocol contract)
# =============================================================================
#
# Any component that exposes a SHM state channel MUST provide these 3 fields
# with the exact offsets/sizes/dtypes below.
#
# Offset 0-23: 3 x int64 = 24 bytes
MEM_INFO_FIELDS: List[ShmStateField] = [
    ShmStateField("total_size", 0, 8, "int64"),
    ShmStateField("used_size", 8, 8, "int64"),
    ShmStateField("prealloc_size", 16, 8, "int64"),
]


# =============================================================================
# Budget semantic unification (2025-05): Faiss-specific MemInfo extension
# =============================================================================
#
# Faiss extends the 3-field MEM_INFO_FIELDS contract from offset 24 onward.
# Budget unification: total_size (offset 0) is the *elastic budget* (pool-only,
# does NOT include fixed overhead). Gmm writes this for elastic scaling.
# upper_bound_size holds the elastic expand upper bound (pool-only).
# fixed_size is temp_mem + pinned (constant after startup, like LLM weights).
# pinned_size is the pinned subset of fixed_size (constant).
# utilization_hint = (used + fixed) / (total + fixed) * 10000.
#
# This is a SUPERSET of the cross-component contract, not a replacement:
#
#   MEM_INFO_FIELDS      = base contract, 24 bytes, shared by ALL components
#                          (kvcached, Faiss, future components). UNCHANGED.
#   FAISS_MEM_INFO_FIELDS = Faiss-only superset, 80 bytes.
#                          Only readers that know Faiss semantics (e.g.
#                          FaissConnector) should use this; generic readers
#                          must stay on MEM_INFO_FIELDS.
#
# Ownership & semantics:
#   total_size  (offset 0)
#     - Writer: Gmm (elastic budget, pool-only, subject to rebalancing)
#     - Reader: Faiss C++ pollLoop reads as poolTarget directly (no subtraction)
#
#   upper_bound_size  (offset 24)
#     - Writer: Faiss C++ (PreallocMemoryPool::setExpandUpperBound mirrors
#       the atomic into the SHM; pollLoop updateMemInfoUsage also rewrites
#       on each budget transition). Python never writes this field except
#       via the T-2 defensive path when the C++ build lacks T-4.
#     - Reader: GMM FaissConnector.get_expand_upper_bound_per_device,
#       which drives T-7 client-side budget clamp.
#     - INV-MUB-4: value 0 means "not yet published"; readers must treat
#       it as "MUB unknown, skip clamp" for backward compatibility.
#     - Budget unification: elastic-only (pool bytes, does NOT include fixed).
#
#   fixed_size  (offset 32)
#     - Writer: Faiss C++ (written once at init, updated only on pin change)
#     - Reader: Gmm FaissConnector (for utilization, never subtracted from budget)
#     - Budget unification: temp_mem + pinned, constant startup overhead.
#
# INV-MUB-2: kvcached and other non-Faiss components DO NOT need to know
# about this extension. The base 24-byte layout remains the authoritative
# cross-component contract.
FAISS_MEM_INFO_FIELDS: List[ShmStateField] = MEM_INFO_FIELDS + [
    ShmStateField("upper_bound_size", 24, 8, "int64"),
    ShmStateField("fixed_size", 32, 8, "int64"),
    ShmStateField("pinned_size", 40, 8, "int64"),
    ShmStateField("utilization_hint", 48, 8, "int64"),
    ShmStateField("domain_min_size", 56, 8, "int64"),
    ShmStateField("domain_max_size", 64, 8, "int64"),
    ShmStateField("domain_quantum_size", 72, 8, "int64"),
]


# =============================================================================
# Budget-driven shrink/expand convergence reporting (T-B / T-K)
# =============================================================================
#
# NOTE: These mirror the C++ ResizeStatus enum in
# faiss/faiss/gpu/MemoryPoolIPC.h. Gmm reads ShmControlBlock per device to
# learn the terminal status of a budget change (INV-1b protocol).
# Keep numeric values aligned with the C++ enum.
class ResizeStatus(IntEnum):
    PENDING = 0
    SUCCESS = 1
    FAILED = 2
    PARTIAL = 3


@dataclass(frozen=True)
class BudgetSnapshot:
    """Observed component budget snapshot.

    ``desired`` is the budget GMM or the component control plane most
    recently wrote. ``actual`` is the capacity the component still owns now.
    Multi-GPU components should fill the per-device maps; aggregate fields are
    sums across the devices in those maps.
    """

    component_name: str
    component_type: ComponentType
    desired_budget_bytes: int = 0
    actual_budget_bytes: int = 0
    per_device_desired: Dict[int, int] = field(default_factory=dict)
    per_device_actual: Dict[int, int] = field(default_factory=dict)
    per_device_status: Dict[int, str] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""

    @property
    def drift_bytes(self) -> int:
        """Positive when actual capacity is above desired capacity."""
        return int(self.actual_budget_bytes) - int(self.desired_budget_bytes)


@dataclass(frozen=True)
class DeviceShrinkResult:
    """Per-device outcome of a budget-driven shrink/expand.

    Returned by FaissConnector.set_memory_budget() (one entry per managed
    device). The orchestrator inspects ``ok`` and (on failure) ``error`` to
    decide whether to skip post-shrink defragmentation, schedule a retry, or
    surface the failure.

    ``requested_budget`` is the caller's original request (pre-clamp).
    ``was_clamped`` is set True when MUB T-7 client-side clamp engaged, i.e.
    the original request exceeded the per-device Max-Useful-Budget and was
    reduced to MUB before SHM write. ``actual_budget`` reflects what C++
    pollLoop actually applied, which should equal the published MUB minus
    any VRAM-bound shortfall.
    """

    device_id: int
    requested_budget: int
    status: ResizeStatus
    actual_budget: int
    available_bytes: int
    error: str
    was_clamped: bool = False  # MUB T-7: True iff client-side MUB clamp engaged

    @property
    def ok(self) -> bool:
        """True if the device reached Success or Partial (data-safe terminal)."""
        return self.status in (ResizeStatus.SUCCESS, ResizeStatus.PARTIAL)

    @property
    def converged(self) -> bool:
        """True if the device reached any terminal state (not Pending)."""
        return self.status != ResizeStatus.PENDING


class PendingShrinkStatus(Enum):
    SOFT_PENDING = "soft_pending"
    FORCE_WARNING = "force_warning"
    FORCE_RUNNING = "force_running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class PendingShrinkIntent:
    """Shrink intent tracked until a fresh actual-budget snapshot converges."""

    component_name: str
    component_type: ComponentType
    target_budget_bytes: int
    per_device_target: Dict[int, int]
    requested_at: datetime = field(default_factory=datetime.now)
    status: PendingShrinkStatus = PendingShrinkStatus.SOFT_PENDING
    last_observed_actual: Dict[int, int] = field(default_factory=dict)
    fresh_snapshot_at: Optional[datetime] = None
    force_attempts: int = 0
    last_force_attempt_at: Optional[datetime] = None
    error_message: Optional[str] = None


# =============================================================================
# SHM Serving Info: ServingInfo fields (protocol contract)
# =============================================================================
#
# NOTE: ServingInfo lives on a **separate** SHM segment from MemInfo.
# Components that expose serving stats create this SHM at a convention-based path
# (e.g., /dev/shm/faiss_serving_info_{device_id}).
# Field ownership: GMM writes control fields (offset 0-15),
# Component writes data fields (offset 16-63).
#
# Offset 0-63: 8 x int64 = 64 bytes
SERVING_INFO_FIELDS: List[ShmStateField] = [
    # Control fields (GMM-owned)
    ShmStateField("serving_enabled", 0, 8, "int64"),
    ShmStateField("sample_interval_ms", 8, 8, "int64"),
    # Data fields (Component-owned)
    ShmStateField("arrival_count", 16, 8, "int64"),
    ShmStateField("completion_count", 24, 8, "int64"),
    ShmStateField("pending_count", 32, 8, "int64"),
    ShmStateField("batch_count", 40, 8, "int64"),
    ShmStateField("last_batch_latency_us", 48, 8, "int64"),
    ShmStateField("last_update_ts_us", 56, 8, "int64"),
]

# NOTE: Total size of the ServingInfo SHM segment.
SERVING_INFO_SHM_SIZE: int = 64


@dataclass
class ServingInfo:
    """Serving performance snapshot from a component's SHM.

    NOTE: Follows the same ownership model as MemoryInfo:
    control fields are written by GMM, data fields by the component.
    Rates (arrival_rate, throughput) are computed by diffing two snapshots
    on the reader side, avoiding windowing logic in the hot path.

    Attributes:
        serving_enabled: Master switch (0=off, 1=on), GMM-owned
        sample_interval_ms: Min interval between SHM writes, GMM-owned
        arrival_count: Monotonic total requests arrived
        completion_count: Monotonic total requests completed
        pending_count: Instantaneous queue depth
        batch_count: Monotonic total batches dispatched
        last_batch_latency_us: Latest batch processing time (microseconds)
        last_update_ts_us: Last SHM write monotonic timestamp (microseconds)
    """
    # Control fields (GMM-owned)
    serving_enabled: int = 0
    sample_interval_ms: int = 0

    # Data fields (Component-owned)
    arrival_count: int = 0
    completion_count: int = 0
    pending_count: int = 0
    batch_count: int = 0
    last_batch_latency_us: int = 0
    last_update_ts_us: int = 0

    # Optional metadata (not in SHM)
    component_name: Optional[str] = None
    timestamp: Optional[datetime] = None

    @property
    def is_active(self) -> bool:
        """Whether the component is actively reporting stats."""
        return self.last_update_ts_us > 0

    @property
    def in_flight_count(self) -> int:
        """Requests arrived but not yet completed."""
        return max(0, self.arrival_count - self.completion_count)

    def compute_rates(self, previous: "ServingInfo") -> Dict[str, float]:
        """Compute rates by diffing against a previous snapshot.

        NOTE: Rates are derived from monotonic counters.
        Call with two snapshots taken at different times.

        Returns:
            Dict with keys: arrival_rate_rps, throughput_rps,
            batch_rate_bps, avg_batch_latency_us
        """
        dt_us = self.last_update_ts_us - previous.last_update_ts_us
        if dt_us <= 0:
            return {
                "arrival_rate_rps": 0.0,
                "throughput_rps": 0.0,
                "batch_rate_bps": 0.0,
                "avg_batch_latency_us": 0.0,
            }
        dt_s = dt_us / 1_000_000.0
        d_arrival = self.arrival_count - previous.arrival_count
        d_completion = self.completion_count - previous.completion_count
        d_batch = self.batch_count - previous.batch_count
        return {
            "arrival_rate_rps": d_arrival / dt_s,
            "throughput_rps": d_completion / dt_s,
            "batch_rate_bps": d_batch / dt_s,
            "avg_batch_latency_us": float(
                self.last_batch_latency_us if d_batch > 0 else 0
            ),
        }


@dataclass
class ShmIpcConfig(IpcConfig):
    """POSIX shared memory IPC configuration.

    Supports dual-channel architecture:
    - Command Channel: Used to send control commands (e.g., evict/load for Faiss IVF)
    - State Channel: Used to read component state (MemInfoStruct)
    """
    device_ids: List[int] = field(default_factory=list)
    shm_prefix: str = "/gmm"

    # Command channel configuration (Command Channel) - compatible with Faiss
    command_struct_size: int = 32
    command_magic: int = 0x4956464C  # "IVFL"
    command_version: int = 1
    command_struct_format: str = "=IIIIqq"

    # State channel configuration (State Channel) - generic design
    state_layout: Optional[ShmStateLayout] = None
    state_shm_suffix: str = "_state"
    state_shm_readonly: bool = False

    # Command opcode mapping
    opcode_map: Dict[str, int] = field(default_factory=dict)


@dataclass
class SocketIpcConfig(IpcConfig):
    """Unix domain socket IPC configuration (kvcached-style)."""
    socket_dir: str = "/tmp/gmm"
    tp_size: int = 1
    timeout_ms: int = 5000


@dataclass
class CompositeIpcConfig(IpcConfig):
    """Composite IPC configuration for components needing both SHM and sockets.

    Attributes:
        backend: LLM backend type (sglang or vllm)
        device_ids: GPU device IDs this component uses
        tp_size: Tensor parallel size
        shm_config: Optional pre-configured SHM state channel
        socket_dir: Directory for Unix sockets
        timeout_ms: IPC timeout in milliseconds
        ipc_name: IPC name for kvcached SHM and socket paths
    """
    backend: LLMBackendType = LLMBackendType.SGLANG
    device_ids: List[int] = field(default_factory=list)
    tp_size: int = 1
    shm_config: Optional[ShmIpcConfig] = None

    socket_dir: Optional[str] = None
    timeout_ms: int = 5000
    ipc_name: Optional[str] = None
    # Optional CMM-lowered public allocation unit. Existing deployments omit
    # it and retain the byte-granular legacy domain; adapters that can publish
    # a stronger unit do so without exposing native page/token geometry.
    budget_quantum_bytes: int = 1


@dataclass
class MemoryConfig:
    """Memory configuration for a component."""
    min_guarantee: int  # Minimum guaranteed memory in bytes
    max_limit: int      # Maximum allowed memory in bytes
    priority_tier: PriorityTier = PriorityTier.NORMAL
    preemption_enabled: bool = True
    latency_slo_ms: Optional[int] = None

    def __post_init__(self):
        if self.min_guarantee < 0:
            raise ValueError("min_guarantee must be non-negative")
        if self.max_limit < self.min_guarantee:
            raise ValueError("max_limit must be >= min_guarantee")


@dataclass
class ComponentStatus:
    """Status information for a registered component."""
    name: str
    component_type: ComponentType
    state: str  # "healthy", "degraded", "unresponsive", "error"
    last_heartbeat: datetime
    memory_used_bytes: int
    memory_total_bytes: int
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IpcCommand:
    """Generic IPC command structure."""
    opcode: str
    params: Dict[str, Any] = field(default_factory=dict)
    timeout_ms: int = 5000


@dataclass
class IpcResponse:
    """Generic IPC response structure."""
    success: bool
    result: Any = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyViolation:
    """Represents a policy violation."""
    component_name: str
    violation_type: str  # "memory_exceeded", "latency_slo", "unhealthy"
    message: str
    severity: str  # "warning", "critical"
    timestamp: datetime = field(default_factory=datetime.now)
    details: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Resource Monitoring Types
# =============================================================================

@dataclass
class MemorySnapshot:
    """A time-point snapshot of memory capacity and usage for a component."""
    timestamp: datetime
    component_name: str
    capacity_bytes: int
    used_bytes: int
    available_bytes: int
    utilization: float

    @classmethod
    def from_memory_info(cls, info: MemoryInfo) -> "MemorySnapshot":
        """Create a snapshot from a MemoryInfo object."""
        return cls(
            timestamp=info.timestamp or datetime.now(),
            component_name=info.component_name or "unknown",
            capacity_bytes=info.total_bytes,
            used_bytes=info.used_bytes,
            available_bytes=info.available_bytes,
            utilization=info.utilization
        )


@dataclass
class ServingSnapshot:
    """A time-point snapshot of serving performance for a component.

    Contains both raw monotonic counters and computed rates (derived by
    diffing two consecutive ServingInfo reads).

    Attributes:
        timestamp: Wall-clock time of the snapshot
        component_name: Component that produced the data
        arrival_rate_rps: Requests arrived per second (computed)
        throughput_rps: Requests completed per second (computed)
        batch_rate_bps: Batches dispatched per second (computed)
        avg_batch_latency_us: Latest batch latency in microseconds
        arrival_count: Monotonic total requests arrived (raw)
        completion_count: Monotonic total requests completed (raw)
        pending_count: Instantaneous queue depth (raw)
        batch_count: Monotonic total batches dispatched (raw)
        last_update_ts_us: Last SHM write monotonic timestamp (raw)
    """
    timestamp: datetime
    component_name: str
    # Computed rates
    arrival_rate_rps: float = 0.0
    throughput_rps: float = 0.0
    batch_rate_bps: float = 0.0
    avg_batch_latency_us: int = 0
    # Raw counters
    arrival_count: int = 0
    completion_count: int = 0
    pending_count: int = 0
    batch_count: int = 0
    last_update_ts_us: int = 0


@dataclass
class ScalingEvent:
    """Represents a memory scaling operation event."""
    timestamp: datetime
    event_type: str  # "rebalance", "budget_set", "runtime_adjust"
    component_name: str
    bytes_changed: int
    reason: str
    priority: Optional[PriorityTier] = None
    success: bool = True
    error_message: Optional[str] = None
    # Controller-side decision context captured at the exact moment a runtime
    # scaling decision was made. Optional so non-runtime events stay compatible.
    decision_metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# Backwards-Compatible Aliases (Deprecated)
# =============================================================================

MemInfoStruct = MemoryInfo


def __getattr__(name: str):
    """Provide deprecation warnings for legacy type names."""
    import warnings
    _deprecated = {
        'MemoryStats': MemoryInfo,
        'AllocationResult': None,
        'PriorityPolicy': None,
        'Policy': None,
        'RebalancePlan': None,
        'RebalanceAction': None,
        'RebalanceTrigger': None,
        'ServiceInfoStruct': None,
        'SERVICE_INFO_FIELDS': None,
    }
    if name in _deprecated:
        target = _deprecated[name]
        if target is not None:
            warnings.warn(
                f"{name} is deprecated, use {target.__name__} instead",
                DeprecationWarning,
                stacklevel=2
            )
            return target
        else:
            warnings.warn(
                f"{name} has been removed from GMM types",
                DeprecationWarning,
                stacklevel=2
            )
            raise AttributeError(f"{name} has been removed")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
