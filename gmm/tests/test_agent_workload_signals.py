"""Agent-workload signal modulation tests (task12, AC-5).

Proves that bottleneck-class evidence modulates memory allocation:
a CPU/IO/NET-bound component is suppressed from receiving additional
GPU memory, while removing the signal restores baseline decisions.
"""

from gmm.clock import ManualClock
from gmm.registry import ComponentRegistry
from gmm.runtime_scaling import _ShadowObservation, create_runtime_scaling_strategy
from gmm.types import BottleneckClass, CapabilityProfile, Granularity, KVCACHED_CAPABILITIES, MemoryEffect

_GB = 1024**3


def _obs(name, budget, lower, upper, pending, caps):
    class _H:
        pass
    h = _H()
    h.name = name
    h.caps = caps
    return _ShadowObservation(
        handle=h, pending=pending, budget_bytes=int(budget), used_bytes=0,
        prealloc_bytes=0, lower_bound_bytes=int(lower), upper_bound_bytes=int(upper),
        arrival_rate=200.0, throughput_rate=1.0, latency_us=0.0, beta=2e-8,
        elastic_budget_bytes=int(budget), in_flight=pending, running=0,
        queue_pressure=50.0, budget_value_per_quantum=5.0,
    )


GPU_CAPS = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    bottleneck_class=BottleneckClass.GPU_MEM,
)
CPU_CAPS = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    bottleneck_class=BottleneckClass.CPU,
)
IO_CAPS = CapabilityProfile(
    granularity=Granularity.ELASTIC_BLOCK,
    effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    bottleneck_class=BottleneckClass.IO,
)


def test_cpu_bound_receiver_suppressed_from_receiving_gpu_memory():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("cpu_recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=CPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    base = [o.budget_bytes for o in observations]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    assert budgets == base, "CPU-bound receiver should NOT receive GPU memory"


def test_io_bound_receiver_suppressed():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("io_recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=IO_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    assert budgets == [o.budget_bytes for o in observations]


def test_gpu_bound_receiver_receives_memory_normally():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("gpu_recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    base = [o.budget_bytes for o in observations]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    assert budgets[0] > base[0], "GPU-bound receiver should receive memory"


def test_removing_bottleneck_signal_restores_baseline():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    # With CPU bottleneck: no transfer.
    cpu_obs = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=CPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets_cpu, _, _, _ = strat._solve_transfer_n(cpu_obs)
    assert budgets_cpu == [o.budget_bytes for o in cpu_obs]

    # With GPU bottleneck (signal removed): transfer resumes.
    gpu_obs = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets_gpu, _, _, _ = strat._solve_transfer_n(gpu_obs)
    assert budgets_gpu[0] > gpu_obs[0].budget_bytes


def test_no_signal_produces_no_change():
    # A signal channel present but with no active signal (GPU_MEM = default)
    # produces no suppression.
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets, _, _, _ = strat._solve_transfer_n(observations)
    assert budgets[0] > observations[0].budget_bytes


def test_cpu_bound_receiver_suppressed_in_pairwise_evaluate():
    """Pairwise evaluate() must suppress a CPU-bound receiver (not just N path)."""
    from gmm.testing.scenario import _MigratableScripted, _ElasticScripted, serving_info_from
    from gmm.registry import ComponentRegistry
    from gmm.types import MemoryConfig, ShmIpcConfig, CapabilityProfile, Granularity, MemoryEffect, BottleneckClass, MEM_INFO_FIELDS
    from gmm.runtime_scaling import create_runtime_scaling_strategy

    class _CpuReceiver(_ElasticScripted):
        profile = CapabilityProfile(
            granularity=Granularity.ELASTIC_BLOCK,
            effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
            bottleneck_class=BottleneckClass.CPU,
            receiver_reserve=True, donor_reserve=True,
        )
        mem_info_layout = MEM_INFO_FIELDS

    reg = ComponentRegistry()
    reg.register_connector_kind("m", _MigratableScripted)
    reg.register_connector_kind("cpu", _CpuReceiver)
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    ipc = ShmIpcConfig(device_ids=[0])
    idx = reg.register_component("index", "m", ipc, mc)
    cpu_cache = reg.register_component("cpu_cache", "cpu", ipc, mc)
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy("shadow-price", reg, {}, clock=clk)
    ai = 0
    decisions = []
    for t in range(8):
        clk.advance(2.0); ai += 120
        # CPU-bound cache has high queue pressure but is NOT GPU-memory-bound.
        cpu_cache.connector.set_state(
            serving_info_from("cpu_cache", {"arrival_count": ai, "completion_count": ai - 90,
                                             "pending_count": 90, "last_update_ts_us": (t+1)*1000000}),
            int(0.5 * _GB), 3 * _GB)
        idx.connector.set_state(
            serving_info_from("index", {"arrival_count": 100, "completion_count": 100,
                                         "pending_count": 0, "last_update_ts_us": (t+1)*1000000}),
            int(0.5 * _GB), 5 * _GB)
        d = strat.evaluate(now=clk.monotonic())
        if d is not None:
            decisions.append(d)
    # Even though CPU-cache has high pressure, no decision should expand it because
    # its bottleneck_class is CPU, not GPU_MEM.
    for d in decisions:
        assert d.expand_target.name != "cpu_cache", (
            "CPU-bound receiver was expanded in pairwise path"
        )


def test_v1_n_path_blocks_cpu_bound_receiver():
    """V1 must inherit the base bottleneck check via super()."""
    strat = create_runtime_scaling_strategy("shadow-price-v1", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("cpu_recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=CPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets, _, _, _ = strat._solve_transfer_n(observations)
    assert budgets == [o.budget_bytes for o in observations]


def test_cost_aware_n_path_blocks_cpu_bound_receiver():
    strat = create_runtime_scaling_strategy("cost-aware-gmm", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("cpu_recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=CPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    budgets, _, _, _ = strat._solve_transfer_n(observations)
    assert budgets == [o.budget_bytes for o in observations]


def test_tool_stall_donor_is_held():
    """A donor under tool-stall should not be shrunk (budget held for resumption)."""
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    obs_normal = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    # Without tool-stall: donor is shrunk.
    budgets_normal, _, _, _ = strat._solve_transfer_n(obs_normal)
    assert budgets_normal[1] < obs_normal[1].budget_bytes

    # With tool-stall on the donor: donor is held.
    obs_stall = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    obs_stall[1] = _ShadowObservation(
        handle=obs_stall[1].handle, pending=0, budget_bytes=6 * _GB, used_bytes=0,
        prealloc_bytes=0, lower_bound_bytes=2 * _GB, upper_bound_bytes=8 * _GB,
        arrival_rate=0.0, throughput_rate=100.0, latency_us=0.0, beta=0.0,
        elastic_budget_bytes=6 * _GB, in_flight=0, running=0,
        queue_pressure=0.0, budget_value_per_quantum=0.0,
        agent_signal_tool_stall=True,
    )
    budgets_stall, _, _, _ = strat._solve_transfer_n(obs_stall)
    assert budgets_stall[1] == obs_stall[1].budget_bytes, "tool-stall donor should be held"


def test_inactive_tool_stall_preserves_baseline():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, pending=1000, caps=GPU_CAPS),
        _obs("donor", 6 * _GB, 2 * _GB, 8 * _GB, pending=0, caps=KVCACHED_CAPABILITIES),
    ]
    # agent_signal_tool_stall defaults to False -> baseline transfer.
    budgets, _, _, _ = strat._solve_transfer_n(observations)
    assert budgets[0] > observations[0].budget_bytes
