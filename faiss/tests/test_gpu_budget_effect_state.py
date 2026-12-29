import numpy as np
import pytest

import faiss
from faiss import gpu_wrappers


@pytest.mark.skipif(faiss.get_num_gpus() < 1, reason="gpu only test")
def test_native_budget_effect_generation_round_trip():
    required_shims = (
        "GpuIndexIVFFlat_beginBudgetEffectShim",
        "GpuIndexIVFFlat_getBudgetEffectStateVector",
        "GpuIndexIVFFlat_completeBudgetEffectShim",
        "GpuIndexIVFFlat_cancelBudgetEffectShim",
    )
    if any(not hasattr(gpu_wrappers, name) for name in required_shims):
        pytest.skip("native budget-effect bindings require faiss/script rebuild")

    rng = np.random.RandomState(7)
    train = rng.rand(512, 16).astype("float32")
    data = rng.rand(1024, 16).astype("float32")
    quantizer = faiss.IndexFlatL2(16)
    cpu = faiss.IndexIVFFlat(quantizer, 16, 32)
    cpu.train(train)
    cpu.add(data)

    resources = faiss.StandardGpuResources()
    config = faiss.GpuIndexIVFFlatConfig()
    config.device = 0
    if hasattr(config, "use_cuvs"):
        config.use_cuvs = False
    gpu = faiss.GpuIndexIVFFlat(resources, cpu, config)

    generation = 41
    target = 64 * 1024 * 1024
    assert gpu_wrappers.begin_budget_effect(gpu, generation, target)
    armed = gpu_wrappers.get_budget_effect_state(gpu)
    assert armed == {
        "generation": generation,
        "target_bytes": target,
        "pending_shrink_bytes": 0,
        "pending_fetch_bytes": 0,
        "worker_in_flight": 0,
        "completed_generation": 0,
        "armed": True,
    }

    assert gpu_wrappers.complete_budget_effect(gpu, generation)
    completed = gpu_wrappers.get_budget_effect_state(gpu)
    assert completed["completed_generation"] == generation
    assert completed["pending_shrink_bytes"] == 0
    assert completed["pending_fetch_bytes"] == 0
    assert completed["worker_in_flight"] == 0

    gpu_wrappers.cancel_budget_effect(gpu, generation)
    cancelled = gpu_wrappers.get_budget_effect_state(gpu)
    assert cancelled["armed"] is False
    assert cancelled["completed_generation"] == 0
