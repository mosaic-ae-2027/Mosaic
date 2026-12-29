import pytest

from gmm.online.envelope import (
    PhysicalMemoryEnvelopeError,
    compile_physical_memory_envelope,
)


def test_fixed_deployment_bytes_are_removed_before_elastic_allocation() -> None:
    gib = 1024**3
    envelope = compile_physical_memory_envelope(
        physical_capacity_bytes=80 * gib,
        safety_reserve_bytes=4 * gib,
        fixed_reservations={"retrieval-runtime": 1 * gib, "serving-runtime": 60 * gib},
    )

    assert envelope.elastic_pool_bytes == 15 * gib
    assert envelope.validate_elastic_allocation(
        {"execution-state": 6 * gib, "dense-weight": 1 * gib, "sparse-weight": 7 * gib}
    ) == 1 * gib
    assert envelope.to_mapping()["component_kinds_visible"] is False


def test_physical_envelope_rejects_oversubscribed_elastic_budgets() -> None:
    envelope = compile_physical_memory_envelope(
        physical_capacity_bytes=100,
        safety_reserve_bytes=10,
        fixed_reservations={"fixed": 40},
    )
    with pytest.raises(PhysicalMemoryEnvelopeError):
        envelope.validate_elastic_allocation({"a": 30, "b": 21})
