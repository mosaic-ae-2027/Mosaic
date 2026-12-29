from kvcached.cmm_adapter.domain import budget_domain_from_state_stamp


def test_kvcached_native_geometry_is_closed_into_generic_byte_domain() -> None:
    captured = budget_domain_from_state_stamp(
        {
            "physical_state": {
                "component_instance_id": "execution-state",
                "physical_state_digest": "physical:1",
                "geometry": {"page_group_bytes": 256},
                "budget": {"actual_bytes": 2500},
            }
        }
    )

    assert captured.source_budget_bytes == 2500
    assert captured.domain.minimum_bytes == 256
    assert captured.domain.maximum_bytes == 2304
    assert captured.domain.quantum_bytes == 256
    assert captured.domain.contains(1024)
    assert not captured.domain.contains(1000)


def test_deployment_ceiling_cannot_expand_native_virtual_domain() -> None:
    state = {
        "physical_state": {
            "component_instance_id": "execution-state",
            "physical_state_digest": "physical:1",
            "geometry": {"page_group_bytes": 256},
            "budget": {"actual_bytes": 2500},
        }
    }

    expanded = budget_domain_from_state_stamp(
        state,
        maximum_budget_bytes=10_000,
    )
    tightened = budget_domain_from_state_stamp(
        state,
        maximum_budget_bytes=1800,
    )

    assert expanded.domain.maximum_bytes == 2304
    assert tightened.domain.maximum_bytes == 1792
