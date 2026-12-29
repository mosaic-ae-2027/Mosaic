import pytest

from cmm.transition import (
    GROW,
    SHRINK,
    PrivateQualifiedTransitionCostEntry,
    QualifiedTransitionCostAdapterError,
    QualifiedTransitionCostTable,
)


def _table():
    return QualifiedTransitionCostTable(
        entries=(
            PrivateQualifiedTransitionCostEntry("a", SHRINK, 0.7),
            PrivateQualifiedTransitionCostEntry("a", GROW, 0.6),
            PrivateQualifiedTransitionCostEntry("b", SHRINK, 0.8),
            PrivateQualifiedTransitionCostEntry("b", GROW, 0.5),
        ),
        allocation_unit_bytes=(("a", 100), ("b", 80)),
        maximum_calibrated_movement_units=19,
        qualification_decision="QUALIFIED",
    )


def test_private_direction_lowers_to_closed_target_specific_interval():
    certificate = _table().quote(
        "a", source_budget_bytes=2000, target_budget_bytes=1200
    )

    assert certificate.interval.lower == 0.0
    assert certificate.interval.upper == 0.7
    public = certificate.to_public_mapping()
    assert public["private_direction_exposed"] is False
    assert public["native_action_class_exposed"] is False
    assert public["point_latency_claimed"] is False
    assert "SHRINK" not in str(public)


def test_noop_is_zero_and_does_not_require_a_private_direction():
    certificate = _table().quote(
        "unknown", source_budget_bytes=2000, target_budget_bytes=2000
    )

    assert certificate.interval.lower == certificate.interval.upper == 0.0


def test_quote_rejects_unaligned_or_out_of_support_movement():
    with pytest.raises(
        QualifiedTransitionCostAdapterError, match="calibrated byte geometry"
    ):
        _table().quote("a", source_budget_bytes=2000, target_budget_bytes=1950)
    with pytest.raises(
        QualifiedTransitionCostAdapterError, match="exceeds calibrated"
    ):
        _table().quote("a", source_budget_bytes=2000, target_budget_bytes=4000)


def test_support_query_distinguishes_radius_from_bad_geometry():
    table = _table()

    assert table.target_is_within_calibrated_support(
        "a", source_budget_bytes=2000, target_budget_bytes=3900
    )
    assert not table.target_is_within_calibrated_support(
        "a", source_budget_bytes=2000, target_budget_bytes=4000
    )
    with pytest.raises(
        QualifiedTransitionCostAdapterError, match="calibrated byte geometry"
    ):
        table.target_is_within_calibrated_support(
            "a", source_budget_bytes=2000, target_budget_bytes=1950
        )


def test_each_component_uses_its_private_local_allocation_unit():
    certificate = _table().quote(
        "b", source_budget_bytes=2000, target_budget_bytes=1200
    )

    assert certificate.interval.upper == 0.8
    with pytest.raises(
        QualifiedTransitionCostAdapterError, match="calibrated byte geometry"
    ):
        _table().quote("b", source_budget_bytes=2000, target_budget_bytes=1250)
