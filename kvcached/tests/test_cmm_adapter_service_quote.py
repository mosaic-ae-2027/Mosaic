import pytest

from cmm.quote import PrivateInterval
from kvcached.cmm_adapter.service_quote import (
    lower_kvcached_expected_service_cost,
)


def _stamp(*, running=True, pending=True):
    return {
        "physical_state": {
            "component_instance_id": "component-a",
            "physical_state_digest": "physical-1",
            "geometry": {
                "page_group_bytes": 100,
                "tokens_per_page_group": 10,
            },
            "memory": {"locked_token_blocks": 20},
            "running_requests": (
                [
                    {
                        "input_tokens": 80,
                        "requested_generation_bound_tokens": 60,
                    }
                ]
                if running
                else []
            ),
            "pending_requests": (
                [
                    {
                        "input_tokens": 40,
                        "requested_generation_bound_tokens": 20,
                    }
                ]
                if pending
                else []
            ),
        }
    }


def _quote(
    target,
    *,
    rate=2.0,
    uncertainty=0.0,
    work=None,
    successor_work=None,
    successor_reservation_tokens=None,
    stamp=None,
):
    return lower_kvcached_expected_service_cost(
        component_instance_id="component-a",
        component_state_stamp=_stamp() if stamp is None else stamp,
        source_budget_bytes=1_000,
        target_budget_bytes=target,
        outstanding_work=work or PrivateInterval(4.0, 4.0),
        expected_current_service_rate=rate,
        current_service_rate_uncertainty=uncertainty,
        service_horizon_seconds=10.0,
        semantic_epoch=7,
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
        serialized_successor_work=(
            successor_work or PrivateInterval(0.0, 0.0)
        ),
        post_stage_successor_reservation_tokens=(
            successor_reservation_tokens
        ),
    )


def test_unobserved_growth_has_no_invented_os_service_benefit() -> None:
    control = _quote(1_000)
    shrink = _quote(600)
    grow = _quote(1_200)

    assert control.current_reservation_waves == pytest.approx(1.5)
    assert control.quote.mean_seconds == pytest.approx(4.0)
    assert shrink.target_reservation_waves == pytest.approx(3.0)
    assert shrink.quote.mean_seconds == pytest.approx(8.0)
    # The deterministic target-vs-source projection is decision signal, not
    # uncertainty.  With point work and an exact rate, comparison uncertainty
    # is therefore zero.
    assert shrink.quote.comparison_uncertainty_seconds == pytest.approx(0.0)
    assert grow.target_reservation_waves == pytest.approx(1.5)
    assert grow.current_service_effective_target_budget_bytes == 1_000
    assert grow.quote.mean_seconds == pytest.approx(4.0)


def test_observed_capacity_pressure_values_growth_only_until_relief() -> None:
    stamp = _stamp()
    stamp["physical_state"]["service_progress"] = {
        "status": "CAPACITY_CONSTRAINED",
        "minimum_service_budget_bytes": 1_100,
        "admission_relief_frontier": {
            "points": (
                {
                    "target_budget_bytes": 1_100,
                    "additional_admissible_root_count": 1,
                },
                {
                    "target_budget_bytes": 1_200,
                    "additional_admissible_root_count": 2,
                },
            ),
        },
    }

    control = _quote(1_000, stamp=stamp)
    partial = _quote(1_100, stamp=stamp)
    relief = _quote(1_200, stamp=stamp)
    beyond = _quote(1_500, stamp=stamp)

    assert control.quote.mean_seconds == pytest.approx(4.0)
    assert partial.quote.mean_seconds == pytest.approx(3.5)
    assert relief.quote.mean_seconds == pytest.approx(2.5)
    assert beyond.quote.mean_seconds == pytest.approx(relief.quote.mean_seconds)
    assert partial.additional_admissible_root_count == 1
    assert relief.additional_admissible_root_count == 2
    assert beyond.additional_admissible_root_count == 2
    assert relief.admission_wait_credit_seconds == pytest.approx(1.5)
    assert beyond.target_reservation_waves == pytest.approx(
        relief.target_reservation_waves
    )
    assert beyond.current_service_effective_target_budget_bytes == 1_200
    public = beyond.quote.to_mapping()
    assert "admission_relief_frontier" not in public
    assert "additional_admissible_root_count" not in public
    assert public["native_request_bounds_exposed"] is False


def test_no_rate_support_fails_expected_cost_closed_but_idle_is_zero() -> None:
    unavailable = _quote(1_000, rate=None, uncertainty=None)
    idle = _quote(
        1_000,
        rate=None,
        uncertainty=None,
        work=PrivateInterval(0.0, 0.0),
        stamp=_stamp(running=False, pending=False),
    )

    assert unavailable.quote.available is False
    assert unavailable.quote.mean_seconds is None
    assert unavailable.quote.comparison_uncertainty_seconds is None
    assert idle.quote.available is True
    assert idle.quote.mean_seconds == 0.0


def test_public_service_quote_hides_kvcached_native_units() -> None:
    public = _quote(600).quote.to_mapping()
    keys = " ".join(public).lower()

    assert "token" not in keys
    assert "page" not in keys
    assert "request_id" not in keys
    assert public["native_capacity_exposed"] is False
    assert public["native_reservation_work_exposed"] is False


def test_component_byte_floor_marks_small_target_service_infeasible() -> None:
    stamp = _stamp()
    stamp["physical_state"]["service_progress"] = {
        "status": "PROGRESS_BLOCKED",
        "minimum_service_budget_bytes": 800,
    }

    small = _quote(600, stamp=stamp).quote
    large = _quote(1_000, stamp=stamp).quote

    assert small.service_feasible is False
    assert large.service_feasible is True
    assert small.to_mapping()["minimum_service_budget_bytes"] == 800


def test_capacity_constrained_floor_does_not_invalidate_progressing_incumbent() -> None:
    stamp = _stamp()
    stamp["physical_state"]["service_progress"] = {
        "status": "CAPACITY_CONSTRAINED",
        "minimum_service_budget_bytes": 1_200,
    }

    current = _quote(1_000, stamp=stamp).quote

    assert current.service_feasible is True
    assert current.minimum_service_budget_bytes == 0


def test_successor_without_reservation_extent_does_not_invent_capacity_value() -> None:
    saturated = PrivateInterval(40.0, 40.0)
    successor = PrivateInterval(4.0, 4.0)
    control = _quote(1_000, work=saturated, successor_work=successor)
    grow = _quote(1_200, work=saturated, successor_work=successor)

    # A known successor root without a materialized reservation extent does
    # not prove that a larger target helps it.  Both visible and serialized
    # work therefore retain the incumbent OS service projection.
    assert control.quote.mean_seconds == pytest.approx(304.0)
    assert grow.quote.mean_seconds == pytest.approx(304.0)


def test_horizon_censored_visible_queue_requires_observed_growth_pressure() -> None:
    saturated = PrivateInterval(40.0, 40.0)
    control = _quote(1_000, work=saturated)
    shrink = _quote(600, work=saturated)
    grow = _quote(1_200, work=saturated)

    assert control.quote.mean_seconds == pytest.approx(300.0)
    assert shrink.quote.mean_seconds == pytest.approx(350.0)
    assert grow.quote.mean_seconds == pytest.approx(300.0)


def test_horizon_censored_backlog_does_not_inflate_pairwise_rate_uncertainty() -> None:
    saturated = PrivateInterval(40.0, 40.0)
    grow = _quote(1_200, rate=2.0, uncertainty=0.5, work=saturated)

    # Without native pressure, growth and control use the same current-service
    # projection, including under rate perturbation.
    assert grow.quote.mean_seconds == pytest.approx(300.0)
    assert grow.quote.comparison_uncertainty_seconds == pytest.approx(0.0)


def test_post_stage_successor_does_not_reuse_current_locked_geometry() -> None:
    successor = PrivateInterval(4.0, 4.0)
    materialized = PrivateInterval(120.0, 120.0)
    control = _quote(
        1_000,
        work=PrivateInterval(0.0, 0.0),
        successor_work=successor,
        successor_reservation_tokens=materialized,
    )
    shrink = _quote(
        600,
        work=PrivateInterval(0.0, 0.0),
        successor_work=successor,
        successor_reservation_tokens=materialized,
    )
    grow = _quote(
        1_200,
        work=PrivateInterval(0.0, 0.0),
        successor_work=successor,
        successor_reservation_tokens=materialized,
    )

    # Post-stage capacity uses zero current-request locks.  At the source and
    # larger target, the already-materialized successor footprint fits in one
    # wave; shrinking below it needs two waves.  The live request geometry in
    # _stamp() therefore cannot create an artificial near-zero denominator.
    assert control.post_stage_successor_current_waves == pytest.approx(1.2)
    assert control.post_stage_successor_target_waves == pytest.approx(1.2)
    assert control.quote.mean_seconds == pytest.approx(4.0)
    assert shrink.post_stage_successor_target_waves == pytest.approx(2.0)
    assert shrink.quote.mean_seconds == pytest.approx(20.0 / 3.0)
    assert grow.post_stage_successor_target_waves == pytest.approx(1.0)
    assert grow.quote.mean_seconds == pytest.approx(10.0 / 3.0)


def test_imminent_post_stage_successor_uses_the_online_service_horizon() -> None:
    quote = _quote(
        600,
        rate=0.0001,
        work=PrivateInterval(0.0, 0.0),
        successor_work=PrivateInterval(5.0, 5.0),
        successor_reservation_tokens=PrivateInterval(120.0, 120.0),
    )

    assert quote.quote.mean_seconds == pytest.approx(49.997)


@pytest.mark.parametrize("target", [100, 600, 900])
@pytest.mark.parametrize("visible,successor", [(4.0, 0.0), (0.0, 4.0), (2.0, 3.0)])
def test_idle_native_rows_preserve_materialized_root_work_when_shrinking(
    target, visible, successor
) -> None:
    # Between Agent calls, AMS can still expose materialized successor roots
    # while the scheduler has no running/pending reservation rows. A stale
    # serving counter can also retain visible root work at this boundary.
    # Neither case makes that work disappear when its KV budget is reduced.
    kwargs = dict(
        work=PrivateInterval(visible, visible),
        successor_work=PrivateInterval(successor, successor),
        stamp=_stamp(running=False, pending=False),
        uncertainty=0.5,
    )
    control = _quote(1_000, **kwargs)
    shrink = _quote(target, **kwargs)
    assert control.quote.mean_seconds > 0.0
    assert shrink.live_reservation_work_tokens == 0
    assert shrink.quote.mean_seconds == pytest.approx(control.quote.mean_seconds)
    assert shrink.quote.uncertainty_seconds == pytest.approx(
        control.quote.uncertainty_seconds
    )
    assert shrink.quote.comparison_uncertainty_seconds == pytest.approx(0.0)
