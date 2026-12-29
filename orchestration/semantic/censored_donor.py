"""Protect a byte donor while its public service response is unresolved.

The rule is component-neutral.  A service adapter reports only whether the
current-frontier clear-time estimate is censored by the declared objective
horizon.  While censored, a smaller target cannot establish that taking bytes
from that component is harmless, so donor moves are withheld.  Growth and
no-op candidates remain eligible.  Once completed online work makes the
response finite below the horizon, ordinary expected-cost optimization resumes.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping


class CensoredDonorAdmissionError(ValueError):
    pass


_TIE_SECONDS = 1e-9


def _reoptimize(allocation: dict[str, Any]) -> tuple[str, float]:
    incumbent = str(allocation.get("current_candidate_id") or "")
    rows = [
        row
        for row in allocation.get("scores") or ()
        if isinstance(row, Mapping) and row.get("admitted") is True
    ]
    by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    if incumbent not in by_id:
        raise CensoredDonorAdmissionError("admission removed the incumbent")
    values = []
    for row in rows:
        value = float(row["expected_total_seconds"])
        if not math.isfinite(value) or value < 0.0:
            raise CensoredDonorAdmissionError("candidate cost is invalid")
        values.append(value)
    minimum = min(values)
    tied = [
        row
        for row in rows
        if math.isclose(
            float(row["expected_total_seconds"]),
            minimum,
            rel_tol=1e-12,
            abs_tol=_TIE_SECONDS,
        )
    ]
    selected = min(
        tied,
        key=lambda row: (
            0 if str(row["candidate_id"]) == incumbent else 1,
            int(row["movement_bytes"]),
            str(row["candidate_id"]),
        ),
    )
    current = float(by_id[incumbent]["expected_total_seconds"])
    target = float(selected["expected_total_seconds"])
    return str(selected["candidate_id"]), max(0.0, current - target)


def apply_censored_donor_admission(
    expected_cost_shadow: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Filter unresolved donor shrink candidates in both OS and Full arms."""

    filtered = copy.deepcopy(dict(expected_cost_shadow))
    quote_arms = filtered.get("component_quotes")
    if not isinstance(quote_arms, Mapping):
        raise CensoredDonorAdmissionError("component quote surface is absent")
    arm_reports = {}
    for quote_arm, allocation_key in (
        ("OURS_OS", "ours_os"),
        ("OURS_FULL", "ours_full"),
    ):
        quotes = quote_arms.get(quote_arm)
        allocation = filtered.get(allocation_key)
        if not isinstance(quotes, Mapping) or not isinstance(allocation, dict):
            raise CensoredDonorAdmissionError(f"{quote_arm} surface is absent")
        incumbent = str(allocation.get("current_candidate_id") or "")
        incumbent_quotes = quotes.get(incumbent)
        if not isinstance(incumbent_quotes, Mapping):
            raise CensoredDonorAdmissionError("incumbent quote is absent")
        censored_components = {
            str(component)
            for component, quote in incumbent_quotes.items()
            if isinstance(quote, Mapping)
            and quote.get("current_frontier_horizon_censored") is True
        }
        projections = {}
        for candidate, candidate_quotes in quotes.items():
            if not isinstance(candidate_quotes, Mapping):
                raise CensoredDonorAdmissionError("candidate quote is malformed")
            protected_donors = []
            for component in censored_components:
                incumbent_quote = incumbent_quotes.get(component)
                target_quote = candidate_quotes.get(component)
                if not isinstance(incumbent_quote, Mapping) or not isinstance(
                    target_quote, Mapping
                ):
                    raise CensoredDonorAdmissionError(
                        "candidate component domain differs"
                    )
                source = int(incumbent_quote["source_budget_bytes"])
                target = int(target_quote["target_budget_bytes"])
                if target < source:
                    protected_donors.append(component)
            projections[str(candidate)] = {
                "candidate_id": str(candidate),
                "admitted": str(candidate) == incumbent or not protected_donors,
                "protected_donor_count": len(protected_donors),
                # Component identities are ordinary deployment identities;
                # their private state/type remains hidden.
                "protected_donor_component_ids": sorted(protected_donors),
            }
        for score in allocation.get("scores") or ():
            if not isinstance(score, dict):
                raise CensoredDonorAdmissionError("candidate score is malformed")
            candidate = str(score.get("candidate_id") or "")
            if candidate not in projections:
                raise CensoredDonorAdmissionError("score domain differs from quotes")
            original = score.get("admitted") is True
            status = bool(projections[candidate]["admitted"])
            score["admitted_before_censored_donor_protection"] = original
            score["censored_donor_admitted"] = status
            score["admitted"] = original and status
        original_preferred = str(allocation.get("preferred_candidate_id") or "")
        preferred, improvement = _reoptimize(allocation)
        allocation["preferred_candidate_id_before_censored_donor_protection"] = (
            original_preferred
        )
        allocation["preferred_candidate_id"] = preferred
        allocation["expected_improvement_seconds"] = improvement
        allocation["censored_donor_admission_reoptimized"] = True
        arm_reports[quote_arm] = {
            "incumbent_candidate_id": incumbent,
            "censored_component_count": len(censored_components),
            "candidate_projections": [
                projections[candidate] for candidate in sorted(projections)
            ],
            "preferred_candidate_id_before_admission": original_preferred,
            "preferred_candidate_id_after_admission": preferred,
        }
    report = {
        "schema_version": "ame.censored-donor-admission.v1",
        "policy": "WITHHOLD_SHRINK_FROM_HORIZON_CENSORED_SERVICE_DONOR",
        "arms": arm_reports,
        "response_unit": "SECONDS_AND_CENSOR_STATUS",
        "future_trace_suffix_used": False,
        "branch_probability_used": False,
        "component_native_state_used": False,
        "component_type_used": False,
        "page_count_used": False,
    }
    filtered["censored_donor_admission"] = report
    return filtered, report
