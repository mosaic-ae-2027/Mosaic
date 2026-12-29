"""Restrict a public allocation domain by cumulative semantic-loan capacity.

Returnability is an admissibility condition, not a penalty applied after an
optimizer has already selected a target.  This module projects every public
byte-budget candidate through the component-neutral semantic-loan ledger,
removes candidates whose cumulative loan exceeds the public capacity, and
then recomputes the OS and Full minimizers over the remaining domain.

The diagnostic capacity used by the current mechanism study is expressed in
GPU-memory bytes.  No page count, component type, or component-private cache
state enters this transformation.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping

from orchestration.semantic.loan import SemanticLoanLedger


class SemanticLoanAdmissionError(ValueError):
    pass


_COST_TIE_ABS_SECONDS = 1e-9


def _candidate_budget_vector(
    component_quotes: Mapping[str, Any],
) -> dict[str, int]:
    if not isinstance(component_quotes, Mapping) or not component_quotes:
        raise SemanticLoanAdmissionError("candidate component quote is empty")
    result = {}
    for component, quote in component_quotes.items():
        if not isinstance(component, str) or not component:
            raise SemanticLoanAdmissionError("candidate component id is invalid")
        if not isinstance(quote, Mapping):
            raise SemanticLoanAdmissionError("candidate component quote is malformed")
        target = quote.get("target_budget_bytes")
        if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
            raise SemanticLoanAdmissionError(
                "candidate target budget must be positive integer bytes"
            )
        result[component] = target
    return result


def _reoptimized_preferred(
    allocation: Mapping[str, Any],
) -> tuple[str, float]:
    incumbent = str(allocation.get("current_candidate_id") or "")
    scores = [
        row
        for row in allocation.get("scores") or ()
        if isinstance(row, Mapping) and row.get("admitted") is True
    ]
    by_id = {str(row.get("candidate_id") or ""): row for row in scores}
    if not incumbent or incumbent not in by_id:
        raise SemanticLoanAdmissionError(
            "semantic-loan admission must retain the incumbent"
        )
    try:
        minimum = min(float(row["expected_total_seconds"]) for row in scores)
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticLoanAdmissionError(
            "admitted candidate expected cost is invalid"
        ) from exc
    if not math.isfinite(minimum) or minimum < 0.0:
        raise SemanticLoanAdmissionError(
            "admitted candidate expected cost must be finite and nonnegative"
        )
    tied = [
        row
        for row in scores
        if math.isclose(
            float(row["expected_total_seconds"]),
            minimum,
            rel_tol=1e-12,
            abs_tol=_COST_TIE_ABS_SECONDS,
        )
    ]
    preferred = min(
        tied,
        key=lambda row: (
            0 if str(row["candidate_id"]) == incumbent else 1,
            int(row["movement_bytes"]),
            str(row["candidate_id"]),
        ),
    )
    current_cost = float(by_id[incumbent]["expected_total_seconds"])
    preferred_cost = float(preferred["expected_total_seconds"])
    return str(preferred["candidate_id"]), max(0.0, current_cost - preferred_cost)


def apply_semantic_loan_admission(
    expected_cost_shadow: Mapping[str, Any],
    *,
    quote_arm: str,
    ledger: SemanticLoanLedger,
    maximum_outstanding_bytes: int,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Filter candidates first and re-minimize both objectives afterward."""

    if (
        not isinstance(maximum_outstanding_bytes, int)
        or isinstance(maximum_outstanding_bytes, bool)
        or maximum_outstanding_bytes <= 0
    ):
        raise SemanticLoanAdmissionError(
            "maximum outstanding semantic loan must be positive integer bytes"
        )
    quote_arms = expected_cost_shadow.get("component_quotes")
    quotes = quote_arms.get(quote_arm) if isinstance(quote_arms, Mapping) else None
    if not isinstance(quotes, Mapping) or not quotes:
        raise SemanticLoanAdmissionError("public candidate quote surface is absent")

    projections = {}
    admitted_candidates = set()
    fixed_pool_total = None
    for candidate, component_quotes in sorted(quotes.items()):
        candidate_id = str(candidate)
        target = _candidate_budget_vector(component_quotes)
        projection = ledger.preview(target)
        total = sum(target.values())
        if fixed_pool_total is None:
            fixed_pool_total = total
        elif total != fixed_pool_total:
            raise SemanticLoanAdmissionError(
                "candidate domain does not conserve one fixed GPU-byte pool"
            )
        admitted = projection.outstanding_loan_bytes <= maximum_outstanding_bytes
        if admitted:
            admitted_candidates.add(candidate_id)
        projections[candidate_id] = {
            "candidate_id": candidate_id,
            "target_budget_bytes": dict(sorted(target.items())),
            "target_total_budget_bytes": total,
            "projected_outstanding_loan_bytes": (
                projection.outstanding_loan_bytes
            ),
            "projected_new_loan_bytes": projection.new_loan_bytes,
            "projected_repaid_loan_bytes": projection.repaid_loan_bytes,
            "admitted": admitted,
        }

    filtered = copy.deepcopy(dict(expected_cost_shadow))
    allocation_audit = {}
    for allocation_key in ("ours_os", "ours_full"):
        allocation = filtered.get(allocation_key)
        if not isinstance(allocation, dict):
            raise SemanticLoanAdmissionError(
                f"{allocation_key} allocation surface is absent"
            )
        original_preferred = str(allocation.get("preferred_candidate_id") or "")
        score_ids = set()
        for score in allocation.get("scores") or ():
            if not isinstance(score, dict):
                raise SemanticLoanAdmissionError("allocation score is malformed")
            candidate_id = str(score.get("candidate_id") or "")
            if not candidate_id:
                raise SemanticLoanAdmissionError("allocation candidate id is absent")
            score_ids.add(candidate_id)
            originally_admitted = score.get("admitted") is True
            loan_admitted = candidate_id in admitted_candidates
            score["admitted_before_semantic_loan"] = originally_admitted
            score["semantic_loan_admitted"] = loan_admitted
            score["admitted"] = originally_admitted and loan_admitted
        if set(projections) != score_ids:
            raise SemanticLoanAdmissionError(
                "allocation and public quote candidate domains differ"
            )
        preferred, improvement = _reoptimized_preferred(allocation)
        allocation["preferred_candidate_id_before_semantic_loan"] = (
            original_preferred
        )
        allocation["preferred_candidate_id"] = preferred
        allocation["expected_improvement_seconds"] = improvement
        allocation["semantic_loan_admission_reoptimized"] = True
        allocation_audit[allocation_key] = {
            "preferred_candidate_id_before_admission": original_preferred,
            "preferred_candidate_id_after_admission": preferred,
            "expected_improvement_seconds_after_admission": improvement,
        }

    report = {
        "schema_version": "ame.semantic-loan-admission.v1",
        "policy": "FILTER_THEN_REOPTIMIZE",
        "maximum_outstanding_bytes": maximum_outstanding_bytes,
        "fixed_pool_total_budget_bytes": fixed_pool_total,
        "comparison_unit": "GPU_MEMORY_BYTES",
        "candidate_projections": [
            projections[candidate] for candidate in sorted(projections)
        ],
        "allocation_reoptimization": allocation_audit,
        "future_trace_suffix_used": False,
        "component_native_state_used": False,
        "component_type_used": False,
        "page_count_used": False,
    }
    filtered["semantic_loan_admission"] = report
    return filtered, report
