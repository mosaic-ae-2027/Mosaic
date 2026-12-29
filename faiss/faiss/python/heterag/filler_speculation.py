"""# HedraRAG: filler-style speculation (faithful to upstream).

Mirrors `hete_engine_spec.py:325-347` `heteRAG` mode: when the current batch
result count is below `spec_total_size`, repeatedly pick the query with the
LOWEST top-k boundary score and emit its current state as a speculative result
(marked is_spec=True). Upstream uses this to keep the LLM batch slot full while
slow queries finish.

In our per-batch adapter model (one search_preencoded() = one full stage loop),
the trigger condition is `nquery < spec_total_size`. When batches are full
(nquery >= spec_total_size), no filler is emitted. This is documented as a
known limit vs upstream's per-step filling (which can fill across batches).
"""

from __future__ import annotations

from typing import List

import numpy as np


def select_filler_queries(
    final_topk_ids: np.ndarray,
    final_topk_scores: np.ndarray,
    *,
    spec_total_size: int,
    keep_max: bool,
) -> List[int]:
    """Return query indices to mark as is_spec=True.

    Args:
        final_topk_ids: (nquery, k) int64 — final top-k IDs after all stages.
        final_topk_scores: (nquery, k) float32 — corresponding scores.
        spec_total_size: target total batch size including fillers; <=nquery → no filler.
        keep_max: True for similarity (higher score = better), False for distance.

    Returns:
        List of query indices selected as filler. Empty list when
        spec_total_size <= nquery (batch already full).

    Selection (mirrors upstream hete_engine_spec.py:328-347):
        Repeatedly pick the query whose boundary score `topk[k-1]`
        is the WORST among not-yet-selected queries; do this until
        len(selected) == (spec_total_size - nquery_real).

    Implementation note: in our per-batch model all queries finish at the
    same time (single search_preencoded call covers all stages), so "real
    finished" = nquery and we never pick filler from outside this batch.
    Upstream picks from a long-lived request_dict across step() calls, which
    is out of scope for our single-call adapter model.
    """
    nquery = int(final_topk_ids.shape[0])
    if spec_total_size <= nquery or spec_total_size <= 0:
        return []

    k = int(final_topk_ids.shape[1])
    if k <= 0:
        return []

    boundary = final_topk_scores[:, k - 1].astype(np.float64, copy=False)
    # Lower boundary = worse top-k tail. For keep_max (similarity) lower is worse.
    # For keep_min (distance) HIGHER is worse → flip sign.
    sort_key = boundary if keep_max else -boundary
    order = np.argsort(sort_key, kind="stable")  # ascending → worst first

    n_filler = min(spec_total_size - nquery, nquery)
    return [int(x) for x in order[:n_filler].tolist()]


def mark_is_spec(nquery: int, filler_indices: List[int]) -> np.ndarray:
    """Build a (nquery,) bool array marking filler queries True."""
    is_spec = np.zeros(nquery, dtype=bool)
    if filler_indices:
        is_spec[np.asarray(filler_indices, dtype=np.int64)] = True
    return is_spec
