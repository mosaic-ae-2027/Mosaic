# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""# HedraRAG: pluggable retrieval components for FaissEngine."""

from .adapter import HeteragSearchAdapter
from .cpu_gpu_split import (
    gpu_resident_lists,
    merge_topk_streams,
)
from .filler_speculation import mark_is_spec, select_filler_queries
from .reorder import reorder_assigned_clusters
from .types import HeteragBatchStats, HeteragConfig, HeteragHistoryEntry

__all__ = [
    "HeteragBatchStats",
    "HeteragConfig",
    "HeteragHistoryEntry",
    "HeteragSearchAdapter",
    "gpu_resident_lists",
    "mark_is_spec",
    "merge_topk_streams",
    "reorder_assigned_clusters",
    "select_filler_queries",
]
