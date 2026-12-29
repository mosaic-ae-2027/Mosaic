# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""# VectorLiteRAG: faithful upstream-baseline retrieval components."""

from .adapter import LiteragSearchAdapter
from .imap_loader import (
    derive_list_ids_per_shard,
    load_imap_triplets,
    save_imap_triplets,
)
from .repartition import (
    SLOAttainmentWindow,
    compute_repartition,
    trigger_repartition_async,
)
from .routing import RoutingPlan, merge_and_rerank, route_queries_vectorized
from .types import LiteragBatchStats, LiteragConfig

__all__ = [
    "LiteragBatchStats",
    "LiteragConfig",
    "LiteragSearchAdapter",
    "RoutingPlan",
    "SLOAttainmentWindow",
    "compute_repartition",
    "derive_list_ids_per_shard",
    "load_imap_triplets",
    "merge_and_rerank",
    "route_queries_vectorized",
    "save_imap_triplets",
    "trigger_repartition_async",
]
