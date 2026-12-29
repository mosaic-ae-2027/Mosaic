# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import types

try:
    from wrapt.importer import when_imported
except ModuleNotFoundError:
    def when_imported(module_name: str):
        """Minimal fallback for environments without wrapt installed.

        This supports the launch path that imports SGLang before importing this
        module. Full deferred import hooks still require wrapt.
        """
        def _decorator(func):
            module = sys.modules.get(module_name)
            if module is not None:
                func(module)
            return func

        return _decorator

from kvcached.integration.patch_base import PatchManager, log_patch_results
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_BUDGET_TERMINAL,
    FEATURE_AME_SHADOW,
    FEATURE_AME_STATE_STAMP,
    FEATURE_AME_SEMANTIC_RETENTION,
    FEATURE_ELASTIC_MEMORY,
    FEATURE_OBSERVABILITY,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_SHRINK,
    get_enabled_features,
    is_feature_enabled,
)
from kvcached.integration.sglang.ame_shadow_patches import (
    AMEContextSchedulerPatch,
    AMEContextTokenizerPatch,
    AMEShadowPrefillPatch,
)
from kvcached.integration.sglang.patches import (
    SGLANG_ALL_RANGE,
    ElasticAllocatorPatch,
    EvictDebugPatch,
    ElasticMemoryPoolPatch,
    ElasticMLAMemoryPoolPatch,
    SchedulerMemoryLeakPatch,
)
from kvcached.integration.sglang.hiradix_cache_patches import HiRadixCachePatch
# from kvcached.integration.sglang.kv_hotness_patches import ScheduleBatchKVHotnessPatch
from kvcached.integration.sglang.radix_cache_patches import RadixCachePatch
from kvcached.integration.sglang.response_patches import (
    ChatCompletionTimingPatch,
    ChatCompletionPrefixCacheHitRatePatch,
    CompletionTimingPatch,
)
from kvcached.integration.sglang.scheduler_patches import SchedulerPatch
from kvcached.integration.sglang.session_patches import (
    ChatSessionPropagationPatch,
    CompletionSessionPropagationPatch,
    SchedulePolicySessionOwnershipPatch,
)
from kvcached.integration.sglang.session_schedule_patches import (
    SessionSchedulePolicyPatch,
    SessionServerArgsPatch,
)
from kvcached.integration.sglang.tokenizer_patches import TokenizerTimingMetricsPatch
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()


def _env_enabled() -> bool:
    return os.getenv("KVCACHED_AUTOPATCH", "false").lower() in ("true", "1")


@when_imported("sglang")
def _patch_sglang(_sglang: types.ModuleType) -> None:
    if not _env_enabled():
        logger.debug("Disabled by KVCACHED_AUTOPATCH")
        return
    logger.debug("Patching SGLang")

    enabled = get_enabled_features()
    logger.info("kvcached sglang patch features: %s", sorted(enabled))

    # Create patch manager and register version-specific SGLang patches
    patch_manager = PatchManager("sglang")

    patches_to_register = []

    # elastic_memory: core virtual memory management
    if is_feature_enabled(FEATURE_ELASTIC_MEMORY):
        patches_to_register.extend([
            (ElasticAllocatorPatch(), SGLANG_ALL_RANGE),
            (EvictDebugPatch(), SGLANG_ALL_RANGE),
            (ElasticMemoryPoolPatch(), SGLANG_ALL_RANGE),
            (ElasticMLAMemoryPoolPatch(), SGLANG_ALL_RANGE),
            (SchedulerMemoryLeakPatch(), SGLANG_ALL_RANGE),
        ])

    # Mixed patches: contain both shrink and session logic.
    # Registered if either feature is enabled; fine-grained gating inside apply().
    if (
        is_feature_enabled(FEATURE_SHRINK)
        or is_feature_enabled(FEATURE_SESSION_OWNERSHIP)
        or is_feature_enabled(FEATURE_SESSION_EVICTION)
        or is_feature_enabled(FEATURE_SESSION_SCHEDULING)
        or is_feature_enabled(FEATURE_AME_BUDGET_TERMINAL)
        or is_feature_enabled(FEATURE_AME_STATE_STAMP)
        or is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION)
    ):
        patches_to_register.extend([
            (RadixCachePatch(), SGLANG_ALL_RANGE),
            (HiRadixCachePatch(), SGLANG_ALL_RANGE),
            (SchedulerPatch(), SGLANG_ALL_RANGE),
        ])

    # Session ownership is the representation/observability substrate.  It
    # propagates IDs and maintains cache-path ownership, but grants no local
    # scheduling or eviction preference by itself.
    if is_feature_enabled(FEATURE_SESSION_OWNERSHIP):
        patches_to_register.extend([
            # (ScheduleBatchKVHotnessPatch(), SGLANG_ALL_RANGE),
            (SchedulePolicySessionOwnershipPatch(), SGLANG_ALL_RANGE),
            (ChatSessionPropagationPatch(), SGLANG_ALL_RANGE),
            (CompletionSessionPropagationPatch(), SGLANG_ALL_RANGE),
        ])

    # Session-aware scheduling is an independent local-CMM treatment.
    if is_feature_enabled(FEATURE_SESSION_SCHEDULING):
        patches_to_register.extend([
            (SessionServerArgsPatch(), SGLANG_ALL_RANGE),
            (SessionSchedulePolicyPatch(), SGLANG_ALL_RANGE),
        ])

    # observability: response enrichment
    if is_feature_enabled(FEATURE_OBSERVABILITY):
        patches_to_register.extend([
            (TokenizerTimingMetricsPatch(), SGLANG_ALL_RANGE),
            (ChatCompletionTimingPatch(), SGLANG_ALL_RANGE),
            (CompletionTimingPatch(), SGLANG_ALL_RANGE),
            (ChatCompletionPrefixCacheHitRatePatch(), SGLANG_ALL_RANGE),
        ])

    # Experimental AME shadow transport is opt-in and registered last.  Its
    # wrappers observe the already patched session path and have no allocator
    # or budget authority.
    if is_feature_enabled(FEATURE_AME_SHADOW):
        patches_to_register.extend([
            (AMEContextTokenizerPatch(), SGLANG_ALL_RANGE),
            (AMEContextSchedulerPatch(), SGLANG_ALL_RANGE),
            (AMEShadowPrefillPatch(), SGLANG_ALL_RANGE),
        ])

    patch_manager.register_patches_with_versions(patches_to_register)

    # Apply all patches
    results = patch_manager.apply_all_patches()

    # Log results
    log_patch_results("sglang", results)
