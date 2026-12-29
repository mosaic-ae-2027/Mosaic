# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
SGLang-specific patches using unified patch infrastructure.
"""

import math
import inspect
import os
import types
from typing import Any, Union
import torch

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger

BYTES_PER_GB = 1024**3

# Version ranges for SGLang support
SGLANG_ALL_RANGE = ">=0.4.9"  # All supported versions

logger = get_kvcached_logger()


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _safe_int_call(obj: Any, name: str) -> int | None:
    fn = getattr(obj, name, None)
    if not callable(fn):
        return None
    try:
        return int(fn())
    except Exception:
        return None


def _safe_len(obj: Any) -> int | None:
    try:
        return len(obj)
    except Exception:
        return None


def _kvcached_shrink_overhang_tokens(allocator: Any) -> int:
    """Return tokens above ``target_num_blocks`` during an active ``in_shrink``.

    When ``KVCACHED_SHRINK_ADMIT_TO_TARGET`` is active, ``KVCacheManager`` caps
    ``available_size()`` at ``max(0, target_num_blocks - alloced_blocks)``.
    Whenever ``alloced_blocks > target_num_blocks``, ``available_size()`` clamps
    at 0, hiding the ``alloced_blocks - target_num_blocks`` overhang that must
    be evicted from ``tree_cache`` before any new block becomes allocatable.
    """

    if allocator is None:
        return 0
    kvc_alloc = getattr(allocator, "kvcached_allocator", None)
    if kvc_alloc is None or not bool(getattr(kvc_alloc, "in_shrink", False)):
        return 0
    target_blocks = getattr(kvc_alloc, "target_num_blocks", None)
    if target_blocks is None:
        return 0
    get_alloced = getattr(kvc_alloc, "_get_num_alloced_blocks", None)
    if not callable(get_alloced):
        return 0
    try:
        overhang_blocks = max(0, int(get_alloced()) - int(target_blocks))
    except Exception:
        return 0
    if overhang_blocks <= 0:
        return 0
    try:
        page_size = max(1, int(getattr(allocator, "page_size", 1) or 1))
    except Exception:
        page_size = 1
    return overhang_blocks * page_size


def _kvcached_scheduler_available_size(allocator: Any) -> int:
    """Return the capacity that may influence an SPMD scheduler decision.

    Tensor-parallel SGLang schedulers independently build the same batch on
    every rank.  A device-local ``mem_get_info`` clamp is therefore not a
    valid admission signal: transient allocator/preallocation differences can
    make two ranks admit different requests and deadlock the next model
    collective.  The component byte budget is committed symmetrically, so TP
    scheduling starts from logical capacity and then clamps it by the latest
    minimum realizable-capacity observation synchronized at a fixed scheduler
    boundary.
    """

    manager = getattr(allocator, "kvcached_allocator", allocator)
    runtime_tp_size = int(
        getattr(manager, "_kvcached_runtime_tp_size", None)
        or getattr(manager, "tp_size", 1)
        or 1
    )
    if runtime_tp_size > 1:
        block_mem_size = int(getattr(manager, "block_mem_size", 0) or 0)
        mem_size = int(getattr(manager, "mem_size", 0) or 0)
        if block_mem_size > 0 and mem_size > 0:
            committed_blocks = mem_size // block_mem_size
            if bool(getattr(manager, "in_shrink", False)):
                target = getattr(manager, "target_num_blocks", None)
                if target is not None:
                    committed_blocks = min(committed_blocks, max(0, int(target)))
            # KVCacheManager owns the padding/null block, whereas SGLang's
            # logical in-use counter tracks only request tokens.  Dynamic
            # budgets include that internal block, so remove it before
            # publishing request capacity.  Otherwise the scheduler can admit
            # exactly one token too many and fail the next decode step at the
            # capacity boundary.
            null_block = getattr(manager, "null_block", None)
            if null_block is not None:
                try:
                    committed_blocks = max(0, committed_blocks - len(null_block))
                except TypeError:
                    committed_blocks = max(0, committed_blocks - 1)
            virtual_limit = getattr(allocator, "_kvcached_logical_limit_blocks", None)
            if virtual_limit is not None:
                committed_blocks = min(committed_blocks, max(0, int(virtual_limit)))
            inuse = max(
                0,
                int(getattr(allocator, "_kvcached_logical_inuse_blocks", 0) or 0),
            )
            logical_available = max(0, committed_blocks - inuse)
            # The component budget is necessary but not sufficient when
            # model execution also owns transient device memory.  The TP
            # scheduler patch periodically publishes one rank-symmetric
            # ceiling derived from the minimum realizable capacity across
            # devices.  Keeping the ceiling as an absolute allocation level
            # makes ordinary alloc/free accounting advance it without another
            # collective on every scheduler step.
            physical_ceiling = getattr(
                allocator, "_kvcached_tp_physical_ceiling_blocks", None
            )
            if physical_ceiling is not None:
                logical_available = min(
                    logical_available,
                    max(0, int(physical_ceiling) - inuse),
                )
            return logical_available
    return int(manager.available_size())


def _logical_allocated(allocator: Any, blocks: int) -> None:
    allocator._kvcached_logical_inuse_blocks = max(
        0,
        int(getattr(allocator, "_kvcached_logical_inuse_blocks", 0) or 0)
        + max(0, int(blocks)),
    )


def _logical_freed(allocator: Any, blocks: int) -> None:
    allocator._kvcached_logical_inuse_blocks = max(
        0,
        int(getattr(allocator, "_kvcached_logical_inuse_blocks", 0) or 0)
        - max(0, int(blocks)),
    )


def _evict_debug_state(tree_cache: Any) -> dict[str, Any]:
    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    kvcached_allocator = (
        getattr(allocator, "kvcached_allocator", None) if allocator is not None else None
    )
    page_allocator = (
        getattr(kvcached_allocator, "page_allocator", None)
        if kvcached_allocator is not None
        else None
    )
    cache_controller = getattr(tree_cache, "cache_controller", None)

    leaves = getattr(tree_cache, "evictable_leaves", None)
    locked_sample = []
    if leaves is not None:
        try:
            for node in list(leaves)[:16]:
                locked_sample.append(
                    {
                        "id": getattr(node, "id", None),
                        "len": _safe_len(getattr(node, "value", None)),
                        "key_len": _safe_len(getattr(node, "key", None)),
                        "lock_ref": getattr(node, "lock_ref", None),
                        "evicted": getattr(node, "evicted", None),
                        "backuped": getattr(node, "backuped", None),
                    }
                )
        except Exception:
            locked_sample = []

    return {
        "available_size": _safe_int_call(allocator, "available_size"),
        "evictable_size": _safe_int_call(tree_cache, "evictable_size"),
        "protected_size": _safe_int_call(tree_cache, "protected_size"),
        "evictable_leaves": _safe_len(leaves),
        "leaf_sample": locked_sample,
        "allocator_free_group": _safe_len(getattr(allocator, "free_group", None)),
        "allocator_is_not_in_free_group": getattr(
            allocator, "is_not_in_free_group", None
        ),
        "kvcached_available_size": _safe_int_call(kvcached_allocator, "available_size"),
        "kvcached_num_avail_blocks": getattr(kvcached_allocator, "num_avail_blocks", None),
        "kvcached_reserved_blocks": _safe_len(
            getattr(kvcached_allocator, "reserved_blocks", None)
        ),
        "kvcached_in_shrink": getattr(kvcached_allocator, "in_shrink", None),
        "kvcached_target_num_blocks": getattr(
            kvcached_allocator, "target_num_blocks", None
        ),
        "page_inuse": _safe_int_call(page_allocator, "get_num_inuse_pages"),
        "page_free": _safe_int_call(page_allocator, "get_num_free_pages"),
        "page_reserved": _safe_int_call(page_allocator, "get_num_reserved_pages"),
        "page_avail_physical": _safe_int_call(page_allocator, "get_avail_physical_pages"),
        "ongoing_write_through": _safe_len(
            getattr(tree_cache, "ongoing_write_through", None)
        ),
        "ack_write_queue": _safe_len(
            getattr(cache_controller, "ack_write_queue", None)
        ),
        "ongoing_load_back": _safe_len(getattr(tree_cache, "ongoing_load_back", None)),
        "ack_load_queue": _safe_len(getattr(cache_controller, "ack_load_queue", None)),
        "write_policy": getattr(cache_controller, "write_policy", None),
    }

class ElasticAllocatorPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticTokenToKVPoolAllocator into SGLang's allocator module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.allocator"
    patch_name = "elastic_allocator"

    def apply(self, alloc_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_allocator(alloc_mod)
        if success:
            success &= self.alias_allocator_to_elastic(alloc_mod)

        # Also inject and alias the paged variant for page_size > 1
        paged_success = self.inject_elastic_paged_allocator(alloc_mod)
        if paged_success:
            paged_success &= self.alias_paged_allocator_to_elastic(alloc_mod)
        success &= paged_success

        if success:
            logger.info(
                "Elastic allocators patched (TokenToKVPool + PagedTokenToKVPool)"
            )

        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_allocator(self, alloc_mod: types.ModuleType) -> bool:
        """Inject ElasticTokenToKVPoolAllocator"""
        if hasattr(alloc_mod, "ElasticTokenToKVPoolAllocator"):
            self.logger.debug("ElasticTokenToKVPoolAllocator already exists")
            return True

        try:
            import torch

            BaseTokenToKVPoolAllocator = getattr(alloc_mod, "BaseTokenToKVPoolAllocator")

            class ElasticTokenToKVPoolAllocator(
                BaseTokenToKVPoolAllocator  # type: ignore[misc, valid-type]
            ):
                def __init__(self, size: int, dtype, device: str, kvcache, *args, **kwargs) -> None:
                    super().__init__(size, 1, dtype, device, kvcache, *args, **kwargs)
                    if not hasattr(kvcache, "kvcached_allocator"):
                        raise ValueError("ElasticTokenToKVPoolAllocator requires elastic MHA pool")
                    if "cuda" not in device:
                        raise ValueError("ElasticTokenToKVPoolAllocator only supports cuda device")
                    self.kvcached_allocator = kvcache.kvcached_allocator
                    self._kvcached_logical_limit_blocks = int(size)
                    self._kvcached_logical_inuse_blocks = 0
                    logger.info(
                        f"[kvcached] ElasticTokenToKVPoolAllocator in use: size={size} "
                        "(page_size=1 path)"
                    )

                def available_size(self):
                    return _kvcached_scheduler_available_size(self)

                def alloc(self, need_size: int):
                    cpu_tensor = self.kvcached_allocator.alloc_tensor(need_size)
                    if cpu_tensor is None:
                        # Match SGLang allocator contract: return None on OOM so callers
                        # can raise a proper error message (instead of crashing here).
                        return None
                    _logical_allocated(self, need_size)
                    # SGLang HiCache kernels expect int64 indices on device.
                    return cpu_tensor.to(self.device)

                def free(self, free_index):
                    if self.is_not_in_free_group:
                        cpu_tensor = free_index.to(dtype=torch.int64, device="cpu")
                        result = self.kvcached_allocator.free_tensor(cpu_tensor)
                        _logical_freed(self, int(free_index.numel()))
                        return result
                    else:
                        self.free_group.append(free_index)

                def clear(self):
                    if hasattr(self, "kvcached_allocator"):
                        self.kvcached_allocator.clear()
                    self._kvcached_logical_inuse_blocks = 0

            setattr(alloc_mod, "ElasticTokenToKVPoolAllocator", ElasticTokenToKVPoolAllocator)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticTokenToKVPoolAllocator: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_allocator_to_elastic(self, alloc_mod: types.ModuleType) -> bool:
        """Alias TokenToKVPoolAllocator to ElasticTokenToKVPoolAllocator"""
        if self._is_already_patched(alloc_mod, "__kvcached_allocator_aliased__"):
            return True

        try:
            ElasticTokenToKVPoolAllocator = getattr(alloc_mod, "ElasticTokenToKVPoolAllocator")
            if ElasticTokenToKVPoolAllocator is None:
                return False
            alloc_mod.TokenToKVPoolAllocator = ElasticTokenToKVPoolAllocator  # type: ignore
            self._mark_as_patched(alloc_mod, "__kvcached_allocator_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias allocator to elastic one: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_paged_allocator(self, alloc_mod: types.ModuleType) -> bool:
        """Inject ElasticPagedTokenToKVPoolAllocator for page_size > 1"""
        if hasattr(alloc_mod, "ElasticPagedTokenToKVPoolAllocator"):
            self.logger.debug("ElasticPagedTokenToKVPoolAllocator already exists")
            return True

        try:
            import torch

            BaseTokenToKVPoolAllocator = getattr(alloc_mod, "BaseTokenToKVPoolAllocator")
            alloc_extend_kernel = getattr(alloc_mod, "alloc_extend_kernel")
            alloc_decode_kernel = getattr(alloc_mod, "alloc_decode_kernel")

            from sglang.srt.utils import get_num_new_pages, next_power_of_2

            class ElasticPagedTokenToKVPoolAllocator(
                BaseTokenToKVPoolAllocator  # type: ignore[misc, valid-type]
            ):
                def __init__(
                    self, size: int, page_size: int, dtype, device: str, kvcache, *args, **kwargs
                ) -> None:
                    super().__init__(size, page_size, dtype, device, kvcache, *args, **kwargs)
                    if not hasattr(kvcache, "kvcached_allocator"):
                        raise ValueError(
                            "ElasticPagedTokenToKVPoolAllocator requires elastic MHA pool"
                        )
                    if "cuda" not in device:
                        raise ValueError(
                            "ElasticPagedTokenToKVPoolAllocator only supports cuda device"
                        )
                    self.kvcached_allocator = kvcache.kvcached_allocator
                    self.num_pages = size // page_size
                    self._kvcached_logical_limit_blocks = int(self.num_pages)
                    self._kvcached_logical_inuse_blocks = 0
                    self.seen_max_num_extend_tokens_next_power_of_2 = 1
                    logger.info(
                        f"[kvcached] ElasticPagedTokenToKVPoolAllocator in use: size={size}, "
                        f"page_size={page_size}"
                    )
                    # Base class expects these tensors for backup_state / free_group_end
                    self.free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
                    self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

                def available_size(self):
                    return (
                        _kvcached_scheduler_available_size(self)
                        * self.page_size
                    )

                def alloc(self, need_size: int):
                    num_pages = need_size // self.page_size
                    cpu_tensor = self.kvcached_allocator.alloc_tensor(num_pages)
                    if cpu_tensor is None:
                        return None
                    _logical_allocated(self, num_pages)
                    page_ids = cpu_tensor.to(self.device)
                    out_indices = (
                        page_ids[:, None] * self.page_size
                        + torch.arange(self.page_size, device=self.device)
                    ).reshape(-1)
                    return out_indices

                def alloc_extend(
                    self,
                    prefix_lens: torch.Tensor,
                    prefix_lens_cpu: torch.Tensor,
                    seq_lens: torch.Tensor,
                    seq_lens_cpu: torch.Tensor,
                    last_loc: torch.Tensor,
                    extend_num_tokens: int,
                ):
                    self.seen_max_num_extend_tokens_next_power_of_2 = max(
                        self.seen_max_num_extend_tokens_next_power_of_2,
                        next_power_of_2(extend_num_tokens),
                    )
                    bs = len(prefix_lens)

                    num_new_pages = get_num_new_pages(
                        seq_lens=seq_lens_cpu,
                        page_size=self.page_size,
                        prefix_lens=prefix_lens_cpu,
                    )

                    if num_new_pages > 0:
                        cpu_tensor = self.kvcached_allocator.alloc_tensor(num_new_pages)
                        if cpu_tensor is None:
                            return None
                        _logical_allocated(self, num_new_pages)
                        free_pages = cpu_tensor.to(self.device)
                    else:
                        free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

                    out_indices = torch.empty(
                        (extend_num_tokens,), dtype=torch.int64, device=self.device
                    )
                    alloc_extend_kernel[(bs,)](
                        prefix_lens,
                        seq_lens,
                        last_loc,
                        free_pages,
                        out_indices,
                        next_power_of_2(bs),
                        self.page_size,
                        self.seen_max_num_extend_tokens_next_power_of_2,
                    )
                    return out_indices

                def alloc_decode(
                    self,
                    seq_lens: torch.Tensor,
                    seq_lens_cpu: torch.Tensor,
                    last_loc: torch.Tensor,
                ):
                    bs = len(seq_lens)

                    num_new_pages = get_num_new_pages(
                        seq_lens=seq_lens_cpu,
                        page_size=self.page_size,
                        decode=True,
                    )

                    if num_new_pages > 0:
                        cpu_tensor = self.kvcached_allocator.alloc_tensor(num_new_pages)
                        if cpu_tensor is None:
                            return None
                        _logical_allocated(self, num_new_pages)
                        free_pages = cpu_tensor.to(self.device)
                    else:
                        free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

                    out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
                    alloc_decode_kernel[(bs,)](
                        seq_lens,
                        last_loc,
                        free_pages,
                        out_indices,
                        next_power_of_2(bs),
                        self.page_size,
                    )
                    return out_indices

                def free(self, free_index):
                    if free_index.numel() == 0:
                        return

                    if self.is_not_in_free_group:
                        page_ids = torch.unique(free_index // self.page_size)
                        cpu_tensor = page_ids.to(dtype=torch.int64, device="cpu")
                        result = self.kvcached_allocator.free_tensor(cpu_tensor)
                        _logical_freed(self, int(page_ids.numel()))
                        return result
                    else:
                        self.free_group.append(free_index)

                def clear(self):
                    if hasattr(self, "kvcached_allocator"):
                        self.kvcached_allocator.clear()
                    self._kvcached_logical_inuse_blocks = 0
                    self.free_pages = torch.empty(
                        (0,), dtype=torch.int64, device=self.device
                    )
                    self.release_pages = torch.empty(
                        (0,), dtype=torch.int64, device=self.device
                    )
                    self.is_not_in_free_group = True
                    self.free_group = []

                def merge_and_sort_free(self):
                    pass  # No-op: kvcached manages the free list

            setattr(
                alloc_mod,
                "ElasticPagedTokenToKVPoolAllocator",
                ElasticPagedTokenToKVPoolAllocator,
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticPagedTokenToKVPoolAllocator: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_paged_allocator_to_elastic(self, alloc_mod: types.ModuleType) -> bool:
        """Alias PagedTokenToKVPoolAllocator to ElasticPagedTokenToKVPoolAllocator"""
        if self._is_already_patched(alloc_mod, "__kvcached_paged_allocator_aliased__"):
            return True

        try:
            ElasticPagedTokenToKVPoolAllocator = getattr(
                alloc_mod, "ElasticPagedTokenToKVPoolAllocator"
            )
            if ElasticPagedTokenToKVPoolAllocator is None:
                return False
            alloc_mod.PagedTokenToKVPoolAllocator = ElasticPagedTokenToKVPoolAllocator  # type: ignore
            self._mark_as_patched(alloc_mod, "__kvcached_paged_allocator_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias paged allocator to elastic one: {e}")
            return False


class EvictDebugPatch(VersionAwarePatch, BasePatch):
    """Log allocator/tree-cache state around SGLang eviction on OOM-risk paths."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.common"
    patch_name = "evict_debug"

    def apply(self, common_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_evict_from_tree_cache(common_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_evict_from_tree_cache(self, common_mod: types.ModuleType) -> bool:
        original = getattr(common_mod, "evict_from_tree_cache", None)
        if original is None or self._is_already_patched(original):
            return True

        evict_params_cls = getattr(common_mod, "EvictParams", None)

        def _evict_deficit_tokens(tree_cache, allocator, deficit: int):
            if (
                evict_params_cls is not None
                and getattr(allocator, "kvcached_allocator", None) is not None
                and callable(getattr(tree_cache, "evict", None))
            ):
                return tree_cache.evict(evict_params_cls(num_tokens=deficit))
            avail_cur = _safe_int_call(allocator, "available_size") or 0
            return original(tree_cache, max(deficit, int(avail_cur) + 1))

        def _wrapped_evict_from_tree_cache(tree_cache, num_tokens: int):
            if not enable_kvcached() or tree_cache is None:
                return original(tree_cache, num_tokens)

            allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
            try:
                need = int(num_tokens)
            except Exception:
                return original(tree_cache, num_tokens)

            avail_before = _safe_int_call(allocator, "available_size")
            if avail_before is None or avail_before >= need:
                return original(tree_cache, num_tokens)

            debug_enabled = _env_flag("KVCACHED_SGLANG_EVICT_DEBUG", True)
            overhang = _kvcached_shrink_overhang_tokens(allocator)
            evict_target = need + overhang
            before = _evict_debug_state(tree_cache) if debug_enabled else {}
            try:
                result = original(tree_cache, evict_target)
                avail_now = _safe_int_call(allocator, "available_size")
                for _ in range(4):
                    if avail_now is None or avail_now >= need:
                        break
                    evictable_now = _safe_int_call(tree_cache, "evictable_size")
                    if evictable_now is None or evictable_now <= 0:
                        break
                    retry_overhang = _kvcached_shrink_overhang_tokens(allocator)
                    deficit = max(1, need - int(avail_now)) + retry_overhang
                    result = _evict_deficit_tokens(tree_cache, allocator, deficit)
                    next_evictable = _safe_int_call(tree_cache, "evictable_size")
                    avail_now = _safe_int_call(allocator, "available_size")
                    if next_evictable is None or next_evictable >= evictable_now:
                        break
            except Exception:
                if debug_enabled:
                    after_exc = _evict_debug_state(tree_cache)
                    logger.warning(
                        "[evict-debug] evict_from_tree_cache raised need=%s "
                        "evict_target=%s before=%s after_exception=%s",
                        need,
                        evict_target,
                        before,
                        after_exc,
                        exc_info=True,
                    )
                raise

            if not debug_enabled:
                return result

            after = _evict_debug_state(tree_cache)
            avail_after = after.get("available_size")
            evictable_before = before.get("evictable_size")
            evictable_after = after.get("evictable_size")
            evicted_delta = None
            if evictable_before is not None and evictable_after is not None:
                evicted_delta = int(evictable_before) - int(evictable_after)

            if avail_after is None or int(avail_after) < need:
                logger.warning(
                    "[evict-debug] insufficient allocator space after evict "
                    "need=%s evict_target=%s evicted_delta=%s before=%s after=%s",
                    need,
                    evict_target,
                    evicted_delta,
                    before,
                    after,
                )
            elif _env_flag("KVCACHED_SGLANG_EVICT_DEBUG_VERBOSE", False):
                logger.info(
                    "[evict-debug] evict satisfied allocation need=%s "
                    "evict_target=%s evicted_delta=%s before=%s after=%s",
                    need,
                    evict_target,
                    evicted_delta,
                    before,
                    after,
                )
            return result

        self._mark_as_patched(_wrapped_evict_from_tree_cache)
        setattr(common_mod, "evict_from_tree_cache", _wrapped_evict_from_tree_cache)
        return True


class ElasticMemoryPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticMHATokenToKVPool into SGLang's memory pool module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_memory_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_mem_pool(mem_pool_mod)
        if success:
            success &= self.alias_mem_pool_to_elastic(mem_pool_mod)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_mem_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticMHATokenToKVPool"""
        if hasattr(mem_pool_mod, "ElasticMHATokenToKVPool"):
            self.logger.debug("ElasticMHATokenToKVPool already exists")
            return True

        try:
            MHATokenToKVPool = getattr(mem_pool_mod, "MHATokenToKVPool")

            class ElasticMHATokenToKVPool(MHATokenToKVPool):  # type: ignore
                def __init__(
                    self,
                    size: int,
                    page_size: int,
                    dtype,
                    head_num: int,
                    head_dim: int,
                    layer_num: int,
                    device: str,
                    enable_memory_saver: bool,
                    start_layer: Union[int, None] = None,
                    end_layer: Union[int, None] = None,
                    *args,
                    **kwargs,
                ) -> None:
                    super().__init__(
                        size=size,
                        page_size=page_size,
                        dtype=dtype,
                        head_num=head_num,
                        head_dim=head_dim,
                        layer_num=layer_num,
                        device=device,
                        enable_memory_saver=enable_memory_saver,
                        start_layer=start_layer,
                        end_layer=end_layer,
                        *args,
                        **kwargs,
                    )
                    import kvcached.integration.sglang.interfaces as kvi

                    self.cell_size = self.head_num * self.head_dim * dtype.itemsize
                    self.kvcached_allocator = kvi.get_kv_cache_manager(
                        math.ceil(size / page_size) + 1, page_size, self.cell_size, layer_num
                    )

                    k_size, v_size = self.get_kv_size_bytes()
                    k_size_phy, v_size_phy = self.get_kv_size_bytes_phy()

                    logger.info(
                        f"VirtualKV Cache is allocated. #tokens: {size}, K size: "
                        f"{k_size / BYTES_PER_GB:.2f} GB, V size: {v_size / BYTES_PER_GB:.2f} GB"
                    )
                    logger.info(
                        f"Physical KV Cache limits by --mem-fraction-static: "
                        f"#tokens: {size}, K size: "
                        f"{k_size_phy / BYTES_PER_GB:.2f} GB, V size: {v_size_phy / BYTES_PER_GB:.2f} GB"
                    )

                    self.mem_usage = (k_size + v_size) / BYTES_PER_GB

                def _create_buffers(self):
                    import kvcached.integration.sglang.interfaces as kvi

                    if "cuda" not in self.device:
                        raise ValueError("ElasticMHATokenToKVPool only supports cuda device")
                    if self.page_size != 1:
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool currently only supports page_size=1 for SGLang HiCache."
                        )
                    if getattr(self, "v_head_dim", None) is not None and int(self.v_head_dim) != int(self.head_dim):
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool currently requires v_head_dim == head_dim."
                        )

                    # Initialize kvcached. TP IPC is optional and controlled by
                    # env var KVCACHED_SGLANG_TP_IPC in the interfaces module.
                    tp_rank, tp_size = 0, 1
                    try:
                        if torch.distributed.is_available() and torch.distributed.is_initialized():
                            tp_rank = int(torch.distributed.get_rank())
                            tp_size = int(torch.distributed.get_world_size())
                    except Exception:
                        tp_rank, tp_size = 0, 1

                    device_str: str | None
                    try:
                        device_str = str(self.device)
                        if ":" not in device_str:
                            device_str = None
                    except Exception:
                        device_str = None
                    kvi.init_kvcached(
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        device=device_str,
                        async_sched=True,
                        contiguous_layout=None,
                    )

                    self.k_buffer, self.v_buffer = kvi.alloc_kv_cache(
                        kvcache_shape=(
                            self.size + self.page_size,
                            self.head_num,
                            self.head_dim,
                        ),
                        dtype=self.store_dtype,
                        device=self.device,
                        num_layers=self.layer_num,
                        page_size=self.page_size,
                        attention_type="MHA",
                        kv_layout="NHD",
                    )

                    # HiCache expects pointer arrays on the device pool.
                    self.k_data_ptrs = torch.tensor(
                        [t.data_ptr() for t in self.k_buffer],
                        dtype=torch.uint64,
                        device=self.device,
                    )
                    self.v_data_ptrs = torch.tensor(
                        [t.data_ptr() for t in self.v_buffer],
                        dtype=torch.uint64,
                        device=self.device,
                    )
                    self.data_ptrs = torch.cat([self.k_data_ptrs, self.v_data_ptrs], dim=0)
                    self.data_strides = torch.tensor(
                        [math.prod(t.shape[1:]) * t.dtype.itemsize for t in (self.k_buffer + self.v_buffer)],
                        device=self.device,
                    )

                def get_kv_size_bytes_phy(self):
                    """Return the physical memory limits of the K/V buffers.

                    This limit is enforced by `--mem-fraction-static` option.
                    """
                    total_tokens = self.size + self.page_size
                    elems_per_token = self.head_num * self.head_dim
                    bytes_per_elem = self.dtype.itemsize

                    k_size_bytes = self.layer_num * total_tokens * elems_per_token * bytes_per_elem
                    v_size_bytes = k_size_bytes

                    return k_size_bytes, v_size_bytes

            setattr(mem_pool_mod, "ElasticMHATokenToKVPool", ElasticMHATokenToKVPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticMHATokenToKVPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_mem_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        """Alias MHATokenToKVPool to ElasticMHATokenToKVPool"""
        if self._is_already_patched(mem_pool_mod, "__kvcached_mempool_aliased__"):
            return True

        try:
            ElasticMHATokenToKVPool = getattr(mem_pool_mod, "ElasticMHATokenToKVPool")
            if ElasticMHATokenToKVPool is None:
                return False
            # Alias defaults so core code will use elastic variants
            mem_pool_mod.MHATokenToKVPool = ElasticMHATokenToKVPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_mempool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias memory_pool to elastic one: {e}")
            return False


class ElasticMLAMemoryPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticMLATokenToKVPool into SGLang's memory pool module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_mla_memory_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_mla_mem_pool(mem_pool_mod)
        if success:
            success &= self.alias_mla_mem_pool_to_elastic(mem_pool_mod)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_mla_mem_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticMLATokenToKVPool"""
        if hasattr(mem_pool_mod, "ElasticMLATokenToKVPool"):
            self.logger.debug("ElasticMLATokenToKVPool already exists")
            return True

        try:
            import torch

            MLATokenToKVPool = getattr(mem_pool_mod, "MLATokenToKVPool")
            KVCache = getattr(mem_pool_mod, "KVCache")

            class ElasticMLATokenToKVPool(MLATokenToKVPool):  # type: ignore
                def __init__(
                    self,
                    size: int,
                    page_size: int,
                    dtype,
                    kv_lora_rank: int,
                    qk_rope_head_dim: int,
                    layer_num: int,
                    device: str,
                    enable_memory_saver: bool,
                    start_layer: Union[int, None] = None,
                    end_layer: Union[int, None] = None,
                    *args,
                    **kwargs,
                ) -> None:
                    # Skip MLATokenToKVPool.__init__ which inlines torch.zeros
                    # buffer allocation. Call KVCache.__init__ directly and set
                    # MLA-specific attributes ourselves.
                    KVCache.__init__(
                        self,
                        size,
                        page_size,
                        dtype,
                        layer_num,
                        device,
                        enable_memory_saver,
                        start_layer,
                        end_layer,
                    )

                    # MLA-specific attributes (mirroring MLATokenToKVPool)
                    self.kv_lora_rank = kv_lora_rank
                    self.qk_rope_head_dim = qk_rope_head_dim
                    self.use_nsa = kwargs.get("use_nsa", False)
                    self.nsa_kv_cache_store_fp8 = (
                        self.use_nsa and dtype == torch.float8_e4m3fn
                    )
                    override_kv_cache_dim = kwargs.get("override_kv_cache_dim", None)
                    self.kv_cache_dim = (
                        override_kv_cache_dim
                        if self.use_nsa and self.nsa_kv_cache_store_fp8
                        else (kv_lora_rank + qk_rope_head_dim)
                    )
                    # Attributes from parent that we skip but inherited methods may need
                    self.custom_mem_pool = None

                    import kvcached.integration.sglang.interfaces as kvi

                    # Initialize kvcached and create virtual memory buffers
                    device_str: str | None
                    try:
                        device_str = str(device)
                        if ":" not in device_str:
                            device_str = None
                    except Exception:
                        device_str = None
                    kvi.init_kvcached(async_sched=True, device=device_str)

                    if "cuda" not in device:
                        raise ValueError("ElasticMLATokenToKVPool only supports cuda device")
                    self.kv_buffer = kvi.alloc_mla_kv_cache(
                        kvcache_shape=(
                            size + page_size,
                            1,
                            self.kv_cache_dim,
                        ),
                        dtype=dtype,
                        device=device,
                        num_layers=layer_num,
                        page_size=page_size,
                    )

                    self.data_ptrs = torch.tensor(
                        [x.data_ptr() for x in self.kv_buffer],
                        dtype=torch.uint64,
                        device=self.device,
                    )

                    self.cell_size = (kv_lora_rank + qk_rope_head_dim) * dtype.itemsize
                    self.kvcached_allocator = kvi.get_kv_cache_manager(
                        size + page_size, page_size, self.cell_size, layer_num,
                        num_kv_buffers=1,
                    )

                    kv_size = self.get_kv_size_bytes()
                    kv_size_phy = self.get_kv_size_bytes_phy()

                    logger.info(
                        f"VirtualKV Cache is allocated. #tokens: {size}, "
                        f"KV size: {kv_size / BYTES_PER_GB:.2f} GB"
                    )
                    logger.info(
                        f"Physical KV Cache limits by --mem-fraction-static: "
                        f"#tokens: {size}, KV size: {kv_size_phy / BYTES_PER_GB:.2f} GB"
                    )

                    self.mem_usage = kv_size / BYTES_PER_GB

                def get_kv_size_bytes_phy(self):
                    """Return the physical memory limits of the KV buffer."""
                    total_tokens = self.size + self.page_size
                    elems_per_token = self.kv_cache_dim
                    bytes_per_elem = self.dtype.itemsize

                    return self.layer_num * total_tokens * elems_per_token * bytes_per_elem

            setattr(mem_pool_mod, "ElasticMLATokenToKVPool", ElasticMLATokenToKVPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticMLATokenToKVPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_mla_mem_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        """Alias MLATokenToKVPool to ElasticMLATokenToKVPool"""
        if self._is_already_patched(mem_pool_mod, "__kvcached_mla_mempool_aliased__"):
            return True

        try:
            ElasticMLATokenToKVPool = getattr(mem_pool_mod, "ElasticMLATokenToKVPool")
            if ElasticMLATokenToKVPool is None:
                return False
            # Alias defaults so core code will use elastic variants
            mem_pool_mod.MLATokenToKVPool = ElasticMLATokenToKVPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_mla_mempool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias MLA memory_pool to elastic one: {e}")
            return False


class SchedulerMemoryLeakPatch(VersionAwarePatch, BasePatch):
    """Patch SGLang scheduler to suppress memory leak check when kvcached is enabled"""

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_memory_leak"

    def apply(self, sched_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        return self.patch_scheduler_memory_leak(sched_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_scheduler_memory_leak(self, sched_mod: types.ModuleType) -> bool:
        """Patch scheduler to suppress memory leak check when kvcached is enabled"""
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False

        target_method_name: Union[str, None] = None
        for name, fn in inspect.getmembers(Scheduler, predicate=inspect.isfunction):
            try:
                src = inspect.getsource(fn)
            except Exception:
                continue
            if "token_to_kv_pool_allocator memory leak detected!" in src or (
                "memory leak detected" in src and "token_to_kv_pool_allocator" in src
            ):
                target_method_name = name
                break

        if target_method_name is None:
            self.logger.debug("No memory leak detection method found in Scheduler")
            return False

        original = getattr(Scheduler, target_method_name)
        if self._is_already_patched(original):
            self.logger.debug("Scheduler memory leak check already patched")
            return True

        def _wrapped(self, *args: Any, **kwargs: Any):
            # Disable memory leak detection when ENABLE_KVCACHED is set
            if enable_kvcached():
                return
            return original(self, *args, **kwargs)

        self._mark_as_patched(_wrapped)
        setattr(Scheduler, target_method_name, _wrapped)
        return True
