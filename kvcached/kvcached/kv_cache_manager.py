# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
kvcached Memory Manager

This module implements a hierarchical memory management system for KV cache:
- Pages: Large memory chunks (e.g., 2MB) that are mapped/unmapped to physical memory
- Blocks: Smaller units within pages that are allocated to store KV cache data
"""

import functools
import os
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional
import torch

from kvcached.locks import NoOpLock
from kvcached.page_allocator import PREALLOC_THREAD_TIMEOUT, Page, PageAllocator
from kvcached.tp_ipc_util import broadcast_kv_tensors_created
from kvcached.utils import CONTIGUOUS_LAYOUT, PAGE_SIZE, SANITY_CHECK, get_kvcached_logger
from kvcached.vmm_ops import kv_tensors_created

logger = get_kvcached_logger()

KV_TENSOR_WAIT_TIMEOUT: float = 10.0  # seconds


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw is not None else default
    except Exception:
        return default


def synchronized(method):
    """
    A helper decorator to synchronize access to a method.
    """

    @functools.wraps(method)
    def synchronized_method(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return synchronized_method


class KVCacheManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        cell_size: int,
        num_layers: int,
        tp_size: int = 1,
        async_sched: bool = False,
        reserve_null_block: bool = False,
        num_kv_buffers: int = 2,
        contiguous_layout: Optional[bool] = None,
        device: Optional[str] = None,
    ):
        """
        Args:
            num_blocks: Number of blocks.
            block_size: Size of each block in bytes.
            cell_size: Size of each cell in bytes.
            num_layers: Number of layers.
            tp_size: Number of tensor parallel processes.
            async_sched: Whether asynchronous scheduling is enabled.
            reserve_null_block: Whether to reserve the first block as null block
                for padding tokens. This is required by SGLang which assumes the
                first block is always reserved as padded tokens.
            num_kv_buffers: Number of KV buffers per layer (2 for MHA K+V,
                1 for MLA combined KV).
            contiguous_layout: Whether to use token-major contiguous layout.
                If None, defaults to global CONTIGUOUS_LAYOUT.
        """
        self.num_blocks = num_blocks
        self.block_mem_size = block_size * cell_size
        self.num_layers = num_layers
        self.num_kv_buffers = num_kv_buffers
        self.reserve_null_block = reserve_null_block

        # The physical page size used by kvcached page allocator.
        self.page_size = PAGE_SIZE
        # NOTE: this is the memory size of the K or V tensor in one layer
        self.mem_size = self.num_blocks * self.block_mem_size
        self.tp_size = tp_size

        resolved_layout = CONTIGUOUS_LAYOUT if contiguous_layout is None else bool(contiguous_layout)
        self.page_allocator = PageAllocator(
            self.num_layers,
            self.mem_size,
            self.page_size,
            self.tp_size,
            async_sched=async_sched,
            num_kv_buffers=self.num_kv_buffers,
            contiguous_layout=resolved_layout,
            device=device,
        )

        self.num_avail_blocks = 0  # Only count free blocks in avail_pages
        self.avail_pages: Dict[int, Page] = {}
        self.full_pages: Dict[int, Page] = {}

        self.reserved_blocks: List[int] = []
        self.null_block: Optional[list[int]] = None

        self.in_shrink: bool = False
        self.target_num_blocks: Optional[int] = None
        # NOTE: we use a no-op lock for sync scheduling to avoid overhead
        self._lock = threading.RLock() if async_sched else NoOpLock()

        # Cooldown for resize target checks to avoid frequent IPC reads.
        self._resize_check_cooldown_s: float = 0.5  # 500ms
        self._last_resize_check_time: float = 0.0
        self._cached_resize_target: Optional[int] = None

        # Event used to signal that _post_init() has finished.
        self._post_init_done = threading.Event()
        # Launch _post_init in the background; it will block until KV tensors
        # exist, then complete the remaining setup (reserve null block, start
        # pre-alloc thread) and finally set the event.
        threading.Thread(target=self._post_init, daemon=True).start()

    def _post_init(self):
        if self.null_block is not None:
            return

        def _check_kv_tensors_created():
            if self.tp_size > 1:
                return broadcast_kv_tensors_created(self.tp_size)
            else:
                return kv_tensors_created()

        try:
            total_wait = 0.0
            while not _check_kv_tensors_created():
                if total_wait >= KV_TENSOR_WAIT_TIMEOUT:
                    raise TimeoutError("KV tensors not created after "
                                       f"{KV_TENSOR_WAIT_TIMEOUT} seconds")
                time.sleep(0.001)  # 1ms
                total_wait += 0.001
            # KV tensors created now
            # Possibly reserve the first block as null block for padding tokens
            self._reserve_null_block()

            self.page_allocator.start_prealloc_thread()
        except Exception as e:
            logger.error(
                f"Error during KVCacheManager post-initialization: {e}")
            # Set the event even on error to unblock waiting threads
            raise
        finally:
            self._post_init_done.set()

    def _wait_post_init(self):
        if not self._post_init_done.is_set():
            self._post_init_done.wait()

    def _reserve_null_block(self) -> None:
        """
        Reserve the first block as null block for padding tokens.
        """
        if self.reserve_null_block:
            self.null_block = self._alloc(1, _skip_wait=True)
            if self.null_block != [0]:
                logger.error(f"Failed to reserve null block, got {self.null_block}")
                raise RuntimeError("Failed to reserve null block at index 0")
        else:
            self.null_block = None


    def _check_resize_target_cached(self) -> Optional[int]:
        """Return resize target from IPC, with cooldown to avoid frequent reads.

        Returns the new mem_size if a resize is needed, None otherwise.
        Must be called under self._lock.
        """
        now = time.monotonic()
        if now - self._last_resize_check_time < self._resize_check_cooldown_s:
            return self._cached_resize_target
        self._last_resize_check_time = now
        self._cached_resize_target = (
            self.page_allocator.mem_info_tracker.check_and_get_resize_target(
                self.mem_size, self.num_layers, self.num_kv_buffers
            )
        )
        return self._cached_resize_target

    def _should_defer_shrink(self, new_mem_size: int) -> bool:
        """Defer a shrink that would need eviction (inuse>target) until decode
        naturally drains inuse<=target — a cheap, freeze-free shrink — or a
        deadline elapses (then force). Deferring does NOT enter in_shrink, so the
        pool keeps full budget (no admission/decode cap) and cannot OOM — unlike
        deferring inside in_shrink. Default off.
        ponytail: opportunistic — under sustained saturation inuse may never dip
        to target, so the deadline is the fallback."""
        if not _env_flag("KVCACHED_SHRINK_LOWLOAD_WINDOW", False):
            return False
        if new_mem_size >= self.mem_size:  # expand / noop: never defer
            self._shrink_defer_target = None
            return False
        target_pages = new_mem_size // self.page_allocator.page_size
        if self.page_allocator.get_num_inuse_pages() <= target_pages:
            self._shrink_defer_target = None  # low load: apply now (free shrink)
            return False
        now_ms = time.monotonic() * 1000.0
        grace = float(_env_int("KVCACHED_SHRINK_LOWLOAD_DEADLINE_MS", 5000))
        if getattr(self, "_shrink_defer_target", None) != new_mem_size:
            self._shrink_defer_target = new_mem_size
            self._shrink_defer_deadline = now_ms + grace
            return True
        if now_ms >= getattr(self, "_shrink_defer_deadline", 0.0):
            self._shrink_defer_target = None  # deadline: force now
            return False
        return True

    @synchronized
    def read_resize_target(self) -> int:
        """Read the absolute external resize target.

        In TP integrations this is called only on one rank, then broadcast to
        peers so all ranks make the same resize/shrink decision.
        """
        self._wait_post_init()
        return self.page_allocator.mem_info_tracker.read_resize_target(
            self.num_layers, self.num_kv_buffers
        )

    def alloc(self, need_size: int) -> Optional[List[int]]:
        return self._alloc(need_size)

    def alloc_tensor(self, need_size: int) -> Optional[torch.Tensor]:
        """Allocate and return a CPU int64 tensor directly, avoiding list→tensor conversion."""
        indices = self._alloc(need_size)
        if indices is None:
            return None
        return torch.tensor(indices, dtype=torch.int64)

    @synchronized
    def maybe_apply_resize_target(self) -> bool:
        """Apply the external resize target, if any.

        This is used by the SGLang integration to ensure the resize decision is
        applied *before* SGLang's eviction logic runs, so eviction sees the
        post-resize capacity.
        """
        self._wait_post_init()
        new_mem_size = self._check_resize_target_cached()
        if new_mem_size is None:
            return False
        if self._should_defer_shrink(new_mem_size):
            return False
        return self._resize_locked(new_mem_size)

    @synchronized
    def _alloc(self,
               need_size: int,
               _skip_wait: bool = False) -> Optional[List[int]]:
        if not _skip_wait:
            # Normal callers must wait until background initialisation is
            # finished and then perform the usual capacity check.
            self._wait_post_init()

        # Note: external shrinking is applied before SGLang eviction (via patches)
        # to avoid shrinking *after* eviction, which can re-introduce OOM. Here we
        # only auto-apply expansions (they are safe to do inside alloc).
        disable_local_resize_check = bool(
            getattr(self, "_kvcached_disable_local_resize_check", False)
        )
        if (
            not disable_local_resize_check
            or _env_flag("KVCACHED_ALLOW_TP_LOCAL_RESIZE_CHECK", False)
        ):
            new_mem_size = self._check_resize_target_cached()
            if new_mem_size is not None and new_mem_size > self.mem_size:
                # Avoid nested lock acquisition by resizing under the current lock.
                self._resize_locked(new_mem_size)
            elif (new_mem_size is not None and new_mem_size < self.mem_size
                    and not self._should_defer_shrink(new_mem_size)):
                self.in_shrink = True
                self.target_num_blocks = new_mem_size // self.block_mem_size
                self.free_reserved()

        # Reusing blocks in mapped pages consumes no additional physical
        # memory.  Querying device-wide free memory here on every decode step
        # can serialize the CUDA driver across co-located engines.  New page
        # allocations still require the physical guard; a pending shrink must
        # also retain its target/admission checks even for mapped blocks.
        mapped_available = self.num_avail_blocks + len(self.reserved_blocks)
        if (
            self.in_shrink or mapped_available < need_size
        ) and self.available_size() < need_size:
            return None

        ret_index = []
        page: Optional[Page] = None

        remaining_need = need_size

        if self.reserved_blocks:  # Try to allocate from reserved blocks first
            num_from_reserved = min(len(self.reserved_blocks), remaining_need)
            # ret_index is empty before so we directly assign it
            ret_index = self.reserved_blocks[:num_from_reserved]
            self.reserved_blocks = self.reserved_blocks[num_from_reserved:]
            remaining_need -= num_from_reserved

        while remaining_need > 0:  # Allocate the remaining blocks from pages
            if not self.avail_pages:
                page = self.page_allocator.alloc_page()
                page.init(self.block_mem_size)
                self.num_avail_blocks += page.num_free_blocks()
            else:
                _, page = self.avail_pages.popitem()
            num_from_page = min(page.num_free_blocks(), remaining_need)
            alloced_index = page.alloc(num_from_page)
            ret_index.extend(alloced_index)
            if page.full():
                self.full_pages[page.page_id] = page
            else:
                self.avail_pages[page.page_id] = page

            self.num_avail_blocks -= num_from_page
            remaining_need -= num_from_page

        return ret_index

    @synchronized
    def free(self, indices: List[int]):
        self._wait_post_init()

        if len(indices) == 0:
            return  # Nothing to free

        if SANITY_CHECK:
            for idx in indices:
                if idx in self.reserved_blocks:
                    raise ValueError(f"Freed index {idx} is in "
                                     " reserved_blocks, which is not allowed.")

        # Group indices by page_id
        idx_dict = defaultdict(list)
        for idx in indices:
            page_id = self.page_allocator.get_page_id(idx, self.block_mem_size)
            idx_dict[page_id].append(idx)

        pages_to_free: List[int] = []
        for page_id, idxs in idx_dict.items():
            # Find the page - it must be in either full_pages or avail_pages
            page = None
            if page_id in self.full_pages:
                page = self.full_pages.pop(page_id)
            elif page_id in self.avail_pages:
                page = self.avail_pages.pop(page_id)
            else:
                if SANITY_CHECK:
                    # This is a serious error - the page should exist
                    raise ValueError(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"This indicates a serious state inconsistency.")
                else:
                    logger.error(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"Skipping to avoid crash, but this indicates a serious bug."
                    )
                    continue

            self.num_avail_blocks += len(idxs)
            page.free_batch(idxs)

            if page.empty():
                pages_to_free.append(page.page_id)
                self.num_avail_blocks -= page.num_free_blocks()
            else:
                self.avail_pages[page_id] = page

        if pages_to_free:
            rank = (torch.distributed.get_rank()
                    if torch.distributed.is_initialized() else 0)
            logger.debug(f"Rank {rank} Freeing pages: {pages_to_free}")
            self.page_allocator.free_pages(pages_to_free)

        if self.in_shrink and self.target_num_blocks is not None:
            if self._get_num_alloced_blocks() <= self.target_num_blocks:
                new_mem_size = self.target_num_blocks * self.block_mem_size
                # Only mark shrink as finished if the allocator actually resized.
                # Otherwise, we may desync `mem_size` and `num_total_pages`, which
                # can allow allocations to grow past the requested limit.
                if self.page_allocator.resize(new_mem_size):
                    # Keep the current limit in sync with the allocator.
                    self.mem_size = new_mem_size
                    self.in_shrink = False
                    self.target_num_blocks = None
                    self.page_allocator.end_defer_reclaim()

    @synchronized
    def free_tensor(self, indices_tensor: torch.Tensor):
        """Free blocks given as a CPU tensor. Avoids Python-loop page grouping."""
        self._wait_post_init()

        if indices_tensor.numel() == 0:
            return

        # Vectorised page-id computation (all on CPU tensor, no Python loop).
        page_ids = indices_tensor * self.block_mem_size // self.page_allocator.page_size

        # Group by page_id using torch.unique + splits.
        sorted_page_ids, sort_idx = torch.sort(page_ids)
        sorted_indices = indices_tensor[sort_idx]
        unique_pages, counts = torch.unique_consecutive(sorted_page_ids, return_counts=True)

        pages_to_free: List[int] = []
        offset = 0
        for i in range(unique_pages.numel()):
            page_id = int(unique_pages[i].item())
            cnt = int(counts[i].item())
            idxs = sorted_indices[offset:offset + cnt].tolist()
            offset += cnt

            page = None
            if page_id in self.full_pages:
                page = self.full_pages.pop(page_id)
            elif page_id in self.avail_pages:
                page = self.avail_pages.pop(page_id)
            else:
                if SANITY_CHECK:
                    raise ValueError(
                        f"Page {page_id} not found in avail_pages or full_pages.")
                else:
                    logger.error(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"Skipping.")
                    continue

            self.num_avail_blocks += cnt
            page.free_batch(idxs)

            if page.empty():
                pages_to_free.append(page.page_id)
                self.num_avail_blocks -= page.num_free_blocks()
            else:
                self.avail_pages[page_id] = page

        if pages_to_free:
            logger.debug(f"Rank {torch.distributed.get_rank()} Freeing pages: {pages_to_free}")
            self.page_allocator.free_pages(pages_to_free)

        if self.in_shrink and self.target_num_blocks is not None:
            if self._get_num_alloced_blocks() <= self.target_num_blocks:
                new_mem_size = self.target_num_blocks * self.block_mem_size
                if self.page_allocator.resize(new_mem_size):
                    self.mem_size = new_mem_size
                    self.in_shrink = False
                    self.target_num_blocks = None
                    self.page_allocator.end_defer_reclaim()

    @synchronized
    def try_to_reserve(self, need_size: int) -> bool:
        self._wait_post_init()
        if self.available_size() < need_size:
            return False
        reserved = self.alloc(need_size)
        if reserved is None:
            logger.warning("Failed to reserve blocks.")
            return False
        self.reserved_blocks.extend(reserved)
        return True

    @synchronized
    def free_reserved(self):
        if self.reserved_blocks:
            self.free(self.reserved_blocks)
            self.reserved_blocks.clear()

    @synchronized
    def resize(self, new_mem_size: int):
        """
        Reset the limit of the K or V tensor in one layer.
        new_mem_size: the memory size of the K or V tensor in one layer
        """
        return self._resize_locked(new_mem_size)

    def _resize_locked(self, new_mem_size: int) -> bool:
        self._wait_post_init()
        assert new_mem_size > 0, "new_mem_size must be positive"

        # Invalidate the cached resize target so the next check re-reads IPC.
        self._cached_resize_target = None
        self._last_resize_check_time = 0.0

        # If there are reserved blocks, free them proactively to reduce
        # fragmentation and maximize the chance of shrinking successfully.
        if self.reserved_blocks:
            self.free_reserved()

        if self.page_allocator.resize(new_mem_size):
            self.mem_size = new_mem_size
            if self.in_shrink:
                self.in_shrink = False
                self.target_num_blocks = None
                self.page_allocator.end_defer_reclaim()
            return True

        # A failed growth request is a terminal capacity rejection, not a
        # deferred shrink.  Marking it as in_shrink would make admission wait
        # for a target that the startup virtual tensors can never represent.
        target_num_pages = new_mem_size // self.page_allocator.page_size
        if target_num_pages > self.page_allocator.get_num_total_pages():
            logger.error(
                "Rejected KV growth outside the CMM native capacity: "
                f"requested_pages={target_num_pages}, "
                f"current_pages={self.page_allocator.get_num_total_pages()}")
            return False

        # If shrinking is blocked by in-use pages, try to evict radix cache
        # entries (not participating in compute) to free whole physical pages.
        num_inuse_pages = self.page_allocator.get_num_inuse_pages()
        if target_num_pages < num_inuse_pages:
            caches = list(getattr(self, "_kvcached_radix_caches", []))
            if caches:
                # Arm deferred reclaim-unmap (see page_allocator) so pages freed
                # by eviction — and, if eviction can't reach target, by decode
                # during the in_shrink window — unmap on a background thread
                # instead of synchronously freezing the scheduler. No-op unless
                # KVCACHED_SHRINK_DEFER_RECLAIM is set. Kept armed past eviction
                # and disarmed only when the shrink resolves (see free()).
                self.page_allocator.begin_defer_reclaim(target_num_pages)
                try:
                    self._lock.release()
                    for cache in caches:
                        evict_fn = getattr(cache, "_kvcached_evict_pages_for_shrink", None)
                        if evict_fn is None:
                            continue
                        try:
                            evict_fn(target_num_pages)
                        except Exception as e:
                            logger.warning(
                                f"Radix cache shrink eviction failed: {e}")
                finally:
                    self._lock.acquire()

                if self.page_allocator.resize(new_mem_size):
                    self.mem_size = new_mem_size
                    if self.in_shrink:
                        self.in_shrink = False
                        self.target_num_blocks = None
                    self.page_allocator.end_defer_reclaim()
                    return True

        # Still failed to resize due to too many in-use blocks; fall back to the
        # existing deferred shrink mechanism. Reclaim-unmap stays armed through
        # the in_shrink window so decode's frees also unmap in the background.
        self.in_shrink = True
        self.target_num_blocks = new_mem_size // self.block_mem_size
        self.page_allocator.begin_defer_reclaim(target_num_pages)
        self.free_reserved()
        return False

    @synchronized
    def trim(self) -> None:
        """
        Trim the reserved pages to free up physical memory.
        """
        self._wait_post_init()
        self.page_allocator.trim()

    @synchronized
    def available_size(self) -> int:
        """Return admission capacity, including the optional physical guard."""

        return self._available_size_locked(include_physical_guard=True)

    @synchronized
    def logical_available_size(self) -> int:
        """Return capacity inside this component's committed byte budget.

        CMM observation uses this non-CUDA query at scheduler safe points.
        The admission path continues to call :meth:`available_size`, where the
        optional device-wide physical guard remains authoritative.  A global
        pool transaction is donor-first, so observing its component-local
        logical headroom does not weaken physical allocation safety.
        """

        return self._available_size_locked(include_physical_guard=False)

    def _available_size_locked(self, *, include_physical_guard: bool) -> int:
        avail_blocks = self.num_avail_blocks + len(self.reserved_blocks)
        virtual_free_pages = self.page_allocator.get_num_free_pages()
        if include_physical_guard and self.page_allocator._physical_guard_active():
            reserved_pages = self.page_allocator.get_num_reserved_pages()
            if (virtual_free_pages <= reserved_pages
                    and _env_flag("KVCACHED_MAPPED_CAPACITY_FASTPATH", True)):
                # All potentially allocatable pages already own physical
                # mappings (or there are no free pages). Device-wide free
                # memory cannot limit reuse of those mappings. Keep the TP
                # minimum reduction at its existing scheduler boundary.
                free_pages = virtual_free_pages
            else:
                physical_free_pages = (
                    self.page_allocator.get_avail_physical_pages()
                    + reserved_pages
                )
                free_pages = min(virtual_free_pages, physical_free_pages)
        else:
            # External resize targets are treated as the source of truth
            # for capacity. Avoid local torch.cuda.mem_get_info() here:
            # co-located workloads can differ across TP devices and make
            # scheduler admission diverge even when the external budget is
            # globally consistent.
            free_pages = virtual_free_pages
        blocks_from_free_pages = free_pages * Page.get_num_blocks(
            self.page_size, self.block_mem_size)
        if self.in_shrink:
            # During in_shrink, instead of a full admission blackout (which
            # persists until decode drains below target), admit up to the shrink
            # target: cap = target - already-alloced blocks. The min() with the
            # physically-available contribution keeps available_size usable as
            # the _alloc OOM guard and never admits past the donation target.
            # TP=1 only: at TP>1 per-rank inuse divergence would desync the
            # batch, so admit no new pages there.
            if (self.target_num_blocks is not None and self.tp_size <= 1
                    and _env_flag("KVCACHED_SHRINK_ADMIT_TO_TARGET", True)):
                cap = max(0, int(self.target_num_blocks)
                          - self._get_num_alloced_blocks())
                return min(avail_blocks + blocks_from_free_pages, cap)
            return avail_blocks
        return avail_blocks + blocks_from_free_pages

    @synchronized
    def get_mapped_memory_size(self, unit='bytes') -> float:
        """Get memory usage in specified unit (bytes, kb, mb, gb)."""
        memory_bytes = (self.page_allocator.get_num_inuse_pages() *
                        self.num_layers * self.page_size *
                        self.num_kv_buffers)

        if unit == 'bytes':
            return memory_bytes
        elif unit == 'kb':
            return memory_bytes / 1024
        elif unit == 'mb':
            return memory_bytes / (1024**2)
        elif unit == 'gb':
            return memory_bytes / (1024**3)
        else:
            raise ValueError(f"Unknown unit: {unit}")

    @synchronized
    def clear(self):
        """
        Free all allocated blocks and reset the allocator to initial state.
        """

        self._wait_post_init()
        prealloc_paused = self.page_allocator.pause_prealloc(
            timeout=PREALLOC_THREAD_TIMEOUT
        )
        clear_success = False

        try:
            # Flush any deferred reclaim-unmap so no page is left mapped-but-
            # untracked before we rebuild allocator state.
            self.page_allocator.drain_reclaim_unmap()

            # Clear reserved blocks
            self.free_reserved()

            # Free all blocks from avail_pages and full_pages
            pages_to_free: List[int] = []
            for page in self.avail_pages.values():
                pages_to_free.append(page.page_id)
            for page in self.full_pages.values():
                pages_to_free.append(page.page_id)
            if pages_to_free:
                self.page_allocator.free_pages(pages_to_free)
            self.avail_pages.clear()
            self.full_pages.clear()

            # Trim the page allocator to free up reserved pages
            self.trim()

            # If an external resize target is pending, reconcile it while the
            # allocator is empty.  Otherwise _reserve_null_block() would see
            # target < mem_size in _alloc(), re-enter in_shrink, and refuse to
            # allocate block 0 from free pages.
            resize_target = self._check_resize_target_cached()
            if resize_target is not None:
                if self.page_allocator.resize(resize_target):
                    self.mem_size = resize_target

            self.target_num_blocks = None
            self.in_shrink = False
            self.page_allocator.end_defer_reclaim()
            self.num_avail_blocks = 0
            self._cached_resize_target = None
            self._last_resize_check_time = 0.0

            # Restore lowest-page-first allocation order before re-reserving the
            # null block. SGLang assumes flush_cache() recreates block 0.
            self.page_allocator.restore_free_page_order()

            # Possibly reserve the first block as null block for padding tokens
            self._reserve_null_block()
            clear_success = True
        finally:
            if prealloc_paused and clear_success:
                self.page_allocator.resume_prealloc()
            elif prealloc_paused:
                logger.warning(
                    "Leaving page preallocation paused after failed KV cache clear"
                )

    # Private methods
    @synchronized
    def _get_num_alloced_blocks(self) -> int:
        # Blocks from fully allocated pages
        blocks_from_full_pages = len(self.full_pages) * Page.get_num_blocks(
            self.page_size, self.block_mem_size)
        # Blocks from partially allocated pages. num_avail_blocks is the number
        # of free blocks in the partially allocated pages so the number of
        # allocated blocks is the total number of blocks in the partially
        # allocated pages minus the number of free blocks.
        blocks_from_avail_pages = len(self.avail_pages) * Page.get_num_blocks(
            self.page_size, self.block_mem_size) - self.num_avail_blocks
        # Blocks from reserved blocks
        blocks_from_reserved_blocks = len(self.reserved_blocks)
        return (blocks_from_full_pages + blocks_from_avail_pages +
                blocks_from_reserved_blocks)
