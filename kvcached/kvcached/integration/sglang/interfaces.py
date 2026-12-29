# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import math
import os
from typing import List, Optional, Tuple

import torch

from kvcached.kv_cache_manager import KVCacheManager
from kvcached.tp_ipc_util import start_worker_listener_thread
from kvcached.utils import PAGE_SIZE, get_kvcached_logger, DEFAULT_IPC_NAME
from kvcached.vmm_ops import (
    create_kv_tensors,
    init_kvcached as _init_kvcached_impl,
    shutdown_kvcached as _shutdown_kvcached_impl,
)

logger = get_kvcached_logger()

_kvcached_initialized: bool = False
_kvcached_device = None
_async_sched = False
_tp_rank: int = 0
_tp_size: int = 1
_runtime_tp_size: int = 1

# SGLang HiCache compatibility:
# - Default to per-layer contiguous tensors (token-major contiguous layout can
#   break HiCache one-layer JIT kernel due to .view() on non-contiguous views).
_contiguous_layout: bool = False

# ServingInfo writer for InfUMA-facing serving stats
_serving_writer: Optional["ServingInfoWriter"] = None


def _env_flag(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    val = val.strip().lower()
    if val in ("1", "true", "yes", "y", "on"):
        return True
    if val in ("0", "false", "no", "n", "off"):
        return False
    return default


def _resolve_tp_ipc_enabled() -> bool:
    # kvcached TP IPC (unix socket broadcast) is optional for SGLang and is
    # disabled by default to avoid startup ordering/rank mapping issues.
    return _env_flag("KVCACHED_SGLANG_TP_IPC", False)


def _resolve_contiguous_layout(arg: Optional[bool]) -> bool:
    if arg is not None:
        return bool(arg)
    if os.getenv("KVCACHED_SGLANG_CONTIGUOUS_LAYOUT") is None:
        return False
    return _env_flag("KVCACHED_SGLANG_CONTIGUOUS_LAYOUT", False)


def _detect_tp_rank() -> int:
    """Best-effort TP rank detection from torch.distributed.

    Returns 0 when distributed is unavailable or uninitialized — that is the
    correct default for single-process deployments and for any code path that
    runs before ``init_kvcached`` has explicitly set ``_tp_rank``.

    NOTE: Extracted so the F1 lazy ServingInfoWriter bootstrap
    (`_ensure_serving_writer`) can decide rank without duplicating the
    try/except block from ElasticMHATokenToKVPool._create_buffers.
    """
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0


def _ensure_serving_writer() -> Optional["ServingInfoWriter"]:
    """Lazy-create and return the global ServingInfoWriter on TP rank 0.

    Decoupled from ``init_kvcached`` so the writer can come up under
    ``observability`` without requiring ``elastic_memory`` (the previous
    coupling caused F1: when users disabled elastic_memory, the writer was
    never created and InfUMA's is_active check stayed False forever).

    Reuses the existing module-level ``_serving_writer`` singleton, so once
    ``init_kvcached`` has been called (multi-feature setup) this function is
    a no-op for that process. On non-rank-0 processes returns None.
    """
    global _serving_writer
    if _serving_writer is not None:
        return _serving_writer
    if _detect_tp_rank() != 0:
        return None
    try:
        from kvcached.serving_info_writer import ServingInfoWriter
        ipc_name = os.getenv("KVCACHED_IPC_NAME", DEFAULT_IPC_NAME)
        _serving_writer = ServingInfoWriter(ipc_name)
        logger.info(
            "kvcached: ServingInfoWriter lazily initialized (ipc_name=%s) "
            "via _ensure_serving_writer (observability path).",
            ipc_name,
        )
    except Exception:
        logger.exception(
            "kvcached: failed to lazy-create ServingInfoWriter; "
            "InfUMA is_active will stay False"
        )
        _serving_writer = None
    return _serving_writer


def init_kvcached(
    tp_rank: int = 0,
    tp_size: int = 1,
    device: Optional[str] = None,
    async_sched: bool = False,
    contiguous_layout: Optional[bool] = None,
) -> None:
    global _kvcached_initialized, _kvcached_device, _async_sched, _tp_rank, _tp_size, _runtime_tp_size, _contiguous_layout, _serving_writer
    if _kvcached_initialized:
        return

    if device is None:
        device = f"cuda:{torch.cuda.current_device()}"

    tp_ipc_enabled = _resolve_tp_ipc_enabled()
    runtime_tp_size = max(1, int(tp_size))
    resolved_tp_size = max(1, int(tp_size)) if tp_ipc_enabled else 1
    resolved_layout = _resolve_contiguous_layout(contiguous_layout)

    _init_kvcached_impl(device, PAGE_SIZE, resolved_layout)
    _kvcached_initialized = True
    _kvcached_device = device
    _async_sched = async_sched
    _tp_rank = max(0, int(tp_rank))
    _tp_size = int(resolved_tp_size)
    _runtime_tp_size = int(runtime_tp_size)
    _contiguous_layout = bool(resolved_layout)

    if resolved_tp_size > 1:
        # Start the listener thread for tensor parallel kv cache management.
        # NOTE: rank must come from the TP process rank, not cuda device index.
        start_worker_listener_thread(int(tp_rank))

    # Initialize ServingInfoWriter for rank 0 only.
    # NOTE: Delegate to _ensure_serving_writer so the same code
    # path is shared with the observability-only bootstrap (F1). Both call
    # sites converge on the same singleton.
    if _tp_rank == 0:
        _ensure_serving_writer()


def shutdown_kvcached() -> None:
    global _kvcached_initialized, _kvcached_device, _async_sched, _tp_rank, _tp_size, _runtime_tp_size, _contiguous_layout, _serving_writer
    if not _kvcached_initialized:
        return

    # Cleanup ServingInfoWriter
    if _serving_writer is not None:
        _serving_writer.close()
        _serving_writer = None

    _shutdown_kvcached_impl()
    _kvcached_initialized = False
    _kvcached_device = None
    _async_sched = False
    _tp_rank = 0
    _tp_size = 1
    _runtime_tp_size = 1
    _contiguous_layout = False


def get_serving_writer() -> Optional["ServingInfoWriter"]:
    """Get the global ServingInfoWriter instance (rank 0 only)."""
    return _serving_writer


def alloc_kv_cache(
    kvcache_shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: str,
    num_layers: int,
    page_size: int = 1,
    attention_type: str = "MHA",  # GQA is also supported. TODO: support MLA
    kv_layout: str = "NHD",  # NHD: (num_tokens, head_num, head_dim)
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    if attention_type not in ["MHA", "GQA"]:
        raise ValueError(f"Attention type {attention_type} is not supported.")
    num_k_or_v = 2
    requested_num_tokens = kvcache_shape[0]

    if kv_layout != "NHD":
        raise ValueError(f"KV layout {kv_layout} is not supported.")

    if len(kvcache_shape) <= 2:
        raise ValueError(f"Unsupported kv cache shape: {kvcache_shape}")

    assert torch.cuda.is_available(), "CUDA is not available."
    # if page_size != 1:
    #     logger.warning("kvcached is only tested with page_size=1 for SGLang.")

    # SGLang named it "page" to be consistent with PagedAttention. But we call
    # it "block" to distinguish a KV cache block and a physical memory page.
    block_size = page_size
    block_mem_size = block_size * math.prod(kvcache_shape[1:]) * dtype.itemsize

    from kvcached.integration.sglang.virtual_geometry import virtual_buffer_bytes

    gpu_mem_bytes = torch.cuda.get_device_properties(device).total_memory
    gpu_mem_bytes_per_layer_k_or_v = virtual_buffer_bytes(
        requested_num_tokens=requested_num_tokens,
        bytes_per_token=math.prod(kvcache_shape[1:]) * dtype.itemsize,
        tensor_page_bytes=PAGE_SIZE,
        device_bytes=gpu_mem_bytes,
        num_layers=num_layers,
        num_kv_buffers=num_k_or_v,
    )
    logger.info(
        "KV virtual backing: requested_tokens=%d, bytes_per_buffer_per_layer=%d, "
        "total_virtual_bytes=%d (allocator maximum is unchanged)",
        requested_num_tokens, gpu_mem_bytes_per_layer_k_or_v,
        gpu_mem_bytes_per_layer_k_or_v * num_layers * num_k_or_v,
    )

    raw_kv_tensors = create_kv_tensors(
        gpu_mem_bytes_per_layer_k_or_v * num_k_or_v, dtype.itemsize, device, num_layers,
        num_kv_buffers=num_k_or_v,
    )

    num_blocks_per_layer = gpu_mem_bytes_per_layer_k_or_v // block_mem_size
    num_tokens = num_blocks_per_layer * block_size
    if requested_num_tokens > num_tokens:
        logger.warning(
            f"Requested {requested_num_tokens} tokens, but only {num_tokens} tokens are available."
        )

    actual_kvcache_shape: List[int] = list(kvcache_shape)
    actual_kvcache_shape[0] = block_size * num_blocks_per_layer

    k_tensors, v_tensors = [], []

    if not _contiguous_layout:
        num_eles = num_k_or_v * math.prod(actual_kvcache_shape)
        for t in raw_kv_tensors:
            t = t.view(dtype=dtype)[:num_eles].view(num_k_or_v, *actual_kvcache_shape)
            k_tensors.append(t.narrow(0, 0, 1).view(actual_kvcache_shape))
            v_tensors.append(t.narrow(0, 1, 1).view(actual_kvcache_shape))
    else:
        contiguous_shape = (num_tokens, num_layers, num_k_or_v, *actual_kvcache_shape[1:])
        num_eles = math.prod(contiguous_shape)
        contiguous_tensor = raw_kv_tensors[0].view(dtype=dtype)[:num_eles].view(contiguous_shape)
        for i in range(num_layers):
            k_tensors.append(contiguous_tensor[:, i, 0, :, :])
            v_tensors.append(contiguous_tensor[:, i, 1, :, :])

    return k_tensors, v_tensors


def alloc_mla_kv_cache(
    kvcache_shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: str,
    num_layers: int,
    page_size: int = 1,
) -> List[torch.Tensor]:
    """Allocate MLA-style KV cache with a single combined kv_buffer per layer.

    MLA uses a single buffer of shape (num_tokens, 1, kv_cache_dim) per layer
    instead of separate K and V buffers.
    """
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    num_k_or_v = 1
    requested_num_tokens = kvcache_shape[0]

    if len(kvcache_shape) <= 2:
        raise ValueError(f"Unsupported kv cache shape: {kvcache_shape}")

    assert torch.cuda.is_available(), "CUDA is not available."
    if page_size != 1:
        logger.warning("kvcached is only tested with page_size=1 for SGLang.")

    block_size = page_size
    block_mem_size = block_size * math.prod(kvcache_shape[1:]) * dtype.itemsize

    gpu_mem_bytes = torch.cuda.get_device_properties(device).total_memory
    gpu_mem_bytes_per_layer = gpu_mem_bytes // num_layers // num_k_or_v
    # round down to page size
    gpu_mem_bytes_per_layer = (gpu_mem_bytes_per_layer // PAGE_SIZE) * PAGE_SIZE

    raw_kv_tensors = create_kv_tensors(
        gpu_mem_bytes_per_layer * num_k_or_v, dtype.itemsize, device, num_layers,
        num_kv_buffers=num_k_or_v,
    )

    num_blocks_per_layer = gpu_mem_bytes_per_layer // block_mem_size
    num_tokens = num_blocks_per_layer * block_size
    if requested_num_tokens > num_tokens:
        logger.warning(
            f"Requested {requested_num_tokens} tokens, but only {num_tokens} tokens are available."
        )

    actual_kvcache_shape: List[int] = list(kvcache_shape)
    actual_kvcache_shape[0] = block_size * num_blocks_per_layer

    kv_tensors: List[torch.Tensor] = []

    if not _contiguous_layout:
        num_eles = math.prod(actual_kvcache_shape)
        for t in raw_kv_tensors:
            kv_tensors.append(t.view(dtype=dtype)[:num_eles].view(actual_kvcache_shape))
    else:
        contiguous_shape = (num_tokens, num_layers, *actual_kvcache_shape[1:])
        num_eles = math.prod(contiguous_shape)
        contiguous_tensor = raw_kv_tensors[0].view(dtype=dtype)[:num_eles].view(contiguous_shape)
        for i in range(num_layers):
            kv_tensors.append(contiguous_tensor[:, i, :, :])

    return kv_tensors


def get_kv_cache_manager(
    num_blocks: int,
    block_size: int,
    cell_size: int,
    num_layers: int,
    reserve_null_block: bool = True,
    num_kv_buffers: int = 2,
) -> KVCacheManager:
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    manager = KVCacheManager(
        num_blocks,
        block_size,
        cell_size,
        num_layers,
        tp_size=_tp_size,
        async_sched=_async_sched,
        reserve_null_block=reserve_null_block,
        num_kv_buffers=num_kv_buffers,
        contiguous_layout=_contiguous_layout,
        device=_kvcached_device,
    )
    if _runtime_tp_size > 1:
        # The page allocator TP IPC can be disabled while SGLang still runs
        # tensor-parallel scheduling. In that mode KVCacheManager.tp_size is 1
        # by design, but resize decisions must still be coordinated by the
        # SGLang scheduler to avoid TP collective divergence.
        manager._kvcached_disable_local_resize_check = True
        manager._kvcached_runtime_tp_size = int(_runtime_tp_size)
    return manager
