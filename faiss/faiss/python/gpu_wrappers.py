# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# @nolint

# not linting this file because it imports * from swigfaiss, which
# causes a ton of useless warnings.

import os
import concurrent.futures
import time

import numpy as np

from faiss.loader import *
from faiss.array_conversions import vector_to_array


###########################################
# GPU functions
###########################################


def index_cpu_to_gpu_multiple_py(resources, index, co=None, gpus=None):
    """ builds the C++ vectors for the GPU indices and the
    resources. Handles the case where the resources are assigned to
    the list of GPUs """
    if gpus is None:
        gpus = range(len(resources))
    vres = GpuResourcesVector()
    vdev = Int32Vector()
    for i, res in zip(gpus, resources):
        vdev.push_back(i)
        vres.push_back(res)
    if isinstance(index, IndexBinary):
        return index_binary_cpu_to_gpu_multiple(vres, vdev, index, co)
    else:
        return index_cpu_to_gpu_multiple(vres, vdev, index, co)


def index_cpu_to_all_gpus(index, co=None, ngpu=-1):
    index_gpu = index_cpu_to_gpus_list(index, co=co, gpus=None, ngpu=ngpu)
    return index_gpu


def index_cpu_to_gpus_list(index, co=None, gpus=None, ngpu=-1):
    """ Here we can pass list of GPU ids as a parameter or ngpu to
    use first n GPU's. gpus mut be a list or None.
    co is a GpuMultipleClonerOptions
    """
    if (gpus is None) and (ngpu == -1):  # All blank
        gpus = range(get_num_gpus())
    elif (gpus is None) and (ngpu != -1):  # Get number of GPU's only
        gpus = range(ngpu)
    res = [StandardGpuResources() for _ in gpus]
    index_gpu = index_cpu_to_gpu_multiple_py(res, index, co, gpus)
    return index_gpu

# NOTE: def _compute_ivf_list_assignment(cpu_index, ngpu: int, shard_type: int):
    """
    Compute list_ids_per_shard and list_to_shard for IVF nlist-based sharding.

    shard_type:
      - 4: contiguous nlist ranges
      - 5: greedy load-balanced bin packing by IVFLists bytes
    """
    if cpu_index is None:
        raise ValueError("cpu_index must not be None")
    if ngpu <= 0:
        raise ValueError("ngpu must be > 0")
    if not hasattr(cpu_index, "nlist") or not hasattr(cpu_index, "invlists"):
        raise TypeError("cpu_index must be an IVF index exposing nlist/invlists")

    nlist = int(getattr(cpu_index, "nlist", 0))
    if nlist <= 0:
        raise ValueError("cpu_index.nlist must be > 0")

    if shard_type == 4:
        list_ids_per_shard = []
        list_to_shard = [0] * nlist
        for s in range(ngpu):
            i0 = s * nlist // ngpu
            i1 = (s + 1) * nlist // ngpu
            ids = list(range(i0, i1))
            list_ids_per_shard.append(ids)
            for lid in ids:
                list_to_shard[int(lid)] = int(s)
        return list_ids_per_shard, list_to_shard

    if shard_type == 5:
        invlists = cpu_index.invlists
        code_size = int(getattr(invlists, "code_size", 0))
        if code_size <= 0:
            raise ValueError("cpu_index.invlists.code_size must be > 0")

        # idx_t is int64 in Python bindings; use 8 bytes for ID storage.
        id_bytes = 8

        list_bytes = []
        for lid in range(nlist):
            # NOTE: # Do not silently mask binding/runtime failures here; incorrect sizes
            # lead to incorrect sharding decisions that are hard to debug.
            sz = int(invlists.list_size(int(lid)))
            list_bytes.append(sz * (code_size + id_bytes))

        sorted_by_size = list(range(nlist))
        sorted_by_size.sort(key=lambda lid: list_bytes[lid], reverse=True)

        shard_bytes = [0] * ngpu
        list_ids_per_shard = [[] for _ in range(ngpu)]
        list_to_shard = [0] * nlist

        for lid in sorted_by_size:
            # Assign to shard with minimal current bytes.
            best = 0
            for s in range(1, ngpu):
                if shard_bytes[s] < shard_bytes[best]:
                    best = s
            list_ids_per_shard[best].append(int(lid))
            list_to_shard[int(lid)] = int(best)
            shard_bytes[best] += int(list_bytes[lid])

        return list_ids_per_shard, list_to_shard

    raise ValueError(f"unsupported shard_type: {shard_type!r} (expected 4 or 5)")


def build_sharded_ivfflat_cpu_offload_index(
    cpu_index,
    *,
    ngpu: int = -1,
    gpus=None,
    resources=None,
    shard_type: int = 5,
    preload_list_ids_per_shard=None,
    use_cuvs: bool = False,
    shard_threaded: bool = True,
):
    """
    Build a multi-GPU sharded IndexShardsIVF where each shard is a GpuIndexIVFFlat
    initialized via copyFromSelective from a per-shard CPU IndexIVFFlat backing.

    This enables IvfListMissPolicy::CpuOffload to work correctly under
    IndexShardsIVF::search (which calls search_preassigned on each shard),
    because each shard has a valid external CPU backing for its owned lists.

    Parameters
    ----------
    shard_threaded : bool, default True
        Forwarded to IndexShardsIVF as the ``threaded`` flag (3rd ctor arg).
        True = shards run via the internal thread pool (current behavior; allows
        GPU cross-shard overlap). False = shards run sequentially in the calling
        thread, letting each shard's externalIndex_ search use the full OMP team
        without cross-shard CPU oversubscription. See
        docs/cpu_offload_highrps_AUDIT.md INV-SH-1/2 and §5.1.
Returns
    -------
    index_shards : IndexShardsIVF
        Multi-GPU sharded index
    cpu_backings : list[IndexIVFFlat]
        Per-shard CPU backing indices (kept alive via referenced_objects)
    list_ids_per_shard : list[list[int]]
        Owned list IDs per shard
    list_to_shard : list[int]
        Mapping list_id -> shard_id
    """
    if cpu_index is None:
        raise ValueError("cpu_index must not be None")

    if ngpu == -1 and gpus is None:
        ngpu = get_num_gpus()
    if gpus is None:
        if ngpu <= 0:
            raise ValueError("ngpu must be > 0 when gpus is None")
        gpus = list(range(int(ngpu)))
    else:
        gpus = list(gpus)
        if not gpus:
            raise ValueError("gpus must not be empty")
        ngpu = len(gpus)

    if get_num_gpus() < ngpu:
        raise RuntimeError(
            f"requested ngpu={ngpu}, but only {get_num_gpus()} GPUs are available"
        )

    list_ids_per_shard, list_to_shard = _compute_ivf_list_assignment(
        cpu_index, ngpu=ngpu, shard_type=int(shard_type)
    )

    if preload_list_ids_per_shard is None:
        preload_list_ids_per_shard = [[] for _ in range(ngpu)]
    if len(preload_list_ids_per_shard) != ngpu:
        raise ValueError(
            "preload_list_ids_per_shard length must match number of shards"
        )

    if resources is None:
        resources = [StandardGpuResources() for _ in range(ngpu)]
    if len(resources) != ngpu:
        raise ValueError("resources length must match number of shards")

    if not hasattr(cpu_index, "d") or not hasattr(cpu_index, "nlist"):
        raise TypeError("cpu_index must expose d and nlist")

    d = int(getattr(cpu_index, "d", 0))
    nlist = int(getattr(cpu_index, "nlist", 0))
    metric = int(getattr(cpu_index, "metric_type", 1))

    if not hasattr(cpu_index, "quantizer"):
        raise TypeError("cpu_index must expose quantizer")

    quantizer = cpu_index.quantizer
    index_shards = IndexShardsIVF(quantizer, nlist, bool(shard_threaded), False)

    cpu_backings = []
    for shard_id, dev in enumerate(gpus):
        # Per-shard CPU backing index (contains only owned IVF lists).
        cpu_shard = IndexIVFFlat(quantizer, d, nlist, metric)
        cpu_shard.nprobe = int(getattr(cpu_index, "nprobe", 1))
        cpu_shard.is_trained = bool(getattr(cpu_index, "is_trained", True))

        owned = list_ids_per_shard[shard_id]
        if owned:
            v_owned = Int64Vector()
            for lid in owned:
                v_owned.push_back(int(lid))
            cpu_index.copy_lists_to(cpu_shard, v_owned)

        cpu_backings.append(cpu_shard)

        cfg = GpuIndexIVFFlatConfig()
        cfg.device = int(dev)
        cfg.use_cuvs = bool(use_cuvs)

        gpu_shard = GpuIndexIVFFlat(resources[shard_id], d, nlist, metric, cfg)

        preload_ids = preload_list_ids_per_shard[shard_id] or []
        init_ivf_lists_from_cpu(gpu_shard, cpu_shard, preload_ids)
        gpu_shard.nprobe = int(getattr(cpu_index, "nprobe", 1))

        index_shards.add_shard(gpu_shard)

    # Enable evict/load forwarding on the sharded index.
    if hasattr(index_shards, "setListToShardMapping"):
        v_map = Int32Vector()
        for owner in list_to_shard:
            v_map.push_back(int(owner))
        index_shards.setListToShardMapping(v_map)

    # Keep CPU backings alive for the lifetime of the sharded index.
    if not hasattr(index_shards, "referenced_objects"):
        index_shards.referenced_objects = []
    index_shards.referenced_objects.extend(cpu_backings)

    return index_shards, cpu_backings, list_ids_per_shard, list_to_shard

# NOTE: This function is used to convert a list of list IDs to a Int64Vector
def _to_int64_vector(list_ids):
    v = Int64Vector()
    if np.isscalar(list_ids):
        v.push_back(int(list_ids))
        return v
    for val in np.asarray(list_ids, dtype=np.int64).ravel():
        v.push_back(int(val))
    return v

# NOTE: This function is used to convert a UInt64Vector to a numpy array using efficient memory copy
def _uint64_vector_to_numpy(vec):
    """Convert UInt64Vector to numpy array using efficient memory copy."""
    return vector_to_array(vec)

# NOTE: This function is used to evict a single IVF list (centroid) to CPU memory and free GPU memory
def evict_ivf_lists(index, list_ids):
    """Evict IVF lists (centroids) to CPU memory and return reclaimed bytes."""
    if np.isscalar(list_ids):
        res = index.evictCentroidToCpu(int(list_ids))
        _emit_swap_event("evict", list_ids, res)
        return res
    v = _to_int64_vector(list_ids)
    out = index.evictCentroidsToCpu(v)
    res = _uint64_vector_to_numpy(out)
    _emit_swap_event("evict", list_ids, res)
    return res

# NOTE: This function is used to load a single IVF list (centroid) from CPU memory back to GPU
def load_ivf_lists(index, list_ids, allocation_domain=None):
    """Load IVF lists to GPU and return loaded bytes.

    ``allocation_domain`` may be ``"backing"`` (prefer chunks retained at
    the low budget) or ``"fresh"`` (prefer chunks added by the latest
    expansion). The native allocator fails open to global best-fit when the
    preferred domain cannot fit an allocation, so this hint cannot change the
    selected resident set.
    """
    if allocation_domain not in (None, "backing", "fresh"):
        raise ValueError(
            f"unknown IVF allocation domain: {allocation_domain!r}"
        )

    if allocation_domain is None and np.isscalar(list_ids):
        res = index.loadCentroidToGpu(int(list_ids))
        _emit_swap_event("load", list_ids, res)
        return res

    v = _to_int64_vector(list_ids)
    if allocation_domain == "backing":
        method_name = "loadCentroidsToGpuInBackingExtent"
    elif allocation_domain == "fresh":
        method_name = "loadCentroidsToGpuInFreshExtent"
    else:
        method_name = "loadCentroidsToGpu"
    method = getattr(index, method_name, None)
    if method is None:
        raise RuntimeError(
            f"{method_name} is unavailable; rebuild Faiss through faiss/script"
        )
    out = method(v)
    converted = _uint64_vector_to_numpy(out)
    if np.isscalar(list_ids):
        res = int(converted[0])
    else:
        res = converted
    _emit_swap_event("load", list_ids, res)
    return res


def move_ivf_lists_to_backing_extent(index, list_ids):
    """Move only resident IVF lists touching fresh chunks into backing."""
    method = getattr(index, "moveCentroidsToBackingExtent", None)
    if method is None:
        raise RuntimeError(
            "moveCentroidsToBackingExtent is unavailable; rebuild Faiss "
            "through faiss/script"
        )
    v = _to_int64_vector(list_ids)
    out = method(v)
    converted = _uint64_vector_to_numpy(out)
    if np.isscalar(list_ids):
        res = int(converted[0])
    else:
        res = converted
    # Promotion performs one logical eviction and load for each non-zero row.
    # Emit both so existing observability accounts physical migration traffic.
    _emit_swap_event("evict", list_ids, res)
    _emit_swap_event("load", list_ids, res)
    return res


# ─── Observability hook ──────────────────────────────────────────────────────
# NOTE: Optional per-event swap hook. Every call to
# ``evict_ivf_lists`` / ``load_ivf_lists`` (which is how all Python-side
# evict/load flows — auto-fetch, watermark eviction, chunk-aware load,
# compact drain+reload — reach the C++ side) fires this hook when set.
# ``EngineObservabilityLogger`` registers itself in ``start()`` and
# unregisters in ``shutdown()``. Hook receives
# ``(op: str, list_ids, result)`` where ``op`` is "evict" or "load",
# ``list_ids`` is the exact value passed in (scalar or iterable), and
# ``result`` is the wrapper's return value (scalar bytes freed/loaded, or
# a numpy array of per-list bytes when called with an iterable).
_swap_event_hook = None  # type: ignore
_profile_swap_event_hook = None  # type: ignore


def _emit_swap_event(op, list_ids, result):
    hook = _swap_event_hook
    try:
        import sys as _sys
        caller = _sys._getframe(2).f_code.co_name  # skip _emit + wrapper frames
    except Exception:
        caller = ""
    if hook is not None:
        try:
            hook(op, list_ids, result, caller)
        except Exception:
            pass
    profile_hook = _profile_swap_event_hook
    if profile_hook is not None:
        try:
            profile_hook(op, list_ids, result, caller)
        except Exception:
            pass
    # NOTE: B2: also forward to per-request enrichment buffer
    # (see docs/exp_request_enrichment_AUDIT.md INV-ENR-7). Lazy-imported to
    # avoid the gpu_wrappers ↔ engine.request_enrichment circular path that
    # would arise from a top-level import (engine package imports
    # gpu_wrappers during its own __init__). Import is cached after first
    # call, so the runtime cost is one dict lookup per swap event.
    try:
        from faiss.engine.request_enrichment import notify_swap as _enr_notify
    except Exception:
        return
    try:
        if result is None:
            total_bytes = 0
        elif np.isscalar(result):
            total_bytes = int(result)
        else:
            total_bytes = int(np.asarray(result).sum())
        _enr_notify(op, list_ids, total_bytes)
    except Exception:
        # Enrichment must never affect the swap main path.
        pass


def set_swap_event_hook(hook):
    """Register (or clear with None) the per-event evict/load observer.

    The hook runs in the calling thread right after the C++ call returns,
    so any slow work inside the hook blocks the search path. Keep it cheap
    — the engine observability logger batches into an in-memory buffer and
    defers I/O to its background flush thread.
    """
    global _swap_event_hook
    _swap_event_hook = hook


def set_profile_swap_event_hook(hook):
    """Register a secondary swap hook for request/scheduler profiling.

    Kept separate from set_swap_event_hook so EngineObservabilityLogger can
    continue owning the historical observability hook.
    """
    global _profile_swap_event_hook
    _profile_swap_event_hook = hook


def init_ivf_lists_from_cpu(index, cpu_index, list_ids):
    """
    Initialize a GPU IVF-Flat index by loading only selected IVF lists.

    Non-loaded lists with data are cached in CPU memory for on-demand loading.
    """
    if not hasattr(index, "copyFromSelective"):
        raise RuntimeError(
            "copyFromSelective not available; rebuild Python bindings with GPU support"
        )
    v = _to_int64_vector(list_ids)
    index.copyFromSelective(cpu_index, v)


###########################################
# Page-fault style auto-fetch management
# NOTE: Below functions implement automatic load-on-demand
###########################################

def set_auto_fetch(index, enable):
    """
    Enable or disable automatic fetching of evicted lists during search.
    
    When enabled, search operations will automatically load any IVF lists
    that are needed but currently evicted (in CPU cache) - similar to
    a page fault handler.
    
    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    enable : bool
        True to enable auto-fetch, False to disable
    """
    index.setAutoFetch(enable)


def is_auto_fetch_enabled(index):
    """
    Check if auto-fetch is currently enabled.
    
    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
        
    Returns
    -------
    bool
        True if auto-fetch is enabled
    """
    return index.isAutoFetchEnabled()


def set_no_copy_evict(index, enable):
    """
    Enable or disable no-copy eviction for IVF lists that have valid
    external CPU backing. When enabled, eligible lists can be evicted
    without issuing a GPU->CPU copy; eviction will rely on metadata
    recorded inside the GpuIndexIVFFlat instance (for example when
    constructed via copyFromSelective).

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    enable : bool
        True to enable no-copy eviction, False to disable
    """
    index.setNoCopyEvictEnabled(bool(enable))


def is_no_copy_evict_enabled(index):
    """
    Check if no-copy eviction is currently enabled.

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index

    Returns
    -------
    bool
        True if no-copy eviction is enabled
    """
    return index.isNoCopyEvictEnabled()


def set_external_backing(index, cpu_index):
    """
    Set an external CPU IndexIVFFlat as stable backing for no-copy eviction.

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    cpu_index : IndexIVFFlat
        The CPU index that must outlive the GPU index
    """
    index.setExternalBacking(cpu_index)


def set_external_backing_for_shards(index_shards, cpu_index):
    """
    Fix up externalIndex_ on all shards of a multi-GPU IndexShardsIVF.

    After index_cpu_to_gpu_multiple_py(), each shard's externalIndex_
    points to a destroyed temporary CPU index from the cloner. This
    replaces it with the stable cpu_index. Also works for single-GPU.

    Parameters
    ----------
    index_shards : IndexShardsIVF or GpuIndexIVFFlat
        Multi-GPU sharded index or single-GPU index
    cpu_index : IndexIVFFlat
        Original CPU index that must outlive index_shards
    """
    if not (hasattr(index_shards, "count") and hasattr(index_shards, "at")):
        # Single-GPU case
        if hasattr(index_shards, "setExternalBacking"):
            index_shards.setExternalBacking(cpu_index)
        return

    for s in range(index_shards.count()):
        shard = downcast_index(index_shards.at(s))
        if hasattr(shard, "setExternalBacking"):
            shard.setExternalBacking(cpu_index)


def is_list_on_gpu(index, list_id):
    """
    Check if a single IVF list (centroid) is currently on GPU.
    
    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    list_id : int
        The list ID to check
        
    Returns
    -------
    bool
        True if the list data is on GPU, False if evicted
    """
    return index.isListOnGpu(int(list_id))


def get_evicted_lists(index):
    """
    Get the set of lists that are currently evicted (in CPU cache).

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index

    Returns
    -------
    numpy.ndarray
        Array of list IDs that are currently evicted
    """
    vec = index.getEvictedLists()
    return vector_to_array(vec)


def get_list_data_sizes(index):
    """
    Get per-list data sizes (bytes) for all IVF lists.

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index

    Returns
    -------
    numpy.ndarray
        Array of data sizes (uint64) for each IVF list
    """
    vec = index.getListDataSizes()
    return vector_to_array(vec)


def get_chunk_info(resources, device: int):
    """
    Get per-chunk information from the GPU memory pool.

    Used by BFD placement (historical) and the coordinated-shrink planner
    (T-D onwards): the ``base`` field lets planners attribute IVF list
    data pointers (via GpuIndexIVFFlat.getResidentListPtrs) to their owning
    chunk.

    Parameters
    ----------
    resources : StandardGpuResources
        The GPU resources object
    device : int
        The GPU device ID

    Returns
    -------
    list of dict
        List of chunk info dictionaries with keys:
        - 'chunk_id': Chunk identifier
        - 'base': GPU base address (int, uintptr_t) — new in T-D
        - 'total_bytes': Total chunk size in bytes
        - 'free_bytes': Total free bytes in chunk (sum of all free blocks)
        - 'max_contiguous_free_bytes': Largest single contiguous free block
        - 'fresh_extent': Whether this chunk belongs to the latest expansion
    """
    # NOTE: ``StandardGpuResources`` is a thin wrapper; the per-pool getter
    # actually lives on the ``StandardGpuResourcesImpl`` exposed via
    # ``getResources()``.  Forward to the impl so callers can keep passing
    # the user-facing wrapper.
    #
    # Preferred path (T-D follow-up): SWIG inline shim
    # ``StandardGpuResources_getChunkInfoFlat`` returns a flat
    # ``std::vector<uint64_t>`` (6 fields × N chunks) that survives SWIG
    # transport without a ``%template(ChunkInfoVector)`` declaration.  Older
    # builds without the shim fall back to the wrapper/impl object path.
    shim = globals().get("StandardGpuResources_getChunkInfoFlat")
    if shim is None:
        try:
            from faiss import StandardGpuResources_getChunkInfoFlat as shim  # type: ignore
        except ImportError:
            shim = None
    if shim is not None:
        try:
            raw = shim(resources, int(device))
        except Exception:
            raw = None
        if raw is not None:
            # SWIG UInt64Vector lacks Python iter protocol; convert via the
            # established numpy bridge.
            arr = vector_to_array(raw).tolist()
            # Accept the old 5-field transport for mixed-version installs;
            # old chunks conservatively count as backing extent. Length alone
            # is ambiguous (for example 160 old rows is divisible by both 5
            # and 6), so validate the candidate record structure as well.
            def _valid_width(candidate):
                if len(arr) % candidate:
                    return False
                for offset in range(0, len(arr), candidate):
                    total = int(arr[offset + 2])
                    free = int(arr[offset + 3])
                    contiguous = int(arr[offset + 4])
                    if total <= 0 or free > total or contiguous > free:
                        return False
                    if candidate == 6 and int(arr[offset + 5]) not in (0, 1):
                        return False
                return True

            width = 6 if _valid_width(6) else 5
            if not _valid_width(width):
                raise RuntimeError(
                    f"unexpected chunk-info flat vector length: {len(arr)}"
                )
            return [
                {
                    "chunk_id": int(arr[i]),
                    "base": int(arr[i + 1]),
                    "total_bytes": int(arr[i + 2]),
                    "free_bytes": int(arr[i + 3]),
                    "max_contiguous_free_bytes": int(arr[i + 4])
                    or int(arr[i + 3]),
                    "fresh_extent": bool(arr[i + 5]) if width == 6 else False,
                }
                for i in range(0, len(arr), width)
            ]

    if hasattr(resources, "getChunkInfo"):
        info = resources.getChunkInfo(device)
    else:
        impl_getter = getattr(resources, "getResources", None)
        if impl_getter is None:
            return []
        impl = impl_getter()
        if impl is None or not hasattr(impl, "getChunkInfo"):
            return []
        info = impl.getChunkInfo(device)
    return [
        {
            "chunk_id": ci.chunkId,
            "base": int(getattr(ci, "baseAddr", 0)),
            "total_bytes": ci.totalBytes,
            "free_bytes": ci.freeBytes,
            "max_contiguous_free_bytes": getattr(ci, 'maxContiguousFreeBytes', 0) or ci.freeBytes,
            "fresh_extent": bool(getattr(ci, "freshExtent", False)),
        }
        for ci in info
    ]


def get_auto_fetch_stats(index):
    """
    Get statistics about auto-fetch operations (for debugging/profiling).
    
    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
        
    Returns
    -------
    dict
        Dictionary with keys:
        - 'total_fetches': Total number of auto-fetch operations triggered
        - 'total_lists_fetched': Total number of lists fetched
        - 'total_bytes_fetched': Total bytes fetched from CPU
    """
    try:
        stats_vec = GpuIndexIVFFlat_getAutoFetchStatsVector(index)
    except NameError as exc:
        raise RuntimeError(
            "GpuIndexIVFFlat_getAutoFetchStatsVector is not available; "
            "rebuild Python bindings with GPU support"
        ) from exc
    if stats_vec.size() != 3:
        raise RuntimeError(
            f"Unexpected auto-fetch stats length: {stats_vec.size()}")
    return {
        'total_fetches': int(stats_vec.at(0)),
        'total_lists_fetched': int(stats_vec.at(1)),
        'total_bytes_fetched': int(stats_vec.at(2)),
    }


def reset_auto_fetch_stats(index):
    """
    Reset auto-fetch statistics.
    
    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    """
    index.resetAutoFetchStats()


def begin_budget_effect(index, generation: int, target_bytes: int) -> bool:
    """Arm one command-bound native IVF budget-effect barrier."""
    shim = globals().get("GpuIndexIVFFlat_beginBudgetEffectShim")
    if shim is None:
        raise RuntimeError(
            "GpuIndexIVFFlat_beginBudgetEffectShim is unavailable; rebuild Faiss "
            "through faiss/script"
        )
    return bool(shim(index, int(generation), int(target_bytes)))


def complete_budget_effect(index, generation: int) -> bool:
    """Publish completion iff native pending and in-flight work are zero."""
    shim = globals().get("GpuIndexIVFFlat_completeBudgetEffectShim")
    if shim is None:
        raise RuntimeError(
            "GpuIndexIVFFlat_completeBudgetEffectShim is unavailable; rebuild "
            "Faiss through faiss/script"
        )
    return bool(shim(index, int(generation)))


def cancel_budget_effect(index, generation: int) -> None:
    """Cancel a failed command barrier without discarding pending work."""
    shim = globals().get("GpuIndexIVFFlat_cancelBudgetEffectShim")
    if shim is None:
        raise RuntimeError(
            "GpuIndexIVFFlat_cancelBudgetEffectShim is unavailable; rebuild "
            "Faiss through faiss/script"
        )
    shim(index, int(generation))


def get_budget_effect_state(index) -> dict:
    """Return the native per-shard budget-effect barrier snapshot."""
    shim = globals().get("GpuIndexIVFFlat_getBudgetEffectStateVector")
    if shim is None:
        raise RuntimeError(
            "GpuIndexIVFFlat_getBudgetEffectStateVector is unavailable; "
            "rebuild Faiss through faiss/script"
        )
    raw = shim(index)
    values = [int(raw.at(i)) for i in range(int(raw.size()))]
    if len(values) != 7:
        raise RuntimeError(
            f"unexpected budget-effect state vector length: {len(values)}"
        )
    return {
        "generation": values[0],
        "target_bytes": values[1],
        "pending_shrink_bytes": values[2],
        "pending_fetch_bytes": values[3],
        "worker_in_flight": values[4],
        "completed_generation": values[5],
        "armed": bool(values[6]),
    }


_CPU_OFFLOAD_STAT_FIELDS = (
    "total_searches",
    "search_impl_searches",
    "search_preassigned_searches",
    "fast_path_searches",
    "partitioned_searches",
    "gpu_only_searches",
    "cpu_only_searches",
    "mixed_searches",
    "empty_searches",
    "total_queries",
    "total_probes",
    "gpu_probes",
    "cpu_probes",
    "ignored_probes",
    "output_values",
    "lock_wait_ns",
    "host_query_copy_ns",
    "coarse_quantization_ns",
    "activation_record_ns",
    "partition_ns",
    "staging_alloc_ns",
    "gpu_search_ns",
    "cpu_search_ns",
    "merge_ns",
    "output_copy_ns",
    "helper_total_ns",
    "search_impl_total_ns",
    "search_preassigned_total_ns",
    "fast_path_cpu_search_ns",
    "gpu_side_nprobe_max",
    "cpu_side_nprobe_max",
    "gpu_padding_probes_removed",
    "cpu_padding_probes_removed",
    "compact_build_ns",
    "mixed_compact_searches",
    "compact_enabled",
    "gpu_side_wall_ns",
    "cpu_side_wall_ns",
    "side_overlap_wait_ns",
    "mixed_overlap_wall_ns",
    "overlap_enabled",
    "overlap_effective_saved_ns",
    "scratch_enabled",
    "scratch_reused_bytes",
    "scratch_capacity_bytes",
    "scratch_grow_ns",
)

_CPU_OFFLOAD_TIMING_FIELDS = tuple(
    field for field in _CPU_OFFLOAD_STAT_FIELDS if field.endswith("_ns")
)


def _decode_cpu_offload_stats_vec(stats_vec):
    arr = vector_to_array(stats_vec)
    if arr.size != len(_CPU_OFFLOAD_STAT_FIELDS):
        raise RuntimeError(
            f"Unexpected cpu-offload stats length: {arr.size}"
        )
    stats = {
        field: int(arr[i]) for i, field in enumerate(_CPU_OFFLOAD_STAT_FIELDS)
    }
    stats["timing_ms"] = {
        field[:-3]: stats[field] / 1.0e6
        for field in _CPU_OFFLOAD_TIMING_FIELDS
    }
    total = max(1, int(stats.get("total_searches", 0)))
    stats["avg_timing_ms"] = {
        field[:-3]: (stats[field] / 1.0e6) / total
        for field in _CPU_OFFLOAD_TIMING_FIELDS
    }
    return stats


def _merge_cpu_offload_stats(dst, src):
    for field in _CPU_OFFLOAD_STAT_FIELDS:
        dst[field] = int(dst.get(field, 0)) + int(src.get(field, 0))
    return dst


def _finalize_cpu_offload_stats(stats):
    stats["timing_ms"] = {
        field[:-3]: int(stats.get(field, 0)) / 1.0e6
        for field in _CPU_OFFLOAD_TIMING_FIELDS
    }
    total = max(1, int(stats.get("total_searches", 0)))
    stats["avg_timing_ms"] = {
        field[:-3]: (int(stats.get(field, 0)) / 1.0e6) / total
        for field in _CPU_OFFLOAD_TIMING_FIELDS
    }
    return stats


def set_cpu_offload_profile_log_path(path):
    """
    Configure optional per-request CpuOffload JSONL logging.

    Passing a path sets ``FAISS_CPU_OFFLOAD_PROFILE_LOG`` for this process.
    Passing ``None`` or an empty string disables JSONL emission. Samples are
    still only written when CpuOffload profiling is enabled and a search runs.
    """
    if path is None or str(path) == "":
        os.environ.pop("FAISS_CPU_OFFLOAD_PROFILE_LOG", None)
    else:
        os.environ["FAISS_CPU_OFFLOAD_PROFILE_LOG"] = str(path)


def set_cpu_offload_profiling(index, enable, log_path=None):
    """
    Enable or disable detailed CpuOffload timing on a GpuIndexIVFFlat or on
    every GpuIndexIVFFlat shard in an IndexShardsIVF.

    Profiling synchronizes the GPU stream around GPU-side timed regions, so it
    should be used for measurement runs rather than production throughput runs.
    If ``log_path`` is provided, one JSONL sample is appended per actual
    CpuOffload search/request.
    """
    if log_path is not None:
        set_cpu_offload_profile_log_path(log_path)

    def _single_set(ivfflat):
        if not hasattr(ivfflat, "setCpuOffloadProfilingEnabled"):
            raise RuntimeError(
                "setCpuOffloadProfilingEnabled is not available; "
                "rebuild Python bindings with GPU support"
            )
        ivfflat.setCpuOffloadProfilingEnabled(bool(enable))

    if hasattr(index, "count") and hasattr(index, "at"):
        any_shard = False
        for s in range(int(index.count())):
            shard = downcast_index(index.at(s))
            if shard is not None and hasattr(shard, "setCpuOffloadProfilingEnabled"):
                _single_set(shard)
                any_shard = True
        if any_shard:
            return

    _single_set(index)


def reset_cpu_offload_stats(index):
    """
    Reset accumulated CpuOffload timing counters on a GpuIndexIVFFlat or all
    GpuIndexIVFFlat shards in an IndexShardsIVF.
    """
    def _single_reset(ivfflat):
        if not hasattr(ivfflat, "resetCpuOffloadStats"):
            raise RuntimeError(
                "resetCpuOffloadStats is not available; "
                "rebuild Python bindings with GPU support"
            )
        ivfflat.resetCpuOffloadStats()

    if hasattr(index, "count") and hasattr(index, "at"):
        any_shard = False
        for s in range(int(index.count())):
            shard = downcast_index(index.at(s))
            if shard is not None and hasattr(shard, "resetCpuOffloadStats"):
                _single_reset(shard)
                any_shard = True
        if any_shard:
            return

    _single_reset(index)


def get_cpu_offload_stats(index):
    """
    Return detailed CpuOffload timing and path counters.

    Raw ``*_ns`` fields are accumulated nanoseconds. ``timing_ms`` and
    ``avg_timing_ms`` provide the same timing fields converted to milliseconds.
    For IndexShardsIVF, counters are summed across shards.
    """
    def _single_stats(ivfflat):
        try:
            flat_vec = GpuIndexIVFFlat_getCpuOffloadStatsVector(ivfflat)
        except NameError as exc:
            raise RuntimeError(
                "GpuIndexIVFFlat_getCpuOffloadStatsVector is not available; "
                "rebuild Python bindings with GPU support"
            ) from exc
        return _decode_cpu_offload_stats_vec(flat_vec)

    if hasattr(index, "count") and hasattr(index, "at"):
        merged = {field: 0 for field in _CPU_OFFLOAD_STAT_FIELDS}
        any_shard = False
        for s in range(int(index.count())):
            shard = downcast_index(index.at(s))
            if shard is None or not hasattr(shard, "resetCpuOffloadStats"):
                continue
            _merge_cpu_offload_stats(merged, _single_stats(shard))
            any_shard = True
        if any_shard:
            return _finalize_cpu_offload_stats(merged)

    return _single_stats(index)


def get_list_activation_stats(index):
    """
    Get per-list IVF activation statistics from a GPU IVF-Flat index.

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index

    Returns
    -------
    list of dict
        Each element has keys:
        - 'list_id': int
        - 'probe_count': int
        - 'load_count': int
        - 'last_probe_ts': int (monotonic timestamp)
    """
    def _single_ivfflat_stats(ivfflat):
        try:
            flat_vec = GpuIndexIVFFlat_getActivationStatsVector(ivfflat)
        except NameError as exc:
            raise RuntimeError(
                "GpuIndexIVFFlat_getActivationStatsVector is not available; "
                "rebuild Python bindings with GPU support"
            ) from exc

        arr = vector_to_array(flat_vec)
        if arr.size % 4 != 0:
            raise RuntimeError(
                f"Unexpected activation stats vector length: {arr.size}"
            )

        stats = []
        for i in range(0, arr.size, 4):
            stats.append(
                {
                    "list_id": int(arr[i]),
                    "probe_count": int(arr[i + 1]),
                    "load_count": int(arr[i + 2]),
                    "last_probe_ts": int(arr[i + 3]),
                }
            )
        return stats

    # IndexShardsIVF / multi-index case: aggregate per-shard stats.
    if hasattr(index, "count") and hasattr(index, "at"):
        merged = {}
        for s in range(int(index.count())):
            shard = downcast_index(index.at(s))
            if shard is None:
                continue
            if not hasattr(shard, "getActivationStatsFlatVector"):
                # Not a GpuIndexIVFFlat shard; skip.
                continue
            for st in _single_ivfflat_stats(shard):
                lid = int(st.get("list_id", -1))
                if lid < 0:
                    continue
                prev = merged.get(lid)
                if prev is None:
                    merged[lid] = dict(st)
                else:
                    prev["probe_count"] = int(prev.get("probe_count", 0)) + int(
                        st.get("probe_count", 0)
                    )
                    prev["load_count"] = int(prev.get("load_count", 0)) + int(
                        st.get("load_count", 0)
                    )
                    prev["last_probe_ts"] = max(
                        int(prev.get("last_probe_ts", 0)),
                        int(st.get("last_probe_ts", 0)),
                    )
        return [merged[k] for k in sorted(merged.keys())]

    return _single_ivfflat_stats(index)


# NOTE: T-E: Expose per-shard GPU-resident list→ptr→bytes triples
# for the coordinated-shrink layout RPC (T-F). Returned in the same shape the
# planner consumes: a list of dicts so chunk attribution can run in Python.
def get_resident_list_ptrs(ivfflat):
    """
    Return the GPU-resident IVF lists on a single GpuIndexIVFFlat shard.

    Each entry is ``{"list_id": int, "gpu_ptr": int, "bytes": int}`` where
    ``gpu_ptr`` is the GPU data pointer as an integer (uintptr_t-equivalent)
    and ``bytes`` is the list's data size in bytes. Intended for T-F's
    ``get_pool_layout`` socket RPC; the planner attributes each list to its
    owning chunk via ``chunk.base <= gpu_ptr < chunk.base + chunk.size``.

    Parameters
    ----------
    ivfflat : GpuIndexIVFFlat
        A single shard (not an IndexShardsIVF wrapper). Caller should downcast
        via ``downcast_index(shards.at(i))`` before calling.

    Returns
    -------
    list of dict
    """
    if not hasattr(ivfflat, "getResidentListPtrs"):
        return []
    flat = ivfflat.getResidentListPtrs()
    try:
        arr = vector_to_array(flat)
    except Exception:
        # Defensive fallback: iterate as a plain sequence if SWIG returned a
        # bare vector proxy.
        arr = [int(flat.at(i)) for i in range(flat.size())]
    result = []
    if len(arr) % 3 != 0:
        raise RuntimeError(
            f"Unexpected getResidentListPtrs vector length: {len(arr)}"
        )
    for i in range(0, len(arr), 3):
        result.append({
            "list_id": int(arr[i]),
            "gpu_ptr": int(arr[i + 1]),
            "bytes": int(arr[i + 2]),
        })
    return result


def reset_list_activation_stats(index):
    """
    Reset all per-list IVF activation statistics on a GPU IVF-Flat index.

    Parameters
    ----------
    index : GpuIndexIVFFlat
        The GPU IVF Flat index
    """
    def _single_reset(ivfflat):
        # Newer builds expose resetActivationStats as a member function.
        if hasattr(ivfflat, "resetActivationStats"):
            ivfflat.resetActivationStats()
        else:
            raise RuntimeError(
                "resetActivationStats is not available on this index; "
                "rebuild Python bindings with GPU support"
            )

    # IndexShardsIVF / multi-index case: reset per-shard.
    if hasattr(index, "count") and hasattr(index, "at"):
        any_shard = False
        for s in range(int(index.count())):
            shard = downcast_index(index.at(s))
            if shard is None:
                continue
            if not hasattr(shard, "resetActivationStats"):
                continue
            any_shard = True
            _single_reset(shard)
        if any_shard:
            return

    _single_reset(index)


# NOTE: Rebalance IVF lists between GPU and CPU based on access statistics
# and current memory pool constraints.
def rebalance_ivf_lists(
    index,
    target_gpu_fill_fraction: float = 0.8,
    reserve_bytes: int = 0,
    sort_by_frequency: bool = True,
    override_pool_total_bytes: int = 0,
    allocation_domain=None,
    promote_target_to_backing: bool = False,
    prepare_backing_extent_bytes: int = 0,
) -> dict:
    """Rebalance IVF residency without changing the logical selection policy.

    ``allocation_domain`` may be ``None``, ``"backing"``, or ``"fresh"``.
    Coordinated shrink additionally sets ``promote_target_to_backing`` and an
    exact physical ``prepare_backing_extent_bytes`` prefix. These options fail
    closed when the extent-aware native binding is unavailable.
    """
    if not hasattr(index, "rebalance"):
        raise RuntimeError(
            "rebalance() is not available on this index; "
            "rebuild Python bindings with GPU support"
        )
    domain_values = {None: 0, "backing": 1, "fresh": 2}
    if allocation_domain not in domain_values:
        raise ValueError(
            f"unknown IVF allocation domain: {allocation_domain!r}"
        )
    prepare_backing_extent_bytes = int(prepare_backing_extent_bytes)
    if prepare_backing_extent_bytes < 0:
        raise ValueError("prepare_backing_extent_bytes must be non-negative")
    extent_requested = (
        allocation_domain is not None
        or bool(promote_target_to_backing)
        or prepare_backing_extent_bytes != 0
    )

    extent_shim = globals().get(
        "GpuIndexIVFFlat_rebalanceWithExtentOptions"
    )
    if extent_shim is None:
        try:
            from faiss import (  # type: ignore
                GpuIndexIVFFlat_rebalanceWithExtentOptions as extent_shim,
            )
        except ImportError:
            extent_shim = None
    legacy_shim = globals().get("GpuIndexIVFFlat_rebalanceWithOptions")
    if legacy_shim is None:
        try:
            from faiss import GpuIndexIVFFlat_rebalanceWithOptions as legacy_shim  # type: ignore
        except ImportError:
            legacy_shim = None

    shim = extent_shim if extent_requested else legacy_shim
    if extent_requested and shim is None:
        raise RuntimeError(
            "GpuIndexIVFFlat_rebalanceWithExtentOptions is unavailable; "
            "rebuild Faiss before an extent-aware budget change"
        )
    if shim is not None:
        try:
            args = [
                index,
                float(target_gpu_fill_fraction),
                int(reserve_bytes),
                bool(sort_by_frequency),
                int(override_pool_total_bytes),
            ]
            if extent_requested:
                args.extend([
                    int(domain_values[allocation_domain]),
                    bool(promote_target_to_backing),
                    prepare_backing_extent_bytes,
                ])
            raw = shim(*args)
        except Exception as exc:
            raise RuntimeError(
                f"native GpuIndexIVFFlat rebalance failed: {exc}"
            ) from exc
        arr = vector_to_array(raw).tolist()
        if len(arr) != 8:
            raise RuntimeError(
                f"unexpected rebalance stats vector length: {len(arr)}"
            )
        return {
            "lists_evicted": int(arr[0]),
            "lists_fetched": int(arr[1]),
            "bytes_freed": int(arr[2]),
            "bytes_loaded": int(arr[3]),
            "lists_on_gpu": int(arr[4]),
            "total_lists_with_data": int(arr[5]),
            "actual_gpu_fill_fraction": float(arr[6]) / 1.0e6,
            "budget_estimated": bool(arr[7]),
        }

    # Backward-compatible default-only path for older builds. Never use this
    # for extent placement because silently dropping those hints can strand
    # hot data in capacity that the following shrink releases.
    import warnings
    if (
        target_gpu_fill_fraction != 0.8
        or reserve_bytes != 0
        or not sort_by_frequency
        or override_pool_total_bytes != 0
    ):
        warnings.warn(
            "rebalance_ivf_lists: native options shim is unavailable; "
            "user-supplied parameters are ignored",
            RuntimeWarning,
            stacklevel=2,
        )
    index.rebalance()
    stats = (
        get_list_activation_stats(index)
        if hasattr(index, "getListActivationStats")
        else []
    )
    lists_on_gpu = sum(1 for row in (stats or []) if row.get("on_gpu", False))
    total_with_data = sum(
        1 for row in (stats or []) if row.get("num_vecs", 0) > 0
    )
    return {
        "lists_evicted": 0,
        "lists_fetched": 0,
        "bytes_freed": 0,
        "bytes_loaded": 0,
        "lists_on_gpu": lists_on_gpu,
        "total_lists_with_data": total_with_data,
        "actual_gpu_fill_fraction": 0.0,
        "budget_estimated": False,
    }


def rebalance_ivf_shards(
    shards,
    options_by_shard,
    *,
    include_timing: bool = False,
):
    """Rebalance independent GPU shards concurrently and preserve input order.

    The caller must hold the engine writer/maintenance lock for the entire
    operation. Each shard owns a distinct GPU index and eviction mutex; the
    SWIG call releases the Python GIL while native migration is running.
    """
    shard_list = list(shards)
    option_list = [dict(options) for options in options_by_shard]
    if len(shard_list) != len(option_list):
        raise ValueError(
            "rebalance_ivf_shards requires one options mapping per shard"
        )
    if not shard_list:
        return []

    def run_one(shard_index):
        start_ns = time.monotonic_ns()
        result = rebalance_ivf_lists(
            shard_list[shard_index], **option_list[shard_index]
        )
        if not isinstance(result, dict):
            raise TypeError(
                f"shard {shard_index} returned {type(result).__name__}, not dict"
            )
        row = dict(result)
        if include_timing:
            row["duration_ms"] = (time.monotonic_ns() - start_ns) / 1.0e6
        return row

    rows = [None] * len(shard_list)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(shard_list),
        thread_name_prefix="faiss-rebalance",
    ) as pool:
        pending = {
            pool.submit(run_one, shard_index): shard_index
            for shard_index in range(len(shard_list))
        }
        for future in concurrent.futures.as_completed(pending):
            shard_index = pending[future]
            try:
                rows[shard_index] = future.result()
            except Exception as exc:
                raise RuntimeError(
                    f"parallel IVF rebalance failed on shard {shard_index}: {exc}"
                ) from exc
    return rows


# NOTE: T-M (Phase 6): the legacy ``cross_gpu_rebalance`` Python
# helper has been removed in favor of the planner-driven coordinated_shrink
# pipeline (FaissConnector.coordinated_shrink_migrate). The C++ method
# ``IndexShardsIVF::crossGpuRebalance`` remains available via SWIG for
# potential ad-hoc use but the ``cross_gpu_rebalance(index_shards)`` Python
# convenience function has no remaining callers.


def knn_gpu(res, xq, xb, k, D=None, I=None, metric=METRIC_L2, device=-1, use_cuvs=False, vectorsMemoryLimit=0, queriesMemoryLimit=0):
    """
    Compute the k nearest neighbors of a vector on one GPU without constructing an index

    Parameters
    ----------
    res : StandardGpuResources
        GPU resources to use during computation
    xq : array_like
        Query vectors, shape (nq, d) where d is appropriate for the index.
        `dtype` must be float32.
    xb : array_like
        Database vectors, shape (nb, d) where d is appropriate for the index.
        `dtype` must be float32.
    k : int
        Number of nearest neighbors.
    D : array_like, optional
        Output array for distances of the nearest neighbors, shape (nq, k)
    I : array_like, optional
        Output array for the nearest neighbors, shape (nq, k)
    metric : MetricType, optional
        Distance measure to use (either METRIC_L2 or METRIC_INNER_PRODUCT)
    device: int, optional
        Which CUDA device in the system to run the search on. -1 indicates that
        the current thread-local device state (via cudaGetDevice) should be used
        (can also be set via torch.cuda.set_device in PyTorch)
        Otherwise, an integer 0 <= device < numDevices indicates the GPU on which
        the computation should be run
    vectorsMemoryLimit: int, optional
    queriesMemoryLimit: int, optional
        Memory limits for vectors and queries.
        If not 0, the GPU will use at most this amount of memory
        for vectors and queries respectively.
        Vectors are broken up into chunks of size vectorsMemoryLimit,
        and queries are broken up into chunks of size queriesMemoryLimit,
        including the memory required for the results.

    Returns
    -------
    D : array_like
        Distances of the nearest neighbors, shape (nq, k)
    I : array_like
        Labels of the nearest neighbors, shape (nq, k)
    """
    nq, d = xq.shape
    if xq.flags.c_contiguous:
        xq_row_major = True
    elif xq.flags.f_contiguous:
        xq = xq.T
        xq_row_major = False
    else:
        xq = np.ascontiguousarray(xq, dtype='float32')
        xq_row_major = True

    xq_ptr = swig_ptr(xq)

    if xq.dtype == np.float32:
        xq_type = DistanceDataType_F32
    elif xq.dtype == np.float16:
        xq_type = DistanceDataType_F16
    else:
        raise TypeError('xq must be f32 or f16')

    nb, d2 = xb.shape
    assert d2 == d
    if xb.flags.c_contiguous:
        xb_row_major = True
    elif xb.flags.f_contiguous:
        xb = xb.T
        xb_row_major = False
    else:
        xb = np.ascontiguousarray(xb, dtype='float32')
        xb_row_major = True

    xb_ptr = swig_ptr(xb)

    if xb.dtype == np.float32:
        xb_type = DistanceDataType_F32
    elif xb.dtype == np.float16:
        xb_type = DistanceDataType_F16
    else:
        raise TypeError('xb must be float32 or float16')

    if D is None:
        D = np.empty((nq, k), dtype=np.float32)
    else:
        assert D.shape == (nq, k)
        # interface takes void*, we need to check this
        assert D.dtype == np.float32

    D_ptr = swig_ptr(D)

    if I is None:
        I = np.empty((nq, k), dtype=np.int64)
    else:
        assert I.shape == (nq, k)

    I_ptr = swig_ptr(I)

    if I.dtype == np.int64:
        I_type = IndicesDataType_I64
    elif I.dtype == I.dtype == np.int32:
        I_type = IndicesDataType_I32
    else:
        raise TypeError('I must be i64 or i32')

    args = GpuDistanceParams()
    args.metric = metric
    args.k = k
    args.dims = d
    args.vectors = xb_ptr
    args.vectorsRowMajor = xb_row_major
    args.vectorType = xb_type
    args.numVectors = nb
    args.queries = xq_ptr
    args.queriesRowMajor = xq_row_major
    args.queryType = xq_type
    args.numQueries = nq
    args.outDistances = D_ptr
    args.outIndices = I_ptr
    args.outIndicesType = I_type
    args.device = device
    args.use_cuvs = use_cuvs

    # no stream synchronization needed, inputs and outputs are guaranteed to
    # be on the CPU (numpy arrays)
    if vectorsMemoryLimit > 0 or queriesMemoryLimit > 0:
        bfKnn_tiling(res, args, vectorsMemoryLimit, queriesMemoryLimit)
    else:
        bfKnn(res, args)

    return D, I

# allows numpy ndarray usage with bfKnn for all pairwise distances


def pairwise_distance_gpu(res, xq, xb, D=None, metric=METRIC_L2, device=-1):
    """
    Compute all pairwise distances between xq and xb on one GPU without constructing an index

    Parameters
    ----------
    res : StandardGpuResources
        GPU resources to use during computation
    xq : array_like
        Query vectors, shape (nq, d) where d is appropriate for the index.
        `dtype` must be float32.
    xb : array_like
        Database vectors, shape (nb, d) where d is appropriate for the index.
        `dtype` must be float32.
    D : array_like, optional
        Output array for all pairwise distances, shape (nq, nb)
    metric : MetricType, optional
        Distance measure to use (either METRIC_L2 or METRIC_INNER_PRODUCT)
    device: int, optional
        Which CUDA device in the system to run the search on. -1 indicates that
        the current thread-local device state (via cudaGetDevice) should be used
        (can also be set via torch.cuda.set_device in PyTorch)
        Otherwise, an integer 0 <= device < numDevices indicates the GPU on which
        the computation should be run

    Returns
    -------
    D : array_like
        All pairwise distances, shape (nq, nb)
    """
    nq, d = xq.shape
    if xq.flags.c_contiguous:
        xq_row_major = True
    elif xq.flags.f_contiguous:
        xq = xq.T
        xq_row_major = False
    else:
        raise TypeError(
            'xq matrix should be row (C) or column-major (Fortran)')

    xq_ptr = swig_ptr(xq)

    if xq.dtype == np.float32:
        xq_type = DistanceDataType_F32
    elif xq.dtype == np.float16:
        xq_type = DistanceDataType_F16
    else:
        xq = np.ascontiguousarray(xb, dtype='float32')
        xq_row_major = True

    nb, d2 = xb.shape
    assert d2 == d
    if xb.flags.c_contiguous:
        xb_row_major = True
    elif xb.flags.f_contiguous:
        xb = xb.T
        xb_row_major = False
    else:
        xb = np.ascontiguousarray(xb, dtype='float32')
        xb_row_major = True

    xb_ptr = swig_ptr(xb)

    if xb.dtype == np.float32:
        xb_type = DistanceDataType_F32
    elif xb.dtype == np.float16:
        xb_type = DistanceDataType_F16
    else:
        raise TypeError('xb must be float32 or float16')

    if D is None:
        D = np.empty((nq, nb), dtype=np.float32)
    else:
        assert D.shape == (nq, nb)
        # interface takes void*, we need to check this
        assert D.dtype == np.float32

    D_ptr = swig_ptr(D)

    args = GpuDistanceParams()
    args.metric = metric
    args.k = -1  # selects all pairwise distances
    args.dims = d
    args.vectors = xb_ptr
    args.vectorsRowMajor = xb_row_major
    args.vectorType = xb_type
    args.numVectors = nb
    args.queries = xq_ptr
    args.queriesRowMajor = xq_row_major
    args.queryType = xq_type
    args.numQueries = nq
    args.outDistances = D_ptr
    args.device = device

    # no stream synchronization needed, inputs and outputs are guaranteed to
    # be on the CPU (numpy arrays)
    bfKnn(res, args)

    return D
