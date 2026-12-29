"""
API routes for Faiss search server.
"""
import time
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Request, status
from pydantic import BaseModel, Field

from .app import get_engine, get_logger
from .logger import RequestLogger
from ..engine import BaseEngine


router = APIRouter()


# Request/Response models
class SearchRequest(BaseModel):
    """Search request model."""
    query: str = Field(..., description="Search query string")
    num: Optional[int] = Field(None, description="Number of results to return")
    return_score: bool = Field(False, description="Whether to return similarity scores")
    session_id: Optional[str] = Field(None, description="Optional session ID for trace grouping")


class BatchSearchRequest(BaseModel):
    """Batch search request model."""
    queries: List[str] = Field(..., description="List of search query strings")
    num: Optional[int] = Field(None, description="Number of results per query")
    return_score: bool = Field(False, description="Whether to return similarity scores")
    session_id: Optional[str] = Field(None, description="Optional session ID for trace grouping")


class AddRequest(BaseModel):
    """Add document request model."""
    text: str = Field(..., description="Document text to add")
    return_centroid: bool = Field(False, description="Whether to return assigned centroid")
    retrain: bool = Field(False, description="Whether to retrain index after adding")


class BatchAddRequest(BaseModel):
    """Batch add documents request model."""
    texts: List[str] = Field(..., description="List of document texts to add")
    return_centroid: bool = Field(False, description="Whether to return assigned centroids")
    retrain: bool = Field(False, description="Whether to retrain index after adding")


class SearchResponse(BaseModel):
    """Search response model."""
    results: List[Dict[str, Any]] = Field(..., description="Search results")
    scores: Optional[List[float]] = Field(None, description="Similarity scores (if requested)")
    latency_ms: float = Field(..., description="Request latency in milliseconds")


class BatchSearchResponse(BaseModel):
    """Batch search response model."""
    results: List[List[Dict[str, Any]]] = Field(..., description="Search results for each query")
    scores: Optional[List[List[float]]] = Field(None, description="Similarity scores (if requested)")
    latency_ms: float = Field(..., description="Request latency in milliseconds")


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str = Field(..., description="Service status")
    engine_ready: bool = Field(..., description="Whether engine is ready")
    timestamp: str = Field(..., description="Current timestamp")


class StatsResponse(BaseModel):
    """Statistics response model."""
    engine_stats: Dict[str, Any] = Field(..., description="Engine statistics")
    logger_stats: Dict[str, Any] = Field(..., description="Logger statistics")


class EvictedListsResponse(BaseModel):
    """Response model for evicted IVF lists."""
    evicted_lists: List[int] = Field(..., description="List IDs currently evicted to CPU")


class EvictionRequest(BaseModel):
    """Request model for manual IVF list eviction."""
    list_ids: List[int] = Field(..., description="List IDs to evict from GPU to CPU")


class EvictionResponse(BaseModel):
    """Response model for manual IVF list eviction."""
    reclaimed_bytes: Dict[str, int] = Field(
        ..., description="Mapping from list_id to reclaimed bytes"
    )


class LoadRequest(BaseModel):
    """Request model for manual IVF list loading."""
    list_ids: List[int] = Field(..., description="List IDs to load from CPU to GPU")


class LoadResponse(BaseModel):
    """Response model for manual IVF list loading."""
    loaded_bytes: Dict[str, int] = Field(
        ..., description="Mapping from list_id to loaded bytes"
    )


class ClusterStat(BaseModel):
    """Per-IVF-list activation statistics."""
    list_id: int = Field(..., description="IVF list (cluster) id")
    probe_count: int = Field(..., description="Total probe activations")
    load_count: int = Field(..., description="Total load activations")
    last_probe_ts: float = Field(
        ..., description="Last probe time (monotonic, implementation-defined)"
    )


class ClusterStatsResponse(BaseModel):
    """Response model for IVF cluster activation statistics."""
    stats: List[ClusterStat] = Field(
        ..., description="Per-list activation statistics"
    )


class RotateTracesRequest(BaseModel):
    """Request model for rotating trace output file."""
    basename: str = Field(..., description="New trace file basename")


class RotateTracesResponse(BaseModel):
    """Response model for trace rotation."""
    status: str = Field(..., description="Operation status")
    previous_path: Optional[str] = Field(None, description="Previous output file path")
    new_path: Optional[str] = Field(None, description="New output file path")


@router.post("/flush_traces")
async def flush_traces(
    engine: BaseEngine = Depends(get_engine),
):
    """Flush pending Faiss request traces to disk."""
    try:
        controller = getattr(engine, "_async_controller", None)
        trace_logger = getattr(controller, "_trace_logger", None)
        if trace_logger is not None:
            trace_logger.flush()
            return {"status": "flushed", "output_path": trace_logger._output_path}
        return {"status": "no_trace_logger", "output_path": None}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Flush traces failed: {str(e)}"
        )


@router.post("/rotate_traces", response_model=RotateTracesResponse)
async def rotate_traces(
    request: RotateTracesRequest,
    engine: BaseEngine = Depends(get_engine),
):
    """Flush current traces and rotate to a new output file.

    This allows switching trace output basename without restarting the server,
    which is useful when running consecutive replay experiments.
    """
    try:
        controller = getattr(engine, "_async_controller", None)
        trace_logger = getattr(controller, "_trace_logger", None)
        if trace_logger is None:
            return RotateTracesResponse(
                status="no_trace_logger",
                previous_path=None,
                new_path=None,
            )
        previous_path = trace_logger._output_path
        trace_logger.rotate(request.basename)
        return RotateTracesResponse(
            status="rotated",
            previous_path=previous_path,
            new_path=trace_logger._output_path,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Rotate traces failed: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_check(
    engine: BaseEngine = Depends(get_engine),
):
    """Health check endpoint."""
    return {
        "status": "healthy",
        "engine_ready": engine is not None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


@router.get("/ready")
async def ready_check(
    engine: BaseEngine = Depends(get_engine),
):
    """Readiness check endpoint."""
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Engine not ready"
        )
    return {"status": "ready"}


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    engine: BaseEngine = Depends(get_engine),
    logger: RequestLogger = Depends(get_logger),
):
    """
    Search for similar documents.
    Uses async path when engine.async_enabled is True for trace logging.
    """
    start_time = time.time()

    try:
        if getattr(engine, "is_async_enabled", lambda: False)():
            future = engine.search_async(
                query=request.query,
                num=request.num,
                return_score=request.return_score,
                session_id=request.session_id,
            )
            result = future.result(timeout=3000)
        else:
            result = engine.search(
                query=request.query,
                num=request.num,
                return_score=request.return_score,
            )

        latency_ms = (time.time() - start_time) * 1000

        if request.return_score:
            results, scores = result
            return {
                "results": results,
                "scores": scores,
                "latency_ms": round(latency_ms, 2),
            }
        else:
            return {
                "results": result,
                "scores": None,
                "latency_ms": round(latency_ms, 2),
            }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}"
        )


@router.post("/batch_search", response_model=BatchSearchResponse)
async def batch_search(
    request: BatchSearchRequest,
    engine: BaseEngine = Depends(get_engine),
    logger: RequestLogger = Depends(get_logger),
):
    """
    Batch search for similar documents.
    Uses async path when engine.async_enabled is True for trace logging.
    """
    start_time = time.time()

    if not request.queries:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="queries must not be empty",
        )

    try:
        if getattr(engine, "is_async_enabled", lambda: False)():
            futures = engine.batch_search_async(
                query_list=request.queries,
                num=request.num,
                return_score=request.return_score,
                session_id=request.session_id,
            )
            import asyncio
            
            async_results = [await asyncio.wrap_future(f) for f in futures]

            # batch_search_async returns per-query results; aggregate to match batch_search format
            if request.return_score:
                results = [r[0] for r in async_results]
                scores = [r[1] for r in async_results]
                result = (results, scores)
            else:
                result = async_results
        else:
            result = engine.batch_search(
                query_list=request.queries,
                num=request.num,
                return_score=request.return_score,
            )
        
        # ==================================================

        latency_ms = (time.time() - start_time) * 1000

        expected_len = len(request.queries)
        if request.return_score:
            results, scores = result
            if results is None:
                results = []
            if scores is None:
                scores = []
            if len(results) < expected_len:
                results = results + [[] for _ in range(expected_len - len(results))]
            elif len(results) > expected_len:
                results = results[:expected_len]
            if len(scores) < expected_len:
                scores = scores + [[] for _ in range(expected_len - len(scores))]
            elif len(scores) > expected_len:
                scores = scores[:expected_len]
            return {
                "results": results,
                "scores": scores,
                "latency_ms": round(latency_ms, 2),
            }
        else:
            results = result if result is not None else []
            if len(results) < expected_len:
                results = results + [[] for _ in range(expected_len - len(results))]
            elif len(results) > expected_len:
                results = results[:expected_len]
            return {
                "results": results,
                "scores": None,
                "latency_ms": round(latency_ms, 2),
            }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch search failed: {str(e)}"
        )


@router.post("/add")
async def add_document(
    request: AddRequest,
    engine: BaseEngine = Depends(get_engine),
):
    """
    Add a document to the index.
    
    Args:
        request: Add document request
        engine: Engine instance
        
    Returns:
        Add operation result
    """
    try:
        result = engine._add(
            query=request.text,
            return_centroid=request.return_centroid,
            retrain=request.retrain,
        )
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Add document failed: {str(e)}"
        )


@router.post("/batch_add")
async def batch_add_documents(
    request: BatchAddRequest,
    engine: BaseEngine = Depends(get_engine),
):
    """
    Batch add documents to the index.
    
    Args:
        request: Batch add documents request
        engine: Engine instance
        
    Returns:
        Batch add operation result
    """
    try:
        result = engine._batch_add(
            query_list=request.texts,
            return_centroid=request.return_centroid,
            retrain=request.retrain,
        )
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch add documents failed: {str(e)}"
        )


@router.get("/stats", response_model=StatsResponse)
async def get_stats(
    request: Request,
    engine: BaseEngine = Depends(get_engine),
    logger: RequestLogger = Depends(get_logger),
):
    """
    Get server statistics.
    
    Args:
        engine: Engine instance
        logger: Logger instance
        
    Returns:
        Statistics
    """
    engine_stats = {}
    if hasattr(engine, "finished_requests"):
        engine_stats = {
            "finished_requests": engine.finished_requests,
            "request_batch_size": getattr(engine, "request_batch_size", 0),
        }
    async_controller = getattr(engine, "_async_controller", None)
    if async_controller is not None and hasattr(async_controller, "stats_snapshot"):
        try:
            engine_stats["async"] = async_controller.stats_snapshot()
        except Exception:
            engine_stats["async"] = {"stats_error": True}
    
    state_logger = getattr(request.app.state, "logger", None)
    active_logger = state_logger or logger
    if active_logger is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Logger not initialized",
        )
    logger_stats = active_logger.get_stats()
    
    return {
        "engine_stats": engine_stats,
        "logger_stats": logger_stats,
    }


@router.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Faiss Search Server",
        "version": "1.0.0",
        "endpoints": {
            "health": "/api/v1/health",
            "ready": "/api/v1/ready",
            "search": "/api/v1/search",
            "batch_search": "/api/v1/batch_search",
            "add": "/api/v1/add",
            "batch_add": "/api/v1/batch_add",
            "stats": "/api/v1/stats",
            "admin_evicted_lists": "/api/v1/admin/evicted_lists",
            "admin_evict": "/api/v1/admin/evict",
            "admin_load": "/api/v1/admin/load",
            "admin_cluster_stats": "/api/v1/admin/cluster_stats",
            "cmm_weight_state": "/api/v1/admin/cmm_weight_state",
            "cmm_weight_summary": "/api/v1/admin/cmm_weight_summary",
        }
    }


@router.get("/admin/cmm_weight_state")
async def get_cmm_weight_state(
    engine: BaseEngine = Depends(get_engine),
):
    """Return the CMM-private AMS state for sparse IVF weights.

    The endpoint is for the local component adapter.  Raw root and IVF-unit
    identities are never part of the public quote consumed by the GMM.
    """

    controller = getattr(engine, "_async_controller", None)
    snapshot = (
        controller.ams_weight_state_snapshot()
        if controller is not None
        and hasattr(controller, "ams_weight_state_snapshot")
        else None
    )
    if snapshot is None:
        return {
            "schema_version": "ams.weight-state.private.v1",
            "component_id": "vector-index",
            "generation": 0,
            "state": "IDLE",
            "active_calls": [],
            "public_summary": {
                "schema_version": "ams.weight-demand-summary.v1",
                "semantic_generation": 0,
                "active_call_count": 0,
                "active_root_count": 0,
            },
        }
    public = (
        controller.ams_weight_public_summary()
        if hasattr(controller, "ams_weight_public_summary")
        else None
    ) or {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": int(snapshot.get("generation", 0)),
            "active_call_count": len(snapshot.get("active_calls") or ()),
            "active_root_count": len(
                {
                    str(row.get("root_id"))
                    for row in snapshot.get("active_calls") or ()
                }
            ),
        }
    return {**snapshot, "public_summary": public}


@router.get("/admin/cmm_weight_summary")
async def get_cmm_weight_summary(
    engine: BaseEngine = Depends(get_engine),
):
    """Return only aggregate AMS demand; no root or IVF-unit identity."""

    controller = getattr(engine, "_async_controller", None)
    summary = (
        controller.ams_weight_public_summary()
        if controller is not None
        and hasattr(controller, "ams_weight_public_summary")
        else None
    )
    return summary or {
        "schema_version": "ams.weight-demand-summary.v1",
        "semantic_generation": 0,
        "active_call_count": 0,
        "active_root_count": 0,
    }


@router.get("/admin/cmm_readiness")
async def get_cmm_readiness(
    target_budget_bytes: int,
    engine: BaseEngine = Depends(get_engine),
):
    """Return the component-owned strong service-readiness terminal.

    MOCI independently verifies byte convergence.  Faiss has no additional
    whole-model materialization barrier once its engine is live.
    """

    return {
        "strong_ready": engine is not None and int(target_budget_bytes) >= 0
    }


@router.get("/admin/evicted_lists", response_model=EvictedListsResponse)
async def get_evicted_lists(
    engine: BaseEngine = Depends(get_engine),
):
    """Return the set of IVF list IDs currently evicted to CPU (if supported)."""
    if not hasattr(engine, "index") or not hasattr(engine.index, "nlist"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Engine index does not expose IVF lists",
        )
    import faiss  # local import to avoid circular dependencies

    if not hasattr(faiss, "get_evicted_lists"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="faiss.get_evicted_lists is not available",
        )
    try:
        evicted = faiss.get_evicted_lists(engine.index)
        evicted_ids = [int(x) for x in evicted]
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch evicted IVF lists: {exc}",
        )
    return {"evicted_lists": evicted_ids}


@router.post("/admin/evict", response_model=EvictionResponse)
async def evict_lists(
    request: EvictionRequest,
    engine: BaseEngine = Depends(get_engine),
):
    """Manually evict a collection of IVF lists to CPU (if supported by engine)."""
    if not hasattr(engine, "evict_lists"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Engine does not expose evict_lists API",
        )
    try:
        reclaimed = engine.evict_lists(request.list_ids)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evict lists failed: {exc}",
        )
    reclaimed_str_keys = {str(k): int(v) for k, v in reclaimed.items()}
    return {"reclaimed_bytes": reclaimed_str_keys}


@router.post("/admin/load", response_model=LoadResponse)
async def load_lists(
    request: LoadRequest,
    engine: BaseEngine = Depends(get_engine),
):
    """Manually load a collection of IVF lists back to GPU (if supported)."""
    if not hasattr(engine, "load_lists"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Engine does not expose load_lists API",
        )
    try:
        loaded = engine.load_lists(request.list_ids)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Load lists failed: {exc}",
        )
    loaded_str_keys = {str(k): int(v) for k, v in loaded.items()}
    return {"loaded_bytes": loaded_str_keys}


@router.get("/admin/cluster_stats", response_model=ClusterStatsResponse)
async def get_cluster_stats(
    engine: BaseEngine = Depends(get_engine),
):
    """Return backend-provided IVF cluster activation statistics (if available)."""
    if not hasattr(engine, "get_cluster_stats"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Engine does not expose get_cluster_stats API",
        )
    try:
        stats_dict = engine.get_cluster_stats()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch cluster stats: {exc}",
        )

    stats_list: List[Dict[str, Any]] = []
    for list_id, s in (stats_dict or {}).items():
        stats_list.append(
            {
                "list_id": int(list_id),
                "probe_count": int(s.get("probe_count", 0)),
                "load_count": int(s.get("load_count", 0)),
                "last_probe_ts": float(s.get("last_probe_ts", 0)),
            }
        )

    return {"stats": stats_list}


# ---------------------------------------------------------------------------
# /admin/snapshot — read-only aggregate metrics for trace-replay analysis
# ---------------------------------------------------------------------------

class SnapshotResponse(BaseModel):
    """Aggregate engine state snapshot for offline strategy comparison.

    All sections are optional (filtered by include_* query params). A section
    that is structurally unavailable on the current engine returns {}. The
    endpoint is strictly read-only: no GPU pool mutation, no list eviction,
    no rebalance.
    """
    timestamp: float = Field(..., description="Server-side wall-clock seconds (time.time())")
    engine_class: str = Field(..., description="Concrete engine class name")
    cluster_stats: Dict[int, Dict[str, float]] = Field(
        default_factory=dict,
        description="IVF list -> {probe_count, last_probe_ts, load_count}",
    )
    evicted_lists: Dict[int, List[int]] = Field(
        default_factory=dict,
        description="shard_id -> [evicted IVF list ids]; resident set = nlist \\ this",
    )
    chunk_free_stats: Dict[int, List[int]] = Field(
        default_factory=dict,
        description="device_id -> [free_bytes per chunk]; for fragmentation analysis",
    )
    shard_load: Dict[int, int] = Field(
        default_factory=dict,
        description="shard_id -> # of IVF lists owned (CPU-fallback lists excluded)",
    )
    adapter_stats: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="{heterag, literag, ours} -> per-adapter cumulative batch stats",
    )


def _collect_chunk_free_stats(engine: Any) -> Dict[int, List[int]]:
    """Per-device free_bytes vector for each GPU pool chunk.

    Returns {} when GPU resources are unavailable or get_chunk_info is missing.
    Strictly read-only.
    """
    out: Dict[int, List[int]] = {}
    resources = getattr(engine, "_gpu_resources", None) or []
    devices = getattr(engine, "_gpu_device_ids", None) or []
    if not resources or not devices:
        return out
    try:
        from .. import gpu_wrappers
    except ImportError:
        return out
    if not hasattr(gpu_wrappers, "get_chunk_info"):
        return out
    for res, dev in zip(resources, devices):
        try:
            chunks = gpu_wrappers.get_chunk_info(res, int(dev))
            out[int(dev)] = [int(c.get("free_bytes", 0)) for c in (chunks or [])]
        except Exception:
            out[int(dev)] = []
    return out


def _collect_adapter_stats(engine: Any) -> Dict[str, Dict[str, Any]]:
    """Pull cumulative batch stats from each enabled adapter."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, getter in (
        ("heterag", "get_heterag_stats"),
        ("literag", "get_vectorliterag_stats"),
        ("ours", "get_ours_stats"),
    ):
        if not hasattr(engine, getter):
            continue
        try:
            snap = getattr(engine, getter)() or {}
        except Exception:
            snap = {}
        if snap:
            out[label] = {str(k): v for k, v in snap.items()}
    return out


def _collect_evicted_lists(engine: Any) -> Dict[int, List[int]]:
    """Per-shard (or single-index) GPU-evicted list IDs.

    Returns {} when faiss.get_evicted_lists is unavailable.
    Read-only.
    """
    try:
        import faiss as _faiss
    except ImportError:
        return {}
    if not hasattr(_faiss, "get_evicted_lists"):
        return {}
    out: Dict[int, List[int]] = {}
    try:
        iter_shards = getattr(engine, "_iter_gpu_ivf_shards", None)
        shards = list(iter_shards()) if iter_shards else []
    except Exception:
        shards = []
    if not shards and getattr(engine, "index", None) is not None:
        shards = [engine.index]
    for sid, shard in enumerate(shards):
        try:
            out[sid] = [int(x) for x in _faiss.get_evicted_lists(shard)]
        except Exception:
            # Skip this shard rather than producing {sid: []}, which would be
            # misread as "all lists resident on GPU".
            continue
    return out


def _collect_shard_load(engine: Any) -> Dict[int, int]:
    """Count of IVF lists owned by each shard (CPU-fallback shard_id < 0 excluded)."""
    mapping = getattr(engine, "_list_to_shard", None)
    if not mapping:
        return {}
    from collections import Counter
    counter: Counter = Counter()
    for owner in mapping:
        try:
            owner_int = int(owner)
        except (TypeError, ValueError):
            continue
        if owner_int >= 0:
            counter[owner_int] += 1
    return {int(k): int(v) for k, v in counter.items()}


@router.get("/admin/snapshot", response_model=SnapshotResponse)
async def admin_snapshot(
    include_cluster_stats: bool = True,
    include_evicted_lists: bool = True,
    include_chunk_free: bool = True,
    include_shard_load: bool = True,
    include_adapter_stats: bool = True,
    engine: BaseEngine = Depends(get_engine),
):
    """One-shot aggregate metrics pull for offline strategy comparison.

    Used by `agent_playground/abench/scripts/run_retrieval_replay.py` to poll
    engine state at fixed intervals during retrieval replay. Strictly
    read-only — no GPU memory allocation or list movement.

    See docs/trace_format_analysis.md §6 and docs/trace_replay_AUDIT.md
    Audit Gate 2 for the contract.
    """
    cluster_stats: Dict[int, Dict[str, float]] = {}
    if include_cluster_stats and hasattr(engine, "get_cluster_stats"):
        try:
            raw = engine.get_cluster_stats() or {}
        except Exception:
            raw = {}
        for lid, s in raw.items():
            try:
                lid_int = int(lid)
            except (TypeError, ValueError):
                continue
            cluster_stats[lid_int] = {
                "probe_count": float(s.get("probe_count", 0)),
                "load_count": float(s.get("load_count", 0)),
                "last_probe_ts": float(s.get("last_probe_ts", 0.0)),
            }

    evicted = _collect_evicted_lists(engine) if include_evicted_lists else {}
    chunk_free = _collect_chunk_free_stats(engine) if include_chunk_free else {}
    shard_load = _collect_shard_load(engine) if include_shard_load else {}
    adapter_stats = _collect_adapter_stats(engine) if include_adapter_stats else {}

    return {
        "timestamp": time.time(),
        "engine_class": type(engine).__name__,
        "cluster_stats": cluster_stats,
        "evicted_lists": evicted,
        "chunk_free_stats": chunk_free,
        "shard_load": shard_load,
        "adapter_stats": adapter_stats,
    }
