"""FastAPI app for the standalone embedder server (Phase 1).

Endpoints:
  POST /embed   {"queries": [str], "is_query": bool}
                -> {"embeddings": [[float,...]], "dim": int, "dtype": "fp16", "count": int}
  GET  /health  -> serving liveness + the consistency contract fields
                   {model_path, pooling, dtype, normalize, dim, device, ready, offloaded}
  GET  /ready   -> 200 once the model is loaded (SHM/offload wiring lands in Phase 4);
                   503 while still loading. Used by the sidecar readiness gate.

The app owns a CoreEncoder. Vectors are L2-normalized fp32, byte-identical to the
in-process faiss Encoder, so the Faiss client (Phase 2) is a drop-in.
"""

import logging
import os
import threading
import time
import itertools
from contextlib import ExitStack
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .encoder_core import CoreEncoder

logger = logging.getLogger("embedder_server")


class EmbedRequest(BaseModel):
    queries: List[str]
    is_query: bool = True
    root_ids: Optional[List[str]] = None
    call_ids: Optional[List[str]] = None


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    dim: int
    dtype: str
    count: int


class _State:
    encoder: Optional[CoreEncoder] = None
    encoders = None
    ready: bool = False
    normalize: bool = True
    lock = threading.Lock()  # serialize encode (offloaded Model-D wants b=1)
    weight_calls = None
    route_counter = None
    route_lock = threading.Lock()


def create_app(model_path, pooling="mean", max_length=512, use_fp16=True,
               device="cuda:0", devices=None, eager_load=True) -> FastAPI:
    app = FastAPI(title="Embedder Server", version="0.1.0")
    state = _State()
    if os.getenv("AMS_WEIGHT_TRACKING_ENABLE", "").strip().lower() in {
        "1", "true", "yes", "on"
    }:
        from ams import WeightCallTracker

        state.weight_calls = WeightCallTracker(
            os.getenv(
                "AMS_EMBEDDER_COMPONENT_ID",
                os.getenv("AMS_COMPONENT_ID", "embedder"),
            )
        )
    app.state.embedder = state
    device_rows = tuple(str(value) for value in (devices or (device,)))
    if not device_rows:
        raise ValueError("at least one embedder device is required")
    cfg = dict(model_path=model_path, pooling=pooling, max_length=max_length,
               use_fp16=use_fp16, device=device_rows[0], devices=device_rows)

    def _load():
        t0 = time.time()
        logger.info("embedder_server: loading %s on %s (fp16=%s)",
                    model_path, device, use_fp16)
        encoders = []
        for logical_device_id, target_device in enumerate(device_rows):
            encoder = CoreEncoder(
                model_path,
                pooling_method=pooling,
                max_length=max_length,
                use_fp16=use_fp16,
                device=target_device,
            )
            # SHM device ids are logical ordinals in the process namespace,
            # matching Faiss and TP execution registration.
            encoder._eo_shm_device = logical_device_id
            # Optional: attach one independent whole-weight CMM per replica.
            if os.getenv("EMBEDDER_OFFLOAD_SHM", "").strip().lower() in {
                "1", "true", "yes", "on"
            }:
                try:
                    from embedder.offload.autopatch import attach
                    if attach(encoder):
                        logger.info(
                            "embedder_server: Model-D offload + SHM attached "
                            "(device=%s, shm_device=%d)",
                            target_device,
                            logical_device_id,
                        )
                except Exception:
                    logger.exception(
                        "embedder_server: offload attach failed on %s; serving resident",
                        target_device,
                    )
            encoders.append(encoder)
        state.encoders = tuple(encoders)
        state.encoder = state.encoders[0]
        state.route_counter = itertools.count()
        state.ready = True
        logger.info(
            "embedder_server: ready in %.1fs (replicas=%d, dim=%d, dtype=%s)",
            time.time() - t0,
            len(state.encoders),
            state.encoder.dim,
            state.encoder.dtype_str,
        )

    @app.on_event("startup")
    def _startup():
        if eager_load:
            _load()

    @app.get("/ready")
    def ready():
        if state.ready and state.encoder is not None:
            return {"ready": True}
        return JSONResponse(status_code=503, content={"ready": False})

    @app.get("/health")
    def health():
        enc = state.encoder
        return {
            "model_path": cfg["model_path"],
            "pooling": cfg["pooling"],
            "dtype": (enc.dtype_str if enc else ("fp16" if use_fp16 else "fp32")),
            "normalize": state.normalize,
            "dim": (enc.dim if enc else None),
            "device": cfg["device"],
            "devices": list(cfg["devices"]),
            "parallelism": "data_parallel" if len(device_rows) > 1 else "single",
            "ready": state.ready,
            "offloaded": (
                all(
                    bool(
                        getattr(
                            getattr(item, "_eo_ctrl", None),
                            "is_offloaded",
                            lambda: False,
                        )()
                    )
                    for item in (state.encoders or ())
                )
                if enc is not None else False
            ),
        }

    @app.get("/cmm/state")
    def cmm_state():
        """Return the CMM-private AMS weight cut over the local UDS.

        A component adapter may consume identities and local units from this
        endpoint before lowering an opaque budget quote.  The GMM must consume
        only that lowered quote, never this endpoint directly.
        """

        tracker = state.weight_calls
        if tracker is None:
            return {
                "schema_version": "ams.weight-state.private.v1",
                "component_id": os.getenv(
                    "AMS_EMBEDDER_COMPONENT_ID",
                    os.getenv("AMS_COMPONENT_ID", "embedder"),
                ),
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
        return {
            **tracker.private_snapshot(),
            "public_summary": tracker.public_summary(),
        }

    @app.get("/cmm/summary")
    def cmm_summary():
        """Return only the aggregate AMS signal safe for quote lowering."""

        tracker = state.weight_calls
        if tracker is None:
            return {
                "schema_version": "ams.weight-demand-summary.v1",
                "semantic_generation": 0,
                "active_call_count": 0,
                "active_root_count": 0,
            }
        return tracker.public_summary()

    @app.get("/cmm/readiness")
    def cmm_readiness(target_budget_bytes: int):
        """Return a strong terminal without exposing native weight state."""

        enc = state.encoder
        if enc is None or not state.ready:
            return {"strong_ready": False}
        offloaded_rows = tuple(
            bool(
                getattr(
                    getattr(item, "_eo_ctrl", None),
                    "is_offloaded",
                    lambda: False,
                )()
            )
            for item in (state.encoders or (enc,))
        )
        return {
            "strong_ready": (
                all(offloaded_rows)
                if int(target_budget_bytes) == 0
                else not any(offloaded_rows)
            )
        }

    @app.post("/embed", response_model=EmbedResponse)
    def embed(req: EmbedRequest):
        if state.encoder is None or not state.ready:
            raise HTTPException(status_code=503, detail="embedder not ready")
        if not req.queries:
            return EmbedResponse(
                embeddings=[], dim=state.encoder.dim,
                dtype=state.encoder.dtype_str, count=0
            )
        if req.root_ids is not None and len(req.root_ids) != len(req.queries):
            raise HTTPException(status_code=422, detail="root_ids cardinality mismatch")
        if req.call_ids is not None and len(req.call_ids) != len(req.queries):
            raise HTTPException(status_code=422, detail="call_ids cardinality mismatch")
        roots = req.root_ids or [
            f"anonymous:{id(req)}:{index}" for index in range(len(req.queries))
        ]
        calls = req.call_ids or [
            f"embed:{id(req)}:{index}" for index in range(len(req.queries))
        ]
        with ExitStack() as active_calls:
            if state.weight_calls is not None:
                for index, root_id in enumerate(roots):
                    call_id = calls[index]
                    active_calls.enter_context(
                        state.weight_calls.active_call(
                            root_id=root_id,
                            call_id=call_id,
                        )
                    )
            with state.route_lock:
                enc = state.encoders[next(state.route_counter) % len(state.encoders)]
            # The attached CMM wrapper owns the per-replica forward lock;
            # requests assigned to different replicas execute concurrently.
            # The legacy no-CMM path keeps the original process-wide lock.
            if getattr(enc, "_eo_ctrl", None) is not None:
                vecs = enc.encode(req.queries, is_query=req.is_query)
            else:
                with state.lock:
                    vecs = enc.encode(req.queries, is_query=req.is_query)
        return EmbedResponse(
            embeddings=vecs.tolist(),
            dim=int(vecs.shape[1]),
            dtype=enc.dtype_str,
            count=int(vecs.shape[0]),
        )

    return app
