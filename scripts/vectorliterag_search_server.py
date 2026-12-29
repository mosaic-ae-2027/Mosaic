#!/usr/bin/env python3
"""Expose VectorLiteRAG-AE's hybrid retriever through the Search-R1 API.

The upstream replay harness calls ``VLiteEngine`` in-process and discards the
retrieved documents.  This adapter keeps that retrieval method intact while
allowing the repository's canonical, constrained Search-R1 replay driver to be
used for matched experiments.  Concurrent HTTP queries are coalesced with the
same max-batch / time-window policy as ``tools/sr1/replay.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class BatchSearchRequest(BaseModel):
    queries: list[str]
    num: int = Field(default=3, ge=1)
    return_score: bool = True
    session_id: str | None = None


@dataclass
class PendingQuery:
    text: str
    topk: int
    future: asyncio.Future


class SearchBatcher:
    """One-worker dynamic dispatcher matching VectorLiteRAG's replay harness."""

    def __init__(self, engine: Any, max_batch: int, window_ms: float):
        self.engine = engine
        self.max_batch = int(max_batch)
        self.window_s = float(window_ms) / 1000.0
        self.queue: asyncio.Queue[PendingQuery | None] = asyncio.Queue()
        self.worker: asyncio.Task | None = None
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.batches = 0
        self.queries = 0
        self.errors = 0
        self.batch_sizes: Counter[int] = Counter()
        self.wall_ms_total = 0.0
        self.wall_ms_max = 0.0
        self.embed_ms_total = 0.0
        self.scan_ms_total = 0.0
        self.quantizer_ms_total = 0.0

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._run())

    async def close(self) -> None:
        await self.queue.put(None)
        if self.worker is not None:
            await self.worker

    async def search(self, text: str, topk: int) -> tuple[list[int], list[float]]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self.queue.put(PendingQuery(text=text, topk=int(topk), future=future))
        return await future

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            if first is None:
                return
            batch = [first]
            deadline = loop.time() + self.window_s
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
                if item is None:
                    await self.queue.put(None)
                    break
                batch.append(item)

            started = time.perf_counter()
            try:
                max_topk = max(item.topk for item in batch)
                distances, ids = await loop.run_in_executor(
                    None,
                    self.engine.search,
                    [item.text for item in batch],
                    max_topk,
                )
                distances = np.asarray(distances)
                ids = np.asarray(ids)
                for row, item in enumerate(batch):
                    k = item.topk
                    valid_pairs = [
                        (int(doc_id), float(score))
                        for doc_id, score in zip(
                            ids[row, :k].tolist(), distances[row, :k].tolist()
                        )
                        if int(doc_id) >= 0
                    ]
                    item.future.set_result(
                        (
                            [doc_id for doc_id, _ in valid_pairs],
                            [score for _, score in valid_pairs],
                        )
                    )
            except BaseException as exc:  # propagate the same failure to the batch
                with self.lock:
                    self.errors += len(batch)
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                with self.lock:
                    self.batches += 1
                    self.queries += len(batch)
                    self.batch_sizes[len(batch)] += 1
                    self.wall_ms_total += elapsed_ms
                    self.wall_ms_max = max(self.wall_ms_max, elapsed_ms)
                    self.embed_ms_total += float(getattr(self.engine, "last_embed_ms", 0.0))
                    self.scan_ms_total += float(getattr(self.engine, "last_scan_ms", 0.0))
                    self.quantizer_ms_total += float(
                        getattr(self.engine, "last_quantizer_ms", 0.0)
                    )

    def stats(self) -> dict[str, Any]:
        with self.lock:
            batches = self.batches
            return {
                "ready": True,
                "uptime_s": time.time() - self.started_at,
                "batches": batches,
                "queries": self.queries,
                "errors": self.errors,
                "batch_sizes": {str(k): v for k, v in sorted(self.batch_sizes.items())},
                "mean_batch_size": (self.queries / batches) if batches else 0.0,
                "mean_wall_ms_per_batch": (self.wall_ms_total / batches) if batches else 0.0,
                "max_wall_ms_per_batch": self.wall_ms_max,
                "mean_embed_ms_per_batch": (self.embed_ms_total / batches) if batches else 0.0,
                "mean_scan_ms_per_batch": (self.scan_ms_total / batches) if batches else 0.0,
                "mean_quantizer_ms_per_batch": (
                    self.quantizer_ms_total / batches if batches else 0.0
                ),
            }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectorliterag-repo", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--part-dir", required=True)
    parser.add_argument("--e5", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18033)
    parser.add_argument("--ngpu", type=int, default=4)
    parser.add_argument("--nprobe", type=int, default=512)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--search-slo-ms", type=float, default=400.0)
    parser.add_argument("--dispatcher-max-batch", type=int, default=16)
    parser.add_argument("--dispatcher-window-ms", type=float, default=5.0)
    parser.add_argument("--enable-swap", action="store_true")
    parser.add_argument("--cpu-in-ram", action="store_true")
    return parser.parse_args()


def make_app(args: argparse.Namespace) -> FastAPI:
    state: dict[str, Any] = {"engine": None, "batcher": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        sys.path.insert(0, args.vectorliterag_repo)
        from vliterag.vlite_engine import VLiteEngine

        engine = VLiteEngine(
            args.index,
            args.part_dir,
            args.e5,
            nprobe=args.nprobe,
            topk=args.topk,
            ngpu=args.ngpu,
            enable_swap=args.enable_swap,
            search_slo_ms=args.search_slo_ms,
            cpu_in_ram=args.cpu_in_ram,
        )
        # Materialize the lazy encoder and warm every retrieval stage before ready.
        await asyncio.get_running_loop().run_in_executor(
            None, engine.search, ["VectorLiteRAG warmup query"], args.topk
        )
        batcher = SearchBatcher(
            engine,
            max_batch=args.dispatcher_max_batch,
            window_ms=args.dispatcher_window_ms,
        )
        await batcher.start()
        state.update(engine=engine, batcher=batcher)
        yield
        await batcher.close()

    app = FastAPI(title="VectorLiteRAG Search-R1 adapter", lifespan=lifespan)

    @app.get("/health")
    @app.get("/api/v1/ready")
    async def health() -> dict[str, bool]:
        return {"ready": state["batcher"] is not None}

    @app.get("/api/v1/stats")
    async def stats() -> dict[str, Any]:
        batcher = state["batcher"]
        if batcher is None:
            return {"ready": False}
        value = batcher.stats()
        engine = state["engine"]
        value["nprobe"] = int(engine.nprobe)
        value["topk"] = int(engine.topk)
        value["ngpu"] = int(engine.ngpu)
        value["enable_swap"] = bool(engine.enable_swap)
        value["gpu_hot_clusters"] = int(np.count_nonzero(engine.shard_lut >= 0))
        value["cpu_cold_clusters"] = int(np.count_nonzero(engine.shard_lut < 0))
        return value

    @app.post("/api/v1/batch_search")
    async def batch_search(request: BatchSearchRequest) -> dict[str, Any]:
        batcher = state["batcher"]
        if batcher is None:
            raise HTTPException(status_code=503, detail="retriever not ready")
        if not request.queries:
            raise HTTPException(status_code=422, detail="queries must not be empty")
        started = time.perf_counter()
        try:
            found = await asyncio.gather(
                *(batcher.search(query, request.num) for query in request.queries)
            )
        except BaseException as exc:
            raise HTTPException(status_code=500, detail=f"search failed: {exc}") from exc

        # Upstream replay discards document text and injects recorded oracle
        # information.  Return stable IDs/scores in the canonical API schema.
        results = [[{"id": doc_id} for doc_id in ids] for ids, _ in found]
        scores = [score for _, score in found]
        return {
            "results": results,
            "scores": scores if request.return_score else None,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    return app


def main() -> None:
    args = parse_args()
    if args.ngpu <= 0 or args.nprobe <= 0 or args.dispatcher_max_batch <= 0:
        raise SystemExit("ngpu, nprobe, and dispatcher-max-batch must be positive")
    if not math.isfinite(args.dispatcher_window_ms) or args.dispatcher_window_ms < 0:
        raise SystemExit("dispatcher-window-ms must be finite and non-negative")
    uvicorn.run(make_app(args), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
