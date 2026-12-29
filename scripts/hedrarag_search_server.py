#!/usr/bin/env python3
"""Expose HedraRAG_AE's retriever through the Search-R1 batch_search HTTP API.

Mirrors ``scripts/vectorliterag_search_server.py``: loads the customized FAISS
and ``DenseHeteEngineSpec`` / ``get_retriever`` from the ``HedraRAG_AE``
repository (``ASPLOS27-AE`` branch), coalesces concurrent HTTP queries on a
single worker thread with monotonic ``TaskID`` values (avoiding concurrent
``request_dict`` races in upstream ``retrieval_server.py``), and exposes
``/api/v1/ready``, ``/api/v1/batch_search``, ``/health``, and ``/retrieve``.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
import sys
import threading
import time
import types
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class BatchSearchRequest(BaseModel):
    queries: list[str]
    num: int = Field(default=3, ge=1)
    return_score: bool = True
    session_id: str | None = None


class RetrieveRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False
    nprobe: int | None = None


@dataclass
class PendingQuery:
    qid: int
    text: str
    topk: int
    future: asyncio.Future


def _load_hedrarag_modules(hedrarag_repo: str) -> tuple[Any, Any, Any]:
    repo_abs = os.path.abspath(hedrarag_repo)
    faiss_py = os.path.join(repo_abs, "faiss", "build", "faiss", "python")
    pkg_root = os.path.join(repo_abs, "HedraRAG")
    for p in (pkg_root, faiss_py):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import faiss  # noqa: WPS433

    if not hasattr(faiss.IndexIVF, "search_preassigned_heterag"):
        raise RuntimeError(
            f"Loaded faiss from {getattr(faiss, '__file__', 'unknown')}, which lacks "
            "HedraRAG_AE's search_preassigned_heterag C++ extension. "
            "Build HedraRAG_AE first (bash Install.sh)."
        )

    # heterag/__init__.py eagerly imports heterag.executor (vllm) and
    # heterag.prompt.template imports tiktoken (only used by OpenAI prompt
    # truncation).  Bypass heterag/__init__.py when loading the standalone
    # retriever so environments without vllm==0.6.6 / tiktoken work cleanly.
    heterag_dir = os.path.join(pkg_root, "heterag")
    if "heterag" not in sys.modules:
        pkg = types.ModuleType("heterag")
        pkg.__path__ = [heterag_dir]
        sys.modules["heterag"] = pkg
    try:
        import tiktoken as _tiktoken  # noqa: F401, WPS433
    except ModuleNotFoundError:
        prompt_mod = types.ModuleType("heterag.prompt")

        def _get_content(s: Any) -> str:
            if isinstance(s, dict):
                if "contents" in s:
                    return s["contents"]
                if "title" in s and "text" in s:
                    return f"{s['title']}\n{s['text']}"
            if isinstance(s, str):
                return s
            raise ValueError("Get data content failed!")

        prompt_mod.get_content = _get_content  # type: ignore[attr-defined]
        sys.modules.setdefault("heterag.prompt", prompt_mod)

    from heterag.retriever.retrieval_server import get_retriever  # noqa: WPS433
    from heterag.utils import TaskID  # noqa: WPS433

    return faiss, get_retriever, TaskID


class HedraSearchBatcher:
    """Single-worker async batcher driving HedraRAG_AE's staged/speculative step loop."""

    def __init__(self, engine: Any, task_id_cls: Any, max_batch: int, window_ms: float, nprobe: int):
        self.engine = engine
        self.task_id_cls = task_id_cls
        self.max_batch = int(max_batch)
        self.window_s = float(window_ms) / 1000.0
        self.nprobe = int(nprobe)
        self.queue: asyncio.Queue[PendingQuery | None] = asyncio.Queue()
        self.worker: asyncio.Task | None = None
        self._next_qid = 1
        self._qid_lock = threading.Lock()
        self.started_at = time.time()
        self.stats_lock = threading.Lock()
        self.steps = 0
        self.queries = 0
        self.spec_hits = 0
        self.errors = 0
        self.batch_sizes: Counter[int] = Counter()

    def _alloc_qid(self) -> int:
        with self._qid_lock:
            qid = self._next_qid
            self._next_qid += 1
            return qid

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._run())

    async def close(self) -> None:
        await self.queue.put(None)
        if self.worker is not None:
            await self.worker

    async def search(self, text: str, topk: int) -> list[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        qid = self._alloc_qid()
        await self.queue.put(PendingQuery(qid=qid, text=text, topk=int(topk), future=future))
        return await future

    @staticmethod
    def _format_docs(docs: Any, topk: int) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for doc in (docs or [])[:topk]:
            if isinstance(doc, dict):
                formatted.append(doc)
            elif isinstance(doc, str):
                formatted.append({"text": doc, "contents": doc})
            else:
                formatted.append({"text": str(doc), "contents": str(doc)})
        return formatted

    def _step_sync(self, new_items: list[PendingQuery]) -> list[tuple[int, bool, Any]]:
        if new_items:
            queries = [it.text for it in new_items]
            tids = [self.task_id_cls(it.qid, 0, "R", it.text) for it in new_items]
            nprobes = [self.nprobe for _ in new_items]
            self.engine.add_requests(queries, tids, nprobes)
        taskid_list, batch_results = self.engine.step()
        emitted: list[tuple[int, bool, Any]] = []
        for tid, docs in zip(taskid_list, batch_results):
            emitted.append((int(tid.id), bool(getattr(tid, "begin_spec", False)), docs))
        return emitted

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        in_flight: dict[int, PendingQuery] = {}
        stopping = False

        while True:
            new_items: list[PendingQuery] = []
            if not in_flight and not getattr(self.engine, "request_dict", None):
                if stopping:
                    return
                first = await self.queue.get()
                if first is None:
                    return
                new_items.append(first)
                deadline = loop.time() + self.window_s
                while len(new_items) < self.max_batch:
                    rem = deadline - loop.time()
                    if rem <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self.queue.get(), timeout=rem)
                    except asyncio.TimeoutError:
                        break
                    if nxt is None:
                        stopping = True
                        break
                    new_items.append(nxt)
            else:
                while len(new_items) < self.max_batch and not self.queue.empty():
                    nxt = self.queue.get_nowait()
                    if nxt is None:
                        stopping = True
                        break
                    new_items.append(nxt)

            if new_items:
                for it in new_items:
                    in_flight[it.qid] = it
                with self.stats_lock:
                    self.queries += len(new_items)
                    self.batch_sizes[len(new_items)] += 1

            try:
                emitted = await loop.run_in_executor(None, self._step_sync, new_items)
                with self.stats_lock:
                    self.steps += 1
                for qid, is_spec, docs in emitted:
                    if is_spec:
                        with self.stats_lock:
                            self.spec_hits += 1
                        continue
                    item = in_flight.get(qid)
                    if item is not None and not item.future.done():
                        item.future.set_result(self._format_docs(docs, item.topk))
                    if qid not in self.engine.request_dict:
                        in_flight.pop(qid, None)
                        if hasattr(self.engine, "history_info_dict"):
                            self.engine.history_info_dict.pop(qid, None)
                # Clean any entries already popped from engine.request_dict
                for qid in list(in_flight.keys()):
                    if qid not in self.engine.request_dict and in_flight[qid].future.done():
                        in_flight.pop(qid, None)
                        if hasattr(self.engine, "history_info_dict"):
                            self.engine.history_info_dict.pop(qid, None)
            except BaseException as exc:
                with self.stats_lock:
                    self.errors += len(in_flight)
                for item in in_flight.values():
                    if not item.future.done():
                        item.future.set_exception(exc)
                in_flight.clear()
                self.engine.request_dict.clear()
                self.engine.new_request_list.clear()

    def stats(self) -> dict[str, Any]:
        with self.stats_lock:
            return {
                "ready": True,
                "uptime_s": time.time() - self.started_at,
                "steps": self.steps,
                "queries": self.queries,
                "spec_hits": self.spec_hits,
                "errors": self.errors,
                "batch_sizes": {str(k): v for k, v in sorted(self.batch_sizes.items())},
            }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HedraRAG_AE Search-R1 HTTP adapter")
    ap.add_argument("--hedrarag-repo", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--e5", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18033)
    ap.add_argument("--nprobe", type=int, default=512)
    ap.add_argument("--nprobe-minibatch", type=int, default=64)
    ap.add_argument("--spec-total-size", type=int, default=8)
    ap.add_argument("--retrieval-batch-size", type=int, default=32)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--dispatcher-max-batch", type=int, default=16)
    ap.add_argument("--dispatcher-window-ms", type=float, default=5.0)
    ap.add_argument("--gpu-onloading", action="store_true", default=True)
    return ap.parse_args()


def make_app(args: argparse.Namespace) -> FastAPI:
    state: dict[str, Any] = {"engine": None, "batcher": None, "faiss_file": ""}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        faiss_mod, get_retriever, task_id_cls = _load_hedrarag_modules(args.hedrarag_repo)
        cfg = {
            "index_path": args.index,
            "corpus_path": args.corpus,
            "retrieval_method": "e5",
            "retrieval_model_path": args.e5,
            "retrieval_topk": args.topk,
            "nprobe": args.nprobe,
            "nprobe_minibatch": args.nprobe_minibatch,
            "retrieval_batch_size": args.retrieval_batch_size,
            "continuous_retrieval": True,
            "speculative_retrieval": True,
            "spec_total_size": args.spec_total_size,
            "spec_method": "heteRAG",
            "gpu_onloading": args.gpu_onloading,
            "gpu_memory_utilization": 0.8,
            "use_sentence_transformer": False,
            "retrieval_use_fp16": True,
            "retrieval_pooling_method": "mean",
            "retrieval_query_max_length": 512,
            "corpus_source": "local",
            "return_embedding": False,
            "faiss_gpu": False,
            "device": "cuda",
        }
        engine = await asyncio.get_running_loop().run_in_executor(None, get_retriever, cfg)
        batcher = HedraSearchBatcher(
            engine,
            task_id_cls=task_id_cls,
            max_batch=args.dispatcher_max_batch,
            window_ms=args.dispatcher_window_ms,
            nprobe=args.nprobe,
        )
        await batcher.start()
        # Warm up encoder and staged IVF search before advertising readiness
        await batcher.search("HedraRAG warmup query", args.topk)
        state.update(engine=engine, batcher=batcher, faiss_file=getattr(faiss_mod, "__file__", ""))
        yield
        await batcher.close()

    app = FastAPI(title="HedraRAG_AE Search-R1 adapter", lifespan=lifespan)

    @app.get("/health")
    @app.get("/api/v1/ready")
    async def health() -> dict[str, Any]:
        return {
            "ready": state["batcher"] is not None,
            "status": "healthy" if state["batcher"] is not None else "starting",
            "faiss_file": state["faiss_file"],
        }

    @app.get("/api/v1/stats")
    async def stats() -> dict[str, Any]:
        batcher = state["batcher"]
        if batcher is None:
            return {"ready": False}
        val = batcher.stats()
        val["nprobe"] = args.nprobe
        val["nprobe_minibatch"] = args.nprobe_minibatch
        val["spec_total_size"] = args.spec_total_size
        val["faiss_file"] = state["faiss_file"]
        return val

    @app.post("/retrieve")
    async def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        batcher = state["batcher"]
        if batcher is None:
            raise HTTPException(status_code=503, detail="retriever not ready")
        k = int(req.topk or args.topk)
        docs = await asyncio.gather(*(batcher.search(q, k) for q in req.queries))
        resp: dict[str, Any] = {"result": docs}
        if req.return_scores:
            resp["scores"] = [[0.0] * len(d) for d in docs]
        return resp

    @app.post("/api/v1/batch_search")
    async def batch_search(req: BatchSearchRequest) -> dict[str, Any]:
        batcher = state["batcher"]
        if batcher is None:
            raise HTTPException(status_code=503, detail="retriever not ready")
        if not req.queries:
            raise HTTPException(status_code=422, detail="queries must not be empty")
        started = time.perf_counter()
        docs = await asyncio.gather(*(batcher.search(q, req.num) for q in req.queries))
        return {
            "results": docs,
            "scores": [[0.0] * len(d) for d in docs] if req.return_score else None,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    return app


def main() -> None:
    args = parse_args()
    uvicorn.run(make_app(args), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
