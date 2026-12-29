#!/usr/bin/env python3
"""
replay_trace.py — Wave-aware FAISS load replayer for BrowseComp-Plus traces.

Reads the extracted query workload (from trace/extract_queries.py, mode=search)
and replays it against a FAISS retrieval server at a controlled session-arrival
RPS. The key feature over a linear replayer is faithful **parallel retrieval**:
queries that the agent fired in a single LLM turn (a "wave") are replayed
concurrently, while waves within a session run sequentially (barrier between
waves, mirroring turn-by-turn agent reasoning).

This generates the HTTP load that drives the FAISS server's own system trace
(traces/faiss/*.jsonl: trace_id/latency_us/batch_timing_us/scheduler/search).
All queries of a session share one ``session_id`` so the server's session
affinity / cluster grouping / KV-style reuse behaves as in the real agent run.

Two server protocols are supported:

  * ``--protocol batch_search`` (AGInf-Mem): POST {faiss_url}/api/v1/batch_search
        body {"queries": [...], "num": k, "return_score": bool, "session_id": ...}
        A whole wave is sent as ONE batch_search with queries=[all wave queries]
        in ``--parallel-mode batch`` (server batches them), or as N concurrent
        single-query batch_search calls in ``--parallel-mode concurrent``.

  * ``--protocol retrieve`` (BrowseComp-Plus search_r1_server): POST
        {faiss_url}/retrieve body {"query": ...}. Single-query only, so a wave
        is always replayed as N concurrent /retrieve calls.

Usage:
    python trace/replay_trace.py \
        --queries queries.json \
        --faiss-url http://localhost:8011 \
        --protocol batch_search --parallel-mode batch \
        --rps 4 --top-k 5 --output replay_results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Workload model                                                              #
# --------------------------------------------------------------------------- #


@dataclass
class SessionPlan:
    session_id: str
    waves: List[List[str]]  # each wave = list of queries fired in parallel


@dataclass
class RequestResult:
    session_id: str
    wave_id: int
    num_queries: int
    parallel: bool
    latency_ms: float
    status: int
    error: Optional[str] = None


@dataclass
class Stats:
    total_sessions: int = 0
    total_waves: int = 0
    total_queries: int = 0
    parallel_waves: int = 0
    completed_waves: int = 0
    failed_waves: int = 0
    completed_sessions: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    wave_latencies_ms: List[float] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.end_time - self.start_time if self.end_time else 0.0

    def summary(self) -> Dict[str, Any]:
        lats = sorted(self.wave_latencies_ms) if self.wave_latencies_ms else [0.0]

        def pct(p):
            return round(lats[min(len(lats) - 1, int(len(lats) * p))], 2)

        dur = self.duration_s
        return {
            "total_sessions": self.total_sessions,
            "completed_sessions": self.completed_sessions,
            "total_waves": self.total_waves,
            "parallel_waves": self.parallel_waves,
            "completed_waves": self.completed_waves,
            "failed_waves": self.failed_waves,
            "total_queries": self.total_queries,
            "duration_s": round(dur, 2),
            "wave_throughput_per_s": round(self.completed_waves / dur, 2) if dur else 0.0,
            "query_throughput_per_s": round(self.total_queries / dur, 2) if dur else 0.0,
            "wave_latency_avg_ms": round(sum(lats) / len(lats), 2),
            "wave_latency_p50_ms": pct(0.50),
            "wave_latency_p95_ms": pct(0.95),
            "wave_latency_p99_ms": pct(0.99),
        }


def load_session_plans(queries_path: str) -> List[SessionPlan]:
    """Load session plans, reconstructing waves from the extractor output.

    Prefers the ``waves`` field (wave-aware); falls back to treating each flat
    query as its own singleton wave (linear back-compat)."""
    data = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    plans: List[SessionPlan] = []
    for sess in data.get("sessions", []):
        sid = sess["session_id"]
        if sess.get("waves"):
            waves = [list(w.get("queries", [])) for w in sess["waves"]]
            waves = [w for w in waves if w]
        else:
            waves = [[q["query"]] for q in sess.get("queries", []) if q.get("query")]
        if waves:
            plans.append(SessionPlan(session_id=sid, waves=waves))
    return plans


# --------------------------------------------------------------------------- #
# Per-protocol request helpers                                                #
# --------------------------------------------------------------------------- #


async def _post(session, url, payload, timeout):
    async with session.post(
        url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)
    ) as resp:
        status = resp.status
        if status != 200:
            body = await resp.text()
            return status, f"HTTP {status}: {body[:200]}"
        await resp.read()
        return status, None


def _protocol_endpoint(url: str, suffix: str) -> str:
    base = url.rstrip("/")
    return base if base.endswith(suffix) else f"{base}/{suffix.lstrip('/')}"


async def fire_wave(
    session: aiohttp.ClientSession,
    faiss_url: str,
    protocol: str,
    parallel_mode: str,
    session_id: str,
    queries: List[str],
    top_k: int,
    timeout: float,
) -> tuple[int, Optional[str]]:
    """Replay one wave.

    A "wave" is the set of search queries the agent fired in a single LLM turn
    (a fan-out). The K queries of a wave are ALWAYS dispatched with true
    async concurrency (asyncio.gather over non-blocking aiohttp POSTs) — never
    serially — so the replayer reproduces the real concurrent fan-in load.

    parallel_mode controls only HOW the K concurrent requests are shaped:
      * concurrent : K independent POSTs fired together via asyncio.gather.
                     Client-side concurrency is guaranteed regardless of server
                     behaviour. (default; the true-async path.)
      * batch      : the whole wave is sent as ONE /api/v1/batch_search request
                     carrying queries=[...]; concurrency of the K queries then
                     happens server-side. Only valid for the batch_search
                     protocol; used to benchmark the server's internal batching.
    """
    base = faiss_url.rstrip("/")

    # --- batch mode: single server-side batched request (batch_search only) ---
    if protocol == "batch_search" and parallel_mode == "batch":
        payload = {
            "queries": queries,
            "num": top_k,
            "return_score": False,
            "session_id": session_id,
        }
        return await _post(
            session, _protocol_endpoint(base, "/api/v1/batch_search"), payload, timeout
        )

    # --- concurrent mode (default): K POSTs fired together, true async ---------
    if protocol == "batch_search":
        endpoint = _protocol_endpoint(base, "/api/v1/batch_search")

        def build(q):
            return {"queries": [q], "num": top_k, "return_score": False,
                    "session_id": session_id}
    elif protocol == "retrieve":
        endpoint = _protocol_endpoint(base, "/retrieve")

        def build(q):
            return {"query": q}
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    async def one(q):
        return await _post(session, endpoint, build(q), timeout)

    # True concurrency: all K coroutines are scheduled onto the event loop at
    # once; aiohttp keeps the POSTs in flight simultaneously.
    results = await asyncio.gather(*[one(q) for q in queries], return_exceptions=True)

    # Reduce concurrent sub-results to a single wave verdict.
    err = None
    status = 200
    for r in results:
        if isinstance(r, Exception):
            err = str(r)
            status = -1
        else:
            st, e = r
            if e:
                err = e
                status = st
    return status, err


async def run_session(
    session, plan: SessionPlan, args, stats: Stats, results: List[RequestResult]
):
    for wave_id, queries in enumerate(plan.waves):
        t0 = time.monotonic()
        try:
            status, error = await fire_wave(
                session=session,
                faiss_url=args.faiss_url,
                protocol=args.protocol,
                parallel_mode=args.parallel_mode,
                session_id=plan.session_id,
                queries=queries,
                top_k=args.top_k,
                timeout=args.timeout,
            )
        except Exception as e:  # noqa: BLE001
            status, error = -1, str(e)
        lat_ms = (time.monotonic() - t0) * 1000.0

        results.append(
            RequestResult(
                session_id=plan.session_id,
                wave_id=wave_id,
                num_queries=len(queries),
                parallel=len(queries) > 1,
                latency_ms=round(lat_ms, 2),
                status=status,
                error=error,
            )
        )
        if error:
            stats.failed_waves += 1
            logger.warning(
                "FAIL session=%s wave=%d n=%d err=%s",
                plan.session_id[:16], wave_id, len(queries), str(error)[:80],
            )
        else:
            stats.completed_waves += 1
            stats.wave_latencies_ms.append(lat_ms)

        # Optional intra-session gap between waves (~LLM decode time).
        if args.wave_gap_ms > 0 and wave_id < len(plan.waves) - 1:
            await asyncio.sleep(args.wave_gap_ms / 1000.0)

    stats.completed_sessions += 1


async def run_replay(plans: List[SessionPlan], args) -> tuple[Stats, List[RequestResult]]:
    stats = Stats(
        total_sessions=len(plans),
        total_waves=sum(len(p.waves) for p in plans),
        total_queries=sum(len(w) for p in plans for w in p.waves),
        parallel_waves=sum(1 for p in plans for w in p.waves if len(w) > 1),
    )
    results: List[RequestResult] = []
    sem = asyncio.Semaphore(args.concurrency)

    async def bounded(session, plan):
        async with sem:
            await run_session(session, plan, args, stats, results)

    connector = aiohttp.TCPConnector(limit=args.concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        stats.start_time = time.monotonic()
        tasks = []
        if args.rps <= 0:
            for plan in plans:
                tasks.append(asyncio.create_task(bounded(session, plan)))
        else:
            interval = 1.0 / args.rps
            for i, plan in enumerate(plans):
                if i > 0:
                    await asyncio.sleep(random.expovariate(1.0 / interval))
                tasks.append(asyncio.create_task(bounded(session, plan)))
        await asyncio.gather(*tasks, return_exceptions=True)
        stats.end_time = time.monotonic()
    return stats, results


def main():
    parser = argparse.ArgumentParser(description="Wave-aware FAISS trace replayer")
    parser.add_argument("--queries", required=True,
                        help="Extracted queries JSON (trace/extract_queries.py, mode=search)")
    parser.add_argument("--faiss-url", default="http://localhost:8011")
    parser.add_argument("--protocol", choices=["batch_search", "retrieve"],
                        default="batch_search",
                        help="batch_search=AGInf /api/v1/batch_search; retrieve=BCP /retrieve")
    parser.add_argument("--parallel-mode", choices=["batch", "concurrent"],
                        default="batch",
                        help="batch=one server-side /api/v1/batch_search per wave "
                             "(batched encode + one faiss search; default, highest "
                             "throughput); concurrent=K queries fired together via "
                             "asyncio.gather (client-side async, use for the /retrieve "
                             "protocol which has no batch endpoint).")
    parser.add_argument("--rps", type=float, default=4.0,
                        help="Session arrival rate (sessions/sec). <=0 = max burst.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--wave-gap-ms", type=float, default=0.0,
                        help="Sleep between waves within a session (mimics LLM decode).")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    plans = load_session_plans(args.queries)
    if not plans:
        logger.error("No sessions with waves found in %s", args.queries)
        return
    if args.shuffle:
        random.shuffle(plans)

    n_waves = sum(len(p.waves) for p in plans)
    n_par = sum(1 for p in plans for w in p.waves if len(w) > 1)
    logger.info(
        "Loaded %d sessions, %d waves (%d parallel), %d queries",
        len(plans), n_waves, n_par, sum(len(w) for p in plans for w in p.waves),
    )
    logger.info(
        "Replay: protocol=%s parallel_mode=%s rps=%.2f top_k=%d -> %s",
        args.protocol, args.parallel_mode, args.rps, args.top_k, args.faiss_url,
    )

    stats, results = asyncio.run(run_replay(plans, args))

    summary = stats.summary()
    logger.info("=== Replay Complete ===")
    for k, v in summary.items():
        logger.info("  %-26s %s", k, v)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": summary,
                    "config": {
                        "queries_file": args.queries,
                        "faiss_url": args.faiss_url,
                        "protocol": args.protocol,
                        "parallel_mode": args.parallel_mode,
                        "rps": args.rps,
                        "top_k": args.top_k,
                        "wave_gap_ms": args.wave_gap_ms,
                    },
                    "results": [asdict(r) for r in results],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Results saved to %s", out)


if __name__ == "__main__":
    main()
