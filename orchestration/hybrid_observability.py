"""Opt-in passive engine/router observations for a frozen hybrid experiment."""
from __future__ import annotations

import asyncio
import functools
import json
import os
from pathlib import Path
import threading
import time


class Journal:
    def __init__(self, name: str):
        self.root = Path(os.environ["HYBRID_OBSERVATION_DIR"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.lock = threading.Lock()

    def write(self, event: str, **fields):
        row = {"schema": "hybrid.observation.v1", "source": self.name,
               "event": event, "pid": os.getpid(), "unix_s": time.time(),
               "monotonic_ns": time.monotonic_ns(), **fields}
        raw = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock:
            with (self.root / (self.name + ".jsonl")).open("a") as f:
                f.write(raw)
            tmp = self.root / (self.name + ".latest.tmp")
            tmp.write_text(raw)
            tmp.replace(self.root / (self.name + ".latest.json"))


def install_sglang():
    if not os.getenv("HYBRID_OBSERVATION_DIR"):
        return
    from sglang.srt.managers.scheduler import Scheduler
    if getattr(Scheduler, "_hybrid_observed", False):
        return
    original = Scheduler.__init__

    @functools.wraps(original)
    def init(scheduler, *args, **kwargs):
        original(scheduler, *args, **kwargs)
        name = os.environ["HYBRID_COMPONENT_ID"]
        journal = Journal(f"engine-{name}-rank{scheduler.tp_rank}")
        unit = int(os.environ["HYBRID_KV_BYTES_PER_TOKEN_PER_RANK"])
        dynamic = os.getenv("ENABLE_KVCACHED", "").lower() in {"1", "true"}

        def sample():
            while True:
                try:
                    waiting = tuple(scheduler.waiting_queue)
                    queued_ids = {str(r.rid) for r in waiting}
                    active = {}
                    for attr in ("running_batch", "cur_batch", "last_batch"):
                        batch = getattr(scheduler, attr, None)
                        for r in tuple(getattr(batch, "reqs", ()) or ()):
                            if getattr(r, "finished_reason", None) is None:
                                active[str(r.rid)] = r
                    for rid in queued_ids:
                        active.pop(rid, None)
                    capacity = int(scheduler.max_total_num_tokens)
                    allocator = scheduler.token_to_kv_pool_allocator
                    # Static SGLang's available_size is a CPU-side slot count.
                    # Dynamic physical usage comes from its own budget protocol.
                    free_tokens = None if dynamic else int(allocator.available_size())
                    journal.write(
                        "engine_sample", component=name, tp_rank=scheduler.tp_rank,
                        tp_size=scheduler.tp_size, running_req=len(active),
                        queued_req=len(queued_ids), token_capacity=capacity,
                        kv_budget_bytes_per_rank=None if dynamic else capacity * unit,
                        kv_bytes_per_token_per_rank=unit,
                        allocated_tokens=None if free_tokens is None else capacity-free_tokens,
                        allocator_available_tokens=free_tokens,
                        dynamic_budget_requires_cmm_observation=dynamic,
                        running_request_ids=sorted(active) if scheduler.tp_rank == 0 else None,
                        queued_request_ids=sorted(queued_ids) if scheduler.tp_rank == 0 else None,
                    )
                except Exception as exc:
                    journal.write("observation_error", error=repr(exc))
                time.sleep(1)
        threading.Thread(target=sample, name="hybrid-passive-observation", daemon=True).start()
    Scheduler.__init__ = init
    Scheduler._hybrid_observed = True


def prompt_estimation_payload(payload):
    """Exclude constrained-replay transport fields from TA's prompt estimate."""
    excluded = {"regex", "ebnf", "structured_outputs", "guided_regex", "guided_grammar"}
    view = {k: v for k, v in payload.items() if k not in excluded}
    if isinstance(view.get("extra_body"), dict):
        view["extra_body"] = {k: v for k, v in view["extra_body"].items() if k not in excluded}
    return view


def install_thunderagent(app, router):
    if not os.getenv("HYBRID_OBSERVATION_DIR"):
        return
    journal = Journal("router-" + os.environ["HYBRID_COMPONENT_ID"])
    waiting = {}
    def capacity_snapshot():
        result = {}
        for url, backend in router.backends.items():
            try:
                config = backend.cache_config
                result[url] = {
                    "token_capacity": None if config is None else config.total_tokens_capacity,
                    "remaining_capacity_tokens": None if config is None else backend.remaining_capacity(),
                    "active_program_tokens": backend.active_program_tokens,
                    "reasoning_program_tokens": backend.reasoning_program_tokens,
                    "acting_program_tokens": backend.acting_program_tokens,
                    "future_paused_tokens": backend.future_paused_tokens,
                    "shared_tokens": backend.shared_tokens,
                    "use_acting_token_decay": backend.use_acting_token_decay,
                }
            except Exception as exc:
                result[url] = {"observation_error": repr(exc)}
        return result

    before = router.update_program_before_request
    wait_resume = router._wait_for_resume

    async def update(program_id, state, payload):
        view = prompt_estimation_payload(payload)
        journal.write("request_arrived", program_id=program_id,
                      excluded_replay_constraint_fields=sorted(set(payload)-set(view)))
        result = await before(program_id, state, view)
        journal.write("request_admitted", program_id=program_id,
                      admitted=bool(result), estimated_context_tokens=state.total_tokens)
        return result

    async def wait(program_id, state, *args, **kwargs):
        key = id(asyncio.current_task())
        waiting[key] = program_id
        journal.write("request_wait_begin", program_id=program_id, router_queued_req=len(waiting))
        try:
            return await wait_resume(program_id, state, *args, **kwargs)
        finally:
            waiting.pop(key, None)
            journal.write("request_wait_end", program_id=program_id, router_queued_req=len(waiting))

    release_program = router.release_program
    async def release(program_id, *args, **kwargs):
        result = await release_program(program_id, *args, **kwargs)
        journal.write("program_release", program_id=program_id, released=bool(result))
        return result
    router.release_program = release

    router.update_program_before_request = update
    router._wait_for_resume = wait
    for method in ("_pause_program", "_resume_program", "_mark_program_for_pause"):
        original = getattr(router, method)
        def wrapped(*args, _original=original, _method=method, **kwargs):
            state = next((a for a in (*args, *kwargs.values()) if hasattr(a, "program_id")), None)
            capacity_before = capacity_snapshot()
            result = _original(*args, **kwargs)
            journal.write("scheduler_decision", operation=_method,
                          program_id=getattr(state, "program_id", args[0] if args else None),
                          program_tokens=getattr(state, "total_tokens", None),
                          capacity_before=capacity_before, capacity_after=capacity_snapshot())
            return result
        setattr(router, method, wrapped)

    async def sample():
        while True:
            journal.write("router_sample", router_queued_req=len(waiting),
                          waiting_request_program_ids=list(waiting.values()),
                          programs=router.get_program_stats(), backend_capacity=capacity_snapshot(),
                          scheduling_enabled=router.scheduling_enabled)
            await asyncio.sleep(1)

    @app.on_event("startup")
    async def start():
        app.state.hybrid_sampler = asyncio.create_task(sample())

    @app.on_event("shutdown")
    async def stop():
        app.state.hybrid_sampler.cancel()
        try:
            await app.state.hybrid_sampler
        except asyncio.CancelledError:
            pass
