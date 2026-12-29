import asyncio
import base64
import json
import pickle
import types

import pytest

from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    AME_CONTEXT_DIGEST_ATTR,
    AMEContextError,
    ame_context_digest,
    ame_context_required,
    decode_ame_context,
    encode_ame_context,
    context_from_request,
)
from kvcached.integration.sglang.ame_shadow_patches import (
    AMEContextSchedulerPatch,
    AMEContextTokenizerPatch,
)
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_SHADOW,
    get_enabled_features,
    reset_feature_cache,
)


def _context(epoch=7):
    return {
        "schema_version": "ame.request-context.v1",
        "problem_id": "opencode:instance-1",
        "root_id": "root-1",
        "continuation_id": "parent",
        "semantic_epoch": epoch,
        "parent_continuation_id": None,
        "join_path": [],
        "root_weight": 1.0,
        "trace_id": "trace-1",
    }


def test_context_round_trip_is_canonical_and_digest_sensitive():
    encoded = encode_ame_context(_context())
    decoded = decode_ame_context(encoded)
    assert decoded == _context()
    assert "=" not in encoded
    assert ame_context_digest(decoded) == ame_context_digest(_context())
    assert ame_context_digest(_context(epoch=8)) != ame_context_digest(decoded)


def test_noncanonical_or_physical_context_is_rejected():
    noncanonical = json.dumps(_context(), indent=2).encode()
    encoded = base64.urlsafe_b64encode(noncanonical).decode().rstrip("=")
    with pytest.raises(AMEContextError, match="not canonical"):
        decode_ame_context(encoded)

    physical = _context()
    physical["kv_pages"] = [1, 2, 3]
    with pytest.raises(AMEContextError, match="unsupported"):
        encode_ame_context(physical)


def test_duplicate_or_oversized_context_header_is_rejected_before_decode():
    class Headers:
        def getlist(self, _name):
            encoded = encode_ame_context(_context())
            return [encoded, encoded]

    with pytest.raises(AMEContextError, match="duplicate"):
        context_from_request(types.SimpleNamespace(headers=Headers()))

    with pytest.raises(AMEContextError, match="encoded size"):
        decode_ame_context("A" * 6000)


def test_context_requirement_can_target_external_route_without_warmup(monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_CONTEXT_REQUIRED", "false")
    monkeypatch.setenv(
        "KVCACHED_AME_CONTEXT_REQUIRED_PATHS", "/v1/chat/completions"
    )
    chat = types.SimpleNamespace(
        url=types.SimpleNamespace(path="/v1/chat/completions")
    )
    warmup = types.SimpleNamespace(url=types.SimpleNamespace(path="/generate"))
    assert ame_context_required(chat) is True
    assert ame_context_required(warmup) is False
    assert ame_context_required() is False


def test_ame_shadow_feature_is_extra_opt_in(monkeypatch):
    monkeypatch.delenv("KVCACHED_PATCH_FEATURES", raising=False)
    monkeypatch.delenv("KVCACHED_PATCH_FEATURES_EXTRA", raising=False)
    reset_feature_cache()
    assert FEATURE_AME_SHADOW not in get_enabled_features()

    monkeypatch.setenv("KVCACHED_PATCH_FEATURES_EXTRA", FEATURE_AME_SHADOW)
    reset_feature_cache()
    enabled = get_enabled_features()
    assert FEATURE_AME_SHADOW in enabled
    assert "session" in enabled
    reset_feature_cache()


def test_tokenizer_header_survives_tokenized_pickle_boundary():
    module = types.ModuleType("fake_tokenizer")

    class TokenizerManager:
        def __init__(self):
            self.sent = []

        async def generate_request(self, obj, request=None):
            tokenized = types.SimpleNamespace(rid=obj.rid)
            self._send_one_request(obj, tokenized, 1.0)
            yield tokenized

        def _send_one_request(self, obj, tokenized_obj, created_time=None):
            self.sent.append(tokenized_obj)
            return tokenized_obj

    module.TokenizerManager = TokenizerManager
    assert AMEContextTokenizerPatch().patch_tokenizer(module)
    request = types.SimpleNamespace(
        headers={"X-AME-Context": encode_ame_context(_context())}
    )
    obj = types.SimpleNamespace(rid="rid-1")

    async def collect():
        return [
            item
            async for item in TokenizerManager().generate_request(obj, request)
        ]

    tokenized = asyncio.run(collect())[0]
    restored = pickle.loads(pickle.dumps(tokenized))
    assert getattr(restored, AME_CONTEXT_ATTR) == _context()
    assert getattr(restored, AME_CONTEXT_DIGEST_ATTR) == ame_context_digest(
        _context()
    )


def test_tokenizer_rejects_copying_one_context_to_batch_child():
    module = types.ModuleType("fake_batch_tokenizer")

    class TokenizerManager:
        async def generate_request(self, obj, request=None):
            child = types.SimpleNamespace(rid="child")
            self._send_one_request(child, types.SimpleNamespace(rid="child"))
            yield child

        def _send_one_request(self, obj, tokenized_obj, created_time=None):
            return tokenized_obj

    module.TokenizerManager = TokenizerManager
    assert AMEContextTokenizerPatch().patch_tokenizer(module)
    request = types.SimpleNamespace(
        headers={"X-AME-Context": encode_ame_context(_context())}
    )

    async def collect():
        return [
            item
            async for item in TokenizerManager().generate_request(
                types.SimpleNamespace(rid="parent"), request
            )
        ]

    with pytest.raises(AMEContextError, match="batch or parallel"):
        asyncio.run(collect())


def test_tokenizer_generator_can_close_from_a_different_async_context():
    module = types.ModuleType("fake_cross_context_tokenizer")

    class TokenizerManager:
        async def generate_request(self, obj, request=None):
            tokenized = types.SimpleNamespace(rid=obj.rid)
            self._send_one_request(obj, tokenized)
            yield tokenized

        def _send_one_request(self, obj, tokenized_obj, created_time=None):
            return tokenized_obj

    module.TokenizerManager = TokenizerManager
    assert AMEContextTokenizerPatch().patch_tokenizer(module)
    request = types.SimpleNamespace(
        headers={"X-AME-Context": encode_ame_context(_context())}
    )
    manager = TokenizerManager()
    generator = manager.generate_request(types.SimpleNamespace(rid="rid"), request)

    async def cross_context_close():
        item = await asyncio.create_task(generator.__anext__())
        await asyncio.create_task(generator.aclose())
        return item

    assert asyncio.run(cross_context_close()).rid == "rid"
    assert manager._kvcached_ame_tokenizer_active == {}


def test_scheduler_binds_context_to_req_and_clears_pending_registry():
    module = types.ModuleType("fake_scheduler")

    class Scheduler:
        def __init__(self):
            self.waiting_queue = []
            self.grammar_manager = types.SimpleNamespace(grammar_queue=[])

        def handle_generate_request(self, recv_req):
            req = types.SimpleNamespace(rid=recv_req.rid)
            self._add_request_to_queue(req)

        def _add_request_to_queue(self, req, is_retracted=False):
            self.waiting_queue.append(req)

    module.Scheduler = Scheduler
    assert AMEContextSchedulerPatch().patch_scheduler(module)
    tokenized = types.SimpleNamespace(rid="rid-1")
    setattr(tokenized, AME_CONTEXT_ATTR, _context())
    setattr(tokenized, AME_CONTEXT_DIGEST_ATTR, ame_context_digest(_context()))
    scheduler = Scheduler()
    scheduler.handle_generate_request(tokenized)
    req = scheduler.waiting_queue[0]
    assert getattr(req, AME_CONTEXT_ATTR) == _context()
    assert getattr(req, AME_CONTEXT_DIGEST_ATTR) == ame_context_digest(_context())
    assert scheduler._kvcached_ame_pending_by_rid == {}


def test_scheduler_retains_pending_context_only_for_grammar_queue():
    module = types.ModuleType("fake_grammar_scheduler")

    class Scheduler:
        def __init__(self):
            self.waiting_queue = []
            self.grammar_manager = types.SimpleNamespace(grammar_queue=[])

        def handle_generate_request(self, recv_req):
            self.grammar_manager.grammar_queue.append(
                types.SimpleNamespace(rid=recv_req.rid)
            )

        def _add_request_to_queue(self, req, is_retracted=False):
            self.waiting_queue.append(req)

    module.Scheduler = Scheduler
    assert AMEContextSchedulerPatch().patch_scheduler(module)
    tokenized = types.SimpleNamespace(rid="grammar-rid")
    setattr(tokenized, AME_CONTEXT_ATTR, _context())
    setattr(tokenized, AME_CONTEXT_DIGEST_ATTR, ame_context_digest(_context()))
    scheduler = Scheduler()
    scheduler.handle_generate_request(tokenized)
    assert set(scheduler._kvcached_ame_pending_by_rid) == {"grammar-rid"}
    req = scheduler.grammar_manager.grammar_queue.pop()
    scheduler._add_request_to_queue(req)
    assert getattr(req, AME_CONTEXT_ATTR) == _context()
    assert scheduler._kvcached_ame_pending_by_rid == {}


def test_scheduler_rejects_digest_mismatch_without_registry_leak():
    module = types.ModuleType("fake_bad_scheduler")

    class Scheduler:
        def __init__(self):
            self.grammar_manager = types.SimpleNamespace(grammar_queue=[])

        def handle_generate_request(self, recv_req):
            raise AssertionError("invalid context must not reach upstream")

        def _add_request_to_queue(self, req, is_retracted=False):
            raise AssertionError("invalid context must not enqueue")

    module.Scheduler = Scheduler
    assert AMEContextSchedulerPatch().patch_scheduler(module)
    tokenized = types.SimpleNamespace(rid="bad-rid")
    setattr(tokenized, AME_CONTEXT_ATTR, _context())
    setattr(tokenized, AME_CONTEXT_DIGEST_ATTR, "stale")
    scheduler = Scheduler()
    with pytest.raises(AMEContextError, match="digest mismatch"):
        scheduler.handle_generate_request(tokenized)
    assert not hasattr(scheduler, "_kvcached_ame_pending_by_rid")
