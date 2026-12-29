import types

import pytest

from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_SEMANTIC_RETENTION,
    FEATURE_AME_STATE_STAMP,
    FEATURE_SESSION,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_SHRINK,
    get_enabled_features,
    reset_feature_cache,
)
from kvcached.integration.sglang.radix_cache_patches import RadixCachePatch
from kvcached.integration.sglang.scheduler_patches import SchedulerPatch
from kvcached.integration.sglang.session_kvcache_helpers import (
    SessionAwareStrategy,
    node_ownership_provenance,
)


@pytest.fixture(autouse=True)
def _fresh_feature_cache():
    reset_feature_cache()
    yield
    reset_feature_cache()


def _set_features(monkeypatch, value: str):
    monkeypatch.setenv("KVCACHED_PATCH_FEATURES", value)
    monkeypatch.delenv("KVCACHED_PATCH_FEATURES_EXTRA", raising=False)
    reset_feature_cache()
    return get_enabled_features()


def test_legacy_session_alias_expands_to_all_session_behaviors(monkeypatch):
    enabled = _set_features(monkeypatch, FEATURE_SESSION)

    assert {
        FEATURE_SESSION,
        FEATURE_SESSION_OWNERSHIP,
        FEATURE_SESSION_EVICTION,
        FEATURE_SESSION_SCHEDULING,
    } <= enabled


def test_tracking_only_ownership_has_no_local_policy(monkeypatch):
    enabled = _set_features(monkeypatch, FEATURE_SESSION_OWNERSHIP)

    assert FEATURE_SESSION_OWNERSHIP in enabled
    assert FEATURE_SESSION_EVICTION not in enabled
    assert FEATURE_SESSION_SCHEDULING not in enabled
    assert FEATURE_SESSION not in enabled


def test_state_stamp_open_session_is_an_idle_safe_point(monkeypatch):
    _set_features(monkeypatch, FEATURE_AME_STATE_STAMP)
    calls = []

    class Scheduler:
        def open_session(self, recv_req):
            return types.SimpleNamespace(success=True, session_id=recv_req.session_id)

    module = types.ModuleType("state_stamp_idle_scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches._serve_ame_state_stamps_at_safe_point",
        lambda scheduler: calls.append(scheduler),
    )

    assert SchedulerPatch().patch_scheduler(module)
    scheduler = Scheduler()
    result = scheduler.open_session(types.SimpleNamespace(session_id="wake"))

    assert result.success is True
    assert calls == [scheduler]


def test_semantic_retention_is_preserved_when_native_prefill_can_run(monkeypatch):
    _set_features(
        monkeypatch,
        f"{FEATURE_SHRINK},{FEATURE_AME_SEMANTIC_RETENTION}",
    )
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    calls = []

    class Scheduler:
        def __init__(self):
            self.waiting_queue = [
                types.SimpleNamespace(session_params=types.SimpleNamespace(id="session-a"))
            ]
            self.tree_cache = types.SimpleNamespace()

        def get_new_batch_prefill(self):
            calls.append("native-prefill")
            return "prefill"

        def get_next_batch_to_run(self):
            return self.get_new_batch_prefill()

    module = types.ModuleType("semantic_retention_prefill_scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches."
        "preempt_provisional_semantic_session_protection",
        lambda tree, required_tokens=None: calls.append(
            "admission-fallback-release"
        ),
    )
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches.reconcile_private_semantic_retention",
        lambda scheduler: calls.append("reconcile"),
    )

    assert SchedulerPatch().patch_scheduler(module)
    assert Scheduler().get_next_batch_to_run() == "prefill"
    assert calls.count("reconcile") == 2
    assert "admission-fallback-release" not in calls
    assert calls[-1] == "native-prefill"


def test_native_no_prefill_result_does_not_clear_semantic_retention(
    monkeypatch,
):
    _set_features(
        monkeypatch,
        f"{FEATURE_SHRINK},{FEATURE_AME_SEMANTIC_RETENTION}",
    )
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    calls = []

    class Scheduler:
        def __init__(self):
            self.waiting_queue = [
                types.SimpleNamespace(session_params=types.SimpleNamespace(id="session-a"))
            ]
            self.tree_cache = types.SimpleNamespace()

        def get_new_batch_prefill(self):
            calls.append("native-prefill-blocked")
            return None

        def get_next_batch_to_run(self):
            return self.get_new_batch_prefill()

    module = types.ModuleType("semantic_retention_prefill_failure_scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches."
        "preempt_provisional_semantic_session_protection",
        lambda tree, required_tokens=None: calls.append(
            "admission-fallback-release"
        ),
    )
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches.reconcile_private_semantic_retention",
        lambda scheduler: calls.append("reconcile"),
    )

    assert SchedulerPatch().patch_scheduler(module)
    assert Scheduler().get_next_batch_to_run() is None
    assert calls == [
        "reconcile",
        "reconcile",
        "native-prefill-blocked",
    ]


def test_prefill_exception_does_not_mutate_semantic_retention(
    monkeypatch,
):
    _set_features(
        monkeypatch,
        f"{FEATURE_SHRINK},{FEATURE_AME_SEMANTIC_RETENTION}",
    )
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    calls = []

    class Scheduler:
        def __init__(self):
            self.waiting_queue = [
                types.SimpleNamespace(session_params=types.SimpleNamespace(id="session-a"))
            ]
            self.tree_cache = types.SimpleNamespace()

        def get_new_batch_prefill(self):
            calls.append("native-prefill-error")
            raise RuntimeError("synthetic admission failure")

    module = types.ModuleType("semantic_retention_prefill_error_scheduler")
    module.Scheduler = Scheduler
    assert SchedulerPatch().patch_scheduler(module)
    with pytest.raises(RuntimeError, match="synthetic admission failure"):
        Scheduler().get_new_batch_prefill()
    assert calls == ["native-prefill-error"]


def test_decode_pressure_preempts_only_one_provisional_bridge(
    monkeypatch,
):
    _set_features(
        monkeypatch,
        f"{FEATURE_SHRINK},{FEATURE_AME_SEMANTIC_RETENTION}",
    )
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    calls = []

    allocator = types.SimpleNamespace(
        available_size=lambda: 0,
        kvcached_allocator=types.SimpleNamespace(in_shrink=False),
    )
    tree = types.SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        evictable_size=lambda: 0,
    )

    class Batch:
        tree_cache = tree

        @staticmethod
        def is_empty():
            return False

        @staticmethod
        def batch_size():
            return 1

    class Scheduler:
        tree_cache = tree

        def update_running_batch(self, batch):
            calls.append("native-decode-update")
            return batch

    module = types.ModuleType("semantic_retention_decode_pressure_scheduler")
    module.Scheduler = Scheduler
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches."
        "preempt_provisional_semantic_session_protection",
        lambda cache, required_tokens=None: calls.append(
            ("decode-pressure-release", required_tokens)
        ),
    )

    assert SchedulerPatch().patch_scheduler(module)
    batch = Batch()
    assert Scheduler().update_running_batch(batch) is batch
    assert calls == [
        ("decode-pressure-release", 1),
        "native-decode-update",
    ]


def test_shrink_evict_skips_detached_stale_leaf(monkeypatch):
    _set_features(monkeypatch, FEATURE_SHRINK)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    freed = []

    class Node:
        def __init__(self, key, parent=None):
            self.key = [key]
            self.value = [key]
            self.parent = parent
            self.children = {}
            self.lock_ref = 0
            if parent is not None:
                parent.children[key] = self

    class RadixCache:
        def __init__(self):
            self.disable = False
            self.root_node = Node(0)
            parent = Node(1, self.root_node)
            self.attached = Node(2, parent)
            self.stale = Node(3, parent)
            parent.children.pop(3)
            self.evictable_leaves = [self.stale, self.attached]
            self.eviction_strategy = types.SimpleNamespace(get_priority=lambda node: node.key[0])
            self.get_child_key_fn = lambda key: key[0]
            self.token_to_kv_pool_allocator = types.SimpleNamespace(
                kvcached_allocator=object(),
                free=lambda value: freed.extend(value),
            )

        def evict(self, params):
            raise AssertionError("patched eviction was not used")

        def _delete_leaf(self, node):
            key = self.get_child_key_fn(node.key)
            assert node.parent.children.pop(key) is node

        def _record_remove_event(self, node):
            return None

        def update_eviction_metrics(self, count, start):
            return None

    module = types.ModuleType("stale_leaf_radix")
    module.RadixCache = RadixCache
    assert RadixCachePatch().patch_radix_cache(module)

    cache = RadixCache()
    assert cache.evict(types.SimpleNamespace(num_tokens=1)) == 1
    assert freed == [2]
    assert 2 not in cache.attached.parent.children


def test_semantic_retention_regular_evict_preempts_provisional_lease(monkeypatch):
    _set_features(
        monkeypatch,
        f"{FEATURE_SHRINK},{FEATURE_AME_SEMANTIC_RETENTION}",
    )
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    calls = []

    class Node:
        def __init__(self, key, parent=None):
            self.key = [key]
            self.value = [key]
            self.parent = parent
            self.children = {}
            self.lock_ref = 0
            if parent is not None:
                parent.children[key] = self

    class RadixCache:
        def __init__(self):
            self.disable = False
            self.root_node = Node(0)
            self.leaf = Node(1, self.root_node)
            self.evictable_leaves = [self.leaf]
            self.eviction_strategy = types.SimpleNamespace(
                get_priority=lambda node: node.key[0]
            )
            self.get_child_key_fn = lambda key: key[0]
            self.token_to_kv_pool_allocator = types.SimpleNamespace(
                kvcached_allocator=object(),
                free=lambda value: None,
            )

        def evict(self, params):
            raise AssertionError("patched eviction was not used")

        def _delete_leaf(self, node):
            node.parent.children.pop(self.get_child_key_fn(node.key))

        def _record_remove_event(self, node):
            return None

        def update_eviction_metrics(self, count, start):
            return None

    monkeypatch.setattr(
        "kvcached.integration.sglang.radix_cache_patches."
        "preempt_provisional_semantic_session_protection",
        lambda cache, tokens: calls.append((cache, tokens)),
    )
    module = types.ModuleType("semantic_regular_evict_radix")
    module.RadixCache = RadixCache
    assert RadixCachePatch().patch_radix_cache(module)

    cache = RadixCache()
    assert cache.evict(types.SimpleNamespace(num_tokens=1)) == 1
    assert calls == [(cache, 1)]


def test_invalid_explicit_feature_fallback_still_expands_legacy_session(monkeypatch):
    enabled = _set_features(monkeypatch, "not-a-feature")

    assert FEATURE_SESSION_OWNERSHIP in enabled
    assert FEATURE_SESSION_EVICTION in enabled
    assert FEATURE_SESSION_SCHEDULING in enabled


@pytest.mark.parametrize(
    ("requested", "present", "absent"),
    [
        (
            FEATURE_SESSION_EVICTION,
            FEATURE_SESSION_EVICTION,
            FEATURE_SESSION_SCHEDULING,
        ),
        (
            FEATURE_SESSION_SCHEDULING,
            FEATURE_SESSION_SCHEDULING,
            FEATURE_SESSION_EVICTION,
        ),
    ],
)
def test_local_policy_features_require_ownership(monkeypatch, requested, present, absent):
    enabled = _set_features(monkeypatch, requested)

    assert FEATURE_SESSION_OWNERSHIP in enabled
    assert present in enabled
    assert absent not in enabled


def test_ownership_patch_tracks_completed_path_without_changing_eviction(
    monkeypatch,
):
    _set_features(monkeypatch, FEATURE_SESSION_OWNERSHIP)

    class Node:
        def __init__(self, parent=None):
            self.parent = parent
            self.children = {}
            self.session_ids = None
            self.stale_session_ids = None

    ordinary_strategy = object()

    class RadixCache:
        def __init__(self):
            self.root_node = Node()
            self.session_to_nodes = {}
            self.eviction_strategy = ordinary_strategy
            self.disable = False

        def reset(self):
            self.root_node = Node()

        def _split_node(self, key, child, split_len):
            return Node(child.parent)

        def cache_unfinished_req(self, req):
            return None

        def cache_finished_req(self, req):
            req.last_node = Node(self.root_node)
            return "finished"

    module = types.ModuleType("tracking_only_radix")
    module.RadixCache = RadixCache

    monkeypatch.setattr(
        "kvcached.integration.sglang.radix_cache_patches.apply_session_completion_protection",
        lambda *args, **kwargs: pytest.fail("ownership invoked eviction protection"),
    )
    monkeypatch.setattr(
        "kvcached.integration.sglang.radix_cache_patches.update_admission_on_completion",
        lambda *args, **kwargs: pytest.fail("ownership invoked admission policy"),
    )
    monkeypatch.setattr(
        "kvcached.integration.sglang.radix_cache_patches.update_session_stats_on_completion",
        lambda *args, **kwargs: pytest.fail("ownership invoked local-policy stats"),
    )

    assert RadixCachePatch().patch_radix_cache(module)
    cache = RadixCache()
    req = types.SimpleNamespace(
        session_id="session-a",
        last_node=None,
        origin_input_ids=[1, 2],
        output_ids=[3],
    )

    assert cache.cache_finished_req(req) == "finished"
    assert cache.eviction_strategy is ordinary_strategy
    assert not isinstance(cache.eviction_strategy, SessionAwareStrategy)
    assert req.last_node.session_ids == {"session-a"}
    assert req.last_node in cache.session_to_nodes["session-a"]


def test_semantic_retention_establishes_provisional_lease_at_completion(
    monkeypatch,
):
    _set_features(monkeypatch, FEATURE_AME_SEMANTIC_RETENTION)
    calls = []

    class Node:
        def __init__(self, parent=None):
            self.parent = parent
            self.children = {}
            self.session_ids = None
            self.stale_session_ids = None

    class RadixCache:
        def __init__(self):
            self.root_node = Node()
            self.session_to_nodes = {}
            self.disable = False

        def reset(self):
            self.root_node = Node()

        def _split_node(self, key, child, split_len):
            return Node(child.parent)

        def cache_unfinished_req(self, req):
            return None

        def cache_finished_req(self, req):
            req.last_node = Node(self.root_node)
            return "finished"

    module = types.ModuleType("semantic_provisional_radix")
    module.RadixCache = RadixCache
    monkeypatch.setattr(
        "kvcached.integration.sglang.radix_cache_patches.protect_provisional_semantic_session",
        lambda cache, session, node: calls.append((cache, session, node)),
    )

    assert RadixCachePatch().patch_radix_cache(module)
    cache = RadixCache()
    req = types.SimpleNamespace(
        session_id="session-a",
        last_node=None,
        origin_input_ids=[1, 2],
        output_ids=[3],
    )

    assert cache.cache_finished_req(req) == "finished"
    assert calls == [(cache, "session-a", req.last_node)]


def test_ownership_patch_tracks_post_insert_completed_suffix(monkeypatch):
    """The last turn's newly inserted KV must not remain UNKNOWN at close."""

    _set_features(monkeypatch, FEATURE_SESSION_OWNERSHIP)

    class RadixKey:
        def __init__(self, token_ids, extra_key=None, is_bigram=False):
            self.token_ids = list(token_ids)
            self.extra_key = extra_key
            self.is_bigram = is_bigram

        def __len__(self):
            return len(self.token_ids)

        def __getitem__(self, item):
            values = self.token_ids[item]
            if isinstance(item, slice):
                return RadixKey(values, self.extra_key, self.is_bigram)
            return values

    class Node:
        def __init__(self, key=(), parent=None):
            self.key = RadixKey(key)
            self.parent = parent
            self.children = {}
            self.session_ids = None
            self.stale_session_ids = None
            if parent is not None and key:
                parent.children[key[0]] = self

    class RadixCache:
        def __init__(self):
            self.root_node = Node()
            self.session_to_nodes = {}
            self.disable = False
            self.disable_finished_insert = False
            self.page_size = 1
            self.get_child_key_fn = lambda key: key.token_ids[0]
            self.key_match_fn = lambda lhs, rhs: next(
                (
                    index
                    for index, (left, right) in enumerate(zip(lhs.token_ids, rhs.token_ids))
                    if left != right
                ),
                min(len(lhs), len(rhs)),
            )
            self.prefix = Node((1, 2), self.root_node)
            self.suffix = None

        def reset(self):
            self.root_node = Node()

        def _split_node(self, key, child, split_len):
            return Node(parent=child.parent)

        def cache_finished_req(self, req, is_insert=True):
            if is_insert:
                self.suffix = Node((3, 4), self.prefix)
            return "finished"

    module = types.ModuleType("completed_suffix_radix")
    module.RadixCache = RadixCache
    module.RadixKey = RadixKey
    assert RadixCachePatch().patch_radix_cache(module)

    cache = RadixCache()
    req = types.SimpleNamespace(
        session_id="session-a",
        last_node=cache.prefix,
        kv_committed_len=4,
        origin_input_ids=[1, 2, 3],
        output_ids=[4],
        extra_key=None,
    )

    assert cache.cache_finished_req(req) == "finished"
    assert cache.suffix.session_ids == {"session-a"}
    assert cache.suffix in cache.session_to_nodes["session-a"]
    assert node_ownership_provenance(cache.suffix) == "ATTRIBUTED"

    cache._kvcached_clear_session_metadata("session-a")
    assert node_ownership_provenance(cache.prefix) == "VACATED"
    assert node_ownership_provenance(cache.suffix) == "VACATED"


def test_noninsert_completion_does_not_claim_unmaterialized_suffix(monkeypatch):
    _set_features(monkeypatch, FEATURE_SESSION_OWNERSHIP)

    class RadixKey:
        def __init__(self, token_ids, extra_key=None, is_bigram=False):
            self.token_ids = list(token_ids)
            self.extra_key = extra_key
            self.is_bigram = is_bigram

        def __len__(self):
            return len(self.token_ids)

        def __getitem__(self, item):
            values = self.token_ids[item]
            if isinstance(item, slice):
                return RadixKey(values, self.extra_key, self.is_bigram)
            return values

    class Node:
        def __init__(self, key=(), parent=None):
            self.key = RadixKey(key)
            self.parent = parent
            self.children = {}
            self.session_ids = None
            self.stale_session_ids = None
            if parent is not None and key:
                parent.children[key[0]] = self

    class RadixCache:
        def __init__(self):
            self.root_node = Node()
            self.session_to_nodes = {}
            self.disable = False
            self.disable_finished_insert = False
            self.page_size = 1
            self.get_child_key_fn = lambda key: key.token_ids[0]
            self.key_match_fn = lambda lhs, rhs: min(len(lhs), len(rhs))
            self.prefix = Node((1, 2), self.root_node)
            self.other_suffix = Node((3, 4), self.prefix)

        def reset(self):
            self.root_node = Node()

        def _split_node(self, key, child, split_len):
            return Node(parent=child.parent)

        def cache_finished_req(self, req, is_insert=True):
            return "finished"

    module = types.ModuleType("noninsert_suffix_radix")
    module.RadixCache = RadixCache
    module.RadixKey = RadixKey
    assert RadixCachePatch().patch_radix_cache(module)

    cache = RadixCache()
    req = types.SimpleNamespace(
        session_id="aborted-session",
        last_node=cache.prefix,
        kv_committed_len=4,
        origin_input_ids=[1, 2, 3],
        output_ids=[4],
        extra_key=None,
    )

    assert cache.cache_finished_req(req, is_insert=False) == "finished"
    assert cache.prefix.session_ids == {"aborted-session"}
    assert not cache.other_suffix.session_ids
    assert node_ownership_provenance(cache.other_suffix) == "UNKNOWN"


def test_ownership_scheduler_does_not_invoke_admission_or_eviction_feedback(
    monkeypatch,
):
    _set_features(monkeypatch, FEATURE_SESSION_OWNERSHIP)

    class Scheduler:
        def __init__(self):
            self.sessions = {"session-a": object()}
            self.tree_cache = types.SimpleNamespace()

        def open_session(self, recv_req):
            return types.SimpleNamespace(success=True, session_id=recv_req.session_id)

        def handle_generate_request(self, recv_req):
            return "generated"

        def close_session(self, recv_req):
            return "closed"

        def get_next_batch_to_run(self):
            return "next"

    module = types.ModuleType("tracking_only_scheduler")
    module.Scheduler = Scheduler
    module.CloseSessionReqInput = type(
        "CloseSessionReqInput",
        (),
        {"__init__": lambda self, session_id: setattr(self, "session_id", session_id)},
    )
    monkeypatch.setattr(
        "kvcached.integration.sglang.scheduler_patches._try_update_session_schedule_stats",
        lambda *args, **kwargs: pytest.fail("ownership invoked schedule feedback"),
    )

    assert SchedulerPatch().patch_scheduler(module)
    scheduler = Scheduler()
    request = types.SimpleNamespace(
        session_params=types.SimpleNamespace(id="session-a"),
        rid="request-a",
    )

    assert scheduler.handle_generate_request(request) == "generated"
