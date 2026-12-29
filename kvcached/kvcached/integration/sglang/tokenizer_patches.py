"""Tokenizer-oriented SGLang patches.

These patches enrich per-request ``meta_info`` payloads with timing metrics
without modifying the upstream SGLang source tree.
"""

from __future__ import annotations

import types
from typing import Any

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.sglang.patches import SGLANG_ALL_RANGE
from kvcached.integration.version_utils import VersionAwarePatch, version_range


_TIMING_META_FIELDS = (
    "queue_time",
    "prefill_launch_delay",
    "prefill_launch_latency",
    "prefill_finished_ts",
)


class TokenizerTimingMetricsPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.tokenizer_manager"
    target_class = "TokenizerManager"
    patch_name = "tokenizer_timing_metrics"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_batch_output(target_module)

    @version_range(SGLANG_ALL_RANGE)
    def patch_batch_output(self, target_module: types.ModuleType) -> bool:
        cls = self._get_target_class(target_module)
        if cls is None:
            return False

        original = getattr(cls, "_handle_batch_output", None)
        if original is None or self._is_already_patched(original):
            return original is not None

        def _wrapped(self, recv_obj: Any):
            snapshots: list[tuple[Any, Any, int]] = []
            for rid in getattr(recv_obj, "rids", []) or []:
                state = self.rid_to_state.get(rid)
                snapshots.append((rid, state, len(state.out_list) if state else -1))

            result = original(self, recv_obj)

            for index, (_, state, previous_len) in enumerate(snapshots):
                if state is None or previous_len < 0 or len(state.out_list) <= previous_len:
                    continue

                out_entry = state.out_list[-1]
                if not isinstance(out_entry, dict):
                    continue
                meta_info = out_entry.get("meta_info")
                if not isinstance(meta_info, dict):
                    continue

                for attr_name in _TIMING_META_FIELDS:
                    self._add_metric_if_present(recv_obj, attr_name, meta_info, index)

                if state.finished_time_perf > 0.0:
                    self._calculate_timing_metrics(meta_info, state, recv_obj, index)

            return result

        self._mark_as_patched(_wrapped)
        setattr(cls, "_handle_batch_output", _wrapped)
        return True
