#!/usr/bin/env python3
"""Launch SGLang after applying the local KVCached SGLang patches."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import runpy
from pathlib import Path


def _feature_enabled(name: str) -> bool:
    raw = os.getenv("KVCACHED_PATCH_FEATURES", "")
    extra = os.getenv("KVCACHED_PATCH_FEATURES_EXTRA", "")
    enabled = (
        {"elastic_memory", "shrink", "session", "observability"}
        if not raw.strip()
        else set()
    )
    enabled.update({
        token.strip().lower()
        for token in raw.split(",")
        if token.strip()
    })
    enabled.update({
        token.strip().lower() for token in extra.split(",") if token.strip()
    })
    return name in enabled


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_source_provenance(value: dict[str, object]) -> None:
    raw_path = os.getenv("KVCACHED_RUNTIME_PROVENANCE_PATH", "").strip()
    if not raw_path:
        return
    path = Path(raw_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _seal_kvcached_source() -> dict[str, object]:
    """Fail before serving if Python resolved a different KVCached tree."""

    expected_root = (Path(__file__).resolve().parents[1] / "kvcached").resolve()
    module_names = (
        "kvcached",
        "kvcached.vmm_ops",
        "kvcached.kv_cache_manager",
        "kvcached.page_allocator",
        "kvcached.integration.sglang.interfaces",
        "kvcached.integration.sglang.virtual_geometry",
        "kvcached.integration.sglang.autopatch",
        "kvcached.integration.sglang.ame_budget_terminal",
        "kvcached.integration.sglang.ame_cmm_state_stamp",
        "kvcached.integration.sglang.shrink_planner",
        "kvcached.integration.sglang.radix_cache_patches",
        "kvcached.integration.sglang.session_kvcache_helpers",
    )
    sources = {}
    for name in module_names:
        module = importlib.import_module(name)
        raw_source = getattr(module, "__file__", None)
        if not raw_source:
            raise RuntimeError(f"KVCached module has no source path: {name}")
        source = Path(raw_source).resolve()
        try:
            source.relative_to(expected_root)
        except ValueError as exc:
            raise RuntimeError(
                f"KVCached source mismatch: {name} resolved to {source}; "
                f"expected a file under {expected_root}"
            ) from exc
        sources[name] = {"path": str(source), "sha256": _sha256(source)}

    features = sorted(
        {
            token.strip().lower()
            for variable in (
                "KVCACHED_PATCH_FEATURES",
                "KVCACHED_PATCH_FEATURES_EXTRA",
            )
            for token in os.getenv(variable, "").split(",")
            if token.strip()
        }
    )
    result: dict[str, object] = {
        "schema_version": "ame.kvcached-runtime-source-provenance.v1",
        "valid": True,
        "expected_source_root": str(expected_root),
        "resolved_package_root": str(
            Path(str(sources["kvcached"]["path"])).parent
        ),
        "features": features,
        "instant_budget_resize_enabled": bool(
            {"elastic_memory", "shrink"}.issubset(features)
            and "ame_budget_terminal" in features
        ),
        "modules": sources,
    }
    _write_source_provenance(result)
    print(
        "KVCACHED_RUNTIME_SOURCE_PROVENANCE "
        + json.dumps(result, sort_keys=True),
        flush=True,
    )
    return result


def main() -> None:
    # Import SGLang first so the local no-wrapt fallback can patch it
    # immediately in environments where the .pth import hook is not installed.
    importlib.import_module("sglang")
    importlib.import_module("kvcached.integration.sglang.autopatch")
    provenance = _seal_kvcached_source()
    if provenance["instant_budget_resize_enabled"] is not True and (
        _feature_enabled("ame_budget_terminal")
        or _feature_enabled("ame_state_stamp")
    ):
        raise RuntimeError(
            "AME online control requires elastic_memory, shrink, and "
            "ame_budget_terminal from the sealed KVCached source"
        )

    if _feature_enabled("session") or _feature_enabled("session_scheduling"):
        from sglang.srt.server_args import ServerArgs

        if not getattr(ServerArgs, "__kvcached_session_server_args__", False):
            raise RuntimeError(
                "KVCached SGLang session patch was not applied; "
                "--schedule-policy session would be rejected."
            )

    if _feature_enabled("ame_shadow"):
        from sglang.srt.managers.schedule_policy import PrefillAdder
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        if not getattr(TokenizerManager, "__kvcached_ame_context_tokenizer__", False):
            raise RuntimeError("KVCached AME tokenizer context patch was not applied")
        if not getattr(Scheduler, "__kvcached_ame_context_scheduler__", False):
            raise RuntimeError("KVCached AME scheduler context patch was not applied")
        if not getattr(PrefillAdder, "__kvcached_ame_prefill_projector__", False):
            raise RuntimeError("KVCached AME prefill projector patch was not applied")

    if _feature_enabled("ame_state_stamp"):
        from sglang.srt.managers.schedule_policy import PrefillAdder
        from sglang.srt.managers.scheduler import Scheduler

        if not getattr(Scheduler, "__kvcached_scheduler_patch__", False):
            raise RuntimeError("KVCached AME state-stamp scheduler patch was not applied")
        if not getattr(PrefillAdder, "__kvcached_tp_prefill_budget_patch__", False):
            raise RuntimeError(
                "KVCached CMM prefill-budget patch was not applied"
            )

    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
