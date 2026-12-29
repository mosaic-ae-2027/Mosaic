"""Dependency-free post-import hook.

``wrapt`` (used by kvcached's autopatch) is not installed in the Faiss serving
venv, so we register a tiny ``MetaPathFinder`` that fires a callback right after
the target module finishes loading. This lets the patch run the moment the
server imports ``faiss.engine.encoder`` — no eager import of the heavy faiss
package at interpreter startup, no new dependency.
"""

import importlib
import importlib.abc
import importlib.util
import logging
import sys

logger = logging.getLogger("embedder_offload.import_hook")


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, target: str, callback):
        self._target = target
        self._callback = callback
        self._in_progress = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self._target or self._in_progress:
            return None
        # Re-enter the normal machinery to get the real spec, guarding against
        # infinite recursion (our finder is first on sys.meta_path).
        self._in_progress = True
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:  # pragma: no cover - defensive
            logger.exception("embedder_offload: find_spec(%s) failed", fullname)
            return None
        finally:
            self._in_progress = False

        if spec is None or spec.loader is None:
            return None

        orig_exec = spec.loader.exec_module
        cb = self._callback

        def exec_module(module, _orig=orig_exec, _cb=cb):
            _orig(module)
            try:
                _cb(module)
            except Exception:  # never let a patch failure break the import
                logger.exception("embedder_offload: patch callback failed")

        # SourceFileLoader instances are per-spec, so shadowing exec_module on
        # this instance is safe and does not affect other imports.
        try:
            spec.loader.exec_module = exec_module
        except (AttributeError, TypeError):  # pragma: no cover - exotic loaders
            logger.warning("embedder_offload: cannot wrap loader for %s", fullname)
            return None
        return spec


def register(target: str, callback) -> None:
    """Arrange for ``callback(module)`` to run after ``target`` is imported.

    If the module is already imported, the callback fires immediately.
    """
    existing = sys.modules.get(target)
    if existing is not None:
        try:
            callback(existing)
        except Exception:
            logger.exception("embedder_offload: patch callback failed (already-imported)")
        return
    sys.meta_path.insert(0, _PostImportFinder(target, callback))
