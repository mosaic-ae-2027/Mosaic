"""
Read-write lock for the Faiss engine's search/maintenance coordination.

See docs/cpu_offload_highrps_AUDIT.md §3.4 and INV-LO-1..5 for the full
contract. Summary:

* Multiple search callers (readers) may proceed concurrently.
* Any maintenance caller (writer) runs exclusively — no other reader or
  writer may hold the lock.
* Writer-preference: while a writer is waiting, new readers block. This
  avoids writer starvation when search traffic is saturating (the common
  high-RPS scenario).

Usage:

    lock = RWLock()
    with lock.reader():
        engine._batch_search_preencoded(...)   # search path
    with lock.writer():
        faiss.rebalance_ivf_lists(...)         # maintenance path

A plain Lock-compatible shim is provided via ``LockShim``. GPU Faiss defaults
to the shim because ``StandardGpuResources`` temporary memory is stack-ordered;
set FaissEnginConfig.use_rwlock=True only when concurrent searches do not share
one resource instance.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional


class RWLock:
    """Writer-preference read-write lock with context-manager APIs.

    Internals:
      - ``_state``: count of active readers (>=0) and a waiting-writer flag
        (``_writers_waiting`` > 0 means a writer is blocked behind readers).
      - ``_active_writer``: True while a writer holds the lock exclusively.
      - ``_cond``: single Condition guarding all of the above.

    Invariants (must hold while ``_cond`` is not held):
      - (_active_writer and _readers == 0) OR (not _active_writer)
      - _readers >= 0, _writers_waiting >= 0
    """

    __slots__ = ("_cond", "_readers", "_writers_waiting", "_active_writer")

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writers_waiting = 0
        self._active_writer = False

    # ------------------------------------------------------------------
    # Reader side
    # ------------------------------------------------------------------
    def acquire_read(self) -> None:
        with self._cond:
            # INV-LO-3: defer to any waiting writer so readers cannot
            # starve it. A reader only enters when no writer is active
            # and none is queued.
            while self._active_writer or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        with self._cond:
            assert self._readers > 0, "release_read without matching acquire_read"
            self._readers -= 1
            if self._readers == 0 and self._writers_waiting > 0:
                # Wake one writer (and incidentally any readers waiting
                # behind it — they'll re-check the guard and keep waiting).
                self._cond.notify_all()

    # ------------------------------------------------------------------
    # Writer side
    # ------------------------------------------------------------------
    def acquire_write(self, timeout_s: Optional[float] = None) -> bool:
        """Acquire the writer lock.

        INV-LOCK-1: ``timeout_s=None`` preserves original behavior (block
        until granted) and returns True.
        INV-LOCK-2: ``timeout_s > 0`` returns False if the lock cannot be
        granted within the window; ``_writers_waiting`` is decremented so
        no leak.

        Returns True on success, False on timeout.
        """
        with self._cond:
            self._writers_waiting += 1
            try:
                if timeout_s is None:
                    while self._active_writer or self._readers > 0:
                        self._cond.wait()
                else:
                    deadline = time.monotonic() + max(0.0, float(timeout_s))
                    while self._active_writer or self._readers > 0:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return False
                        # Condition.wait(timeout) returns False on timeout; we
                        # re-check guards regardless so spurious wakes are safe.
                        self._cond.wait(timeout=remaining)
                self._active_writer = True
                return True
            finally:
                self._writers_waiting -= 1
                # If we failed (timeout) and we were the last waiter, wake
                # readers that may have been blocked behind us.
                if not self._active_writer and self._writers_waiting == 0:
                    self._cond.notify_all()

    def release_write(self) -> None:
        with self._cond:
            assert self._active_writer, "release_write without matching acquire_write"
            self._active_writer = False
            # Wake everyone; waiters re-check guard conditions.
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # Context-manager facades (INV-LO-4)
    # ------------------------------------------------------------------
    @contextmanager
    def reader(self) -> Iterator[None]:
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def writer(self, timeout_s: Optional[float] = None) -> Iterator[bool]:
        """Writer context-manager.

        Without ``timeout_s`` yields True unconditionally (after blocking).
        With ``timeout_s``, yields True if lock acquired, False if timed out
        — the body must check before writing. On False, ``release_write`` is
        NOT called (nothing to release).
        """
        acquired = self.acquire_write(timeout_s=timeout_s)
        try:
            yield acquired
        finally:
            if acquired:
                self.release_write()

    # Introspection (for tests / observability)
    def debug_state(self) -> dict:
        with self._cond:
            return {
                "readers": self._readers,
                "writers_waiting": self._writers_waiting,
                "active_writer": self._active_writer,
            }


class LockShim:
    """threading.Lock-backed shim exposing the RWLock reader/writer API.

    INV-LO-5: selected when FaissEnginConfig.use_rwlock=False. Both reader()
    and writer() take the same exclusive lock, reproducing pre-D behavior.
    Useful as an escape hatch if an unforeseen RWLock issue appears in a
    production workload.
    """

    __slots__ = ("_lock",)

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire_read(self) -> None:
        self._lock.acquire()

    def release_read(self) -> None:
        self._lock.release()

    def acquire_write(self, timeout_s: Optional[float] = None) -> bool:
        """INV-LOCK-3: symmetric API. ``None`` blocks; positive timeout caps
        the wait. Returns True on success, False on timeout."""
        if timeout_s is None:
            self._lock.acquire()
            return True
        return bool(self._lock.acquire(timeout=max(0.0, float(timeout_s))))

    def release_write(self) -> None:
        self._lock.release()

    @contextmanager
    def reader(self) -> Iterator[None]:
        with self._lock:
            yield

    @contextmanager
    def writer(self, timeout_s: Optional[float] = None) -> Iterator[bool]:
        acquired = self.acquire_write(timeout_s=timeout_s)
        try:
            yield acquired
        finally:
            if acquired:
                self.release_write()

    def debug_state(self) -> dict:
        return {"kind": "shim", "locked": self._lock.locked()}


def make_search_lock(use_rwlock: bool):
    """Return either RWLock or LockShim depending on config.

    See docs/cpu_offload_highrps_AUDIT.md INV-LO-5.
    """
    return RWLock() if bool(use_rwlock) else LockShim()
