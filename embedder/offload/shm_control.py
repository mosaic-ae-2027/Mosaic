"""SHM-driven residency controller: bridges InfUMA's byte budget (in the MemInfo
SHM) to the embedder's BINARY whole-unit residency, and publishes footprint +
serving metrics back.

Threading model (hardened against the concurrency review):
  * The poll thread NEVER flips residency inline. It reads the budget, maps it
    to a desired binary state, publishes telemetry, and — only when a flip is
    due and no forward is running — performs the flip under the encoder-owned
    ``_eo_lock`` (acquiring it PROVES no forward is mid-flight, so the flip lands
    exactly as safely as an encode-boundary flip).
  * Footprint is published from the COMMITTED residency (``_committed_offloaded``,
    updated only after a flip completes under the lock), and a transition in
    progress is reported as worst-case RESIDENT — so InfUMA never admits work
    against VRAM the embedder is still using / re-acquiring.
  * A re-read of the budget UNDER the lock right before flipping skips a
    superseded target (TOCTOU). Hysteresis + OOM backoff prevent thrash/spin.
  * stop() sets an event and joins the thread BEFORE any CUDA/model teardown.

Binary budget mapping: offload iff budget < R (resident footprint); onload iff
budget >= R + hysteresis; else hold. Only two feasible budgets (O, R).
"""

import logging
import threading
import time

logger = logging.getLogger("embedder_offload.shm_control")


class ServingCounters:
    """Thread-safe monotonic serving counters fed by the encode path."""

    def __init__(self):
        self._lock = threading.Lock()
        self.arrival = 0
        self.completion = 0
        self.batch = 0
        self.last_latency_us = 0

    def on_arrival(self, n_items: int = 1) -> None:
        count = max(0, int(n_items))
        with self._lock:
            self.arrival += count

    def on_completion(self, latency_us: int, n_items: int = 1) -> None:
        count = max(0, int(n_items))
        with self._lock:
            self.completion += count
            self.batch += 1
            self.last_latency_us = int(latency_us)

    def snapshot(self):
        with self._lock:
            pending = max(0, self.arrival - self.completion)
            return (self.arrival, self.completion, pending, self.batch,
                    self.last_latency_us)


class EmbedderShmController:
    """Owns the poll thread + telemetry publishing + eager-flip convergence."""

    def __init__(self, ctrl, eo_lock, shm, resident_bytes, offloaded_bytes,
                 monotonic, *, poll_interval_ms=30, eager_grace_ms=60,
                 lock_timeout_ms=10, hysteresis_bytes=0, oom_backoff_s=2.0):
        self._ctrl = ctrl                 # ResidencyController
        self._eo_lock = eo_lock           # encoder-owned lock (also held by encode)
        self._shm = shm                   # EmbedderShm
        self._R = int(resident_bytes)
        self._O = int(offloaded_bytes)
        self._now = monotonic             # injected clock (Date.now-free)
        self._poll_s = poll_interval_ms / 1000.0
        self._grace_s = eager_grace_ms / 1000.0
        self._lock_timeout_s = lock_timeout_ms / 1000.0
        # Clamp hysteresis so the offload threshold (R - hysteresis) stays above
        # O and below R — otherwise a hysteresis >= R would disable offload
        # entirely (e.g. a tiny model, or a mis-set knob).
        self._hysteresis = max(0, min(int(hysteresis_bytes), max(0, (self._R - self._O) // 2)))
        self._oom_backoff_s = oom_backoff_s

        self.counters = ServingCounters()
        self._desired_offloaded = ctrl.is_offloaded()   # latched desired state
        self._committed_offloaded = ctrl.is_offloaded()  # safe-point residency
        self._unconverged_since = None
        self._oom_until = 0.0
        self._state_lock = threading.Lock()

        self._stop = threading.Event()
        self._thread = None

    # ---- single source of truth for the flip decision ----
    def _desired_for_budget(self, budget: int, currently_offloaded: bool) -> bool:
        """Binary residency from a byte budget, with anti-flap hysteresis BELOW R.

        onload as soon as InfUMA grants the full resident footprint (budget >= R);
        offload only once budget drops a margin below R. The deadband is
        [R - hysteresis, R): small dips below R don't flap a resident model, but
        budget == R (InfUMA's max_limit) always onloads.
        """
        if currently_offloaded:
            return budget < self._R                       # onload iff budget >= R
        return budget < (self._R - self._hysteresis)      # offload iff clearly under R

    def want_offload(self) -> bool:
        """Read by control.want_offload() at encode top (lazy path)."""
        with self._state_lock:
            return self._desired_offloaded

    def note_committed(self, offloaded: bool) -> None:
        """Called by the encode path after its reconcile, to sync committed state."""
        with self._state_lock:
            self._committed_offloaded = offloaded
            if self._desired_offloaded == offloaded:
                self._unconverged_since = None

    # ---- telemetry ----
    def _publish(self) -> None:
        # Footprint from COMMITTED state; a pending onload is worst-cased to R.
        with self._state_lock:
            committed = self._committed_offloaded
            desired = self._desired_offloaded
        used = self._O if (committed and desired) else self._R
        self._shm.publish_usage(used)
        arrival, completion, pending, batch, last_lat = self.counters.snapshot()
        self._shm.publish_serving(arrival, completion, pending, batch, last_lat,
                                  int(self._now() * 1_000_000))

    # ---- poll loop ----
    def _tick(self) -> None:
        budget = self._shm.read_budget()
        cur = self._ctrl.is_offloaded()
        desired = self._desired_for_budget(budget, cur)
        with self._state_lock:
            if desired != self._desired_offloaded:
                self._desired_offloaded = desired
                self._unconverged_since = self._now()
            elif desired != cur and self._unconverged_since is None:
                self._unconverged_since = self._now()

        self._publish()

        # Eager convergence: only if a flip is due, past the grace window, and
        # not in OOM backoff.
        with self._state_lock:
            due = (self._desired_offloaded != self._ctrl.is_offloaded())
            since = self._unconverged_since
        now = self._now()
        if not due or since is None or (now - since) < self._grace_s:
            return
        if now < self._oom_until:
            return
        if not self._eo_lock.acquire(timeout=self._lock_timeout_s):
            return  # a forward holds it; let that encode's reconcile self-heal
        try:
            # Re-read budget under the lock -> flip to the CURRENT target (TOCTOU).
            budget = self._shm.read_budget()
            desired = self._desired_for_budget(budget, self._ctrl.is_offloaded())
            self._ctrl.reconcile(desired)
            committed = self._ctrl.is_offloaded()
            with self._state_lock:
                self._desired_offloaded = desired
                self._committed_offloaded = committed
                if committed == desired:
                    self._unconverged_since = None
            # OOM backoff: onload requested but reverted to CPU (still offloaded).
            if desired is False and committed is True:
                self._oom_until = now + self._oom_backoff_s
                logger.warning("embedder_offload: onload did not stick (OOM?); backing off")
        finally:
            self._eo_lock.release()
        self._publish()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception("embedder_offload: SHM poll tick failed")
            self._stop.wait(self._poll_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, name="embedder-offload-shm", daemon=True,
        )
        self._thread.start()
        logger.info("embedder_offload: SHM poll thread started (R=%d O=%d)", self._R, self._O)

    def stop(self, join_timeout_s: float = 5.0) -> None:
        """Stop + JOIN the poll thread BEFORE any CUDA/model teardown."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout_s)
            self._thread = None
        try:
            self._shm.close(unlink=True)
        except Exception:
            logger.debug("embedder_offload: shm close failed", exc_info=True)
