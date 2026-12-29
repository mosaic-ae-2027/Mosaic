"""
Memory Orchestrator for cross-component budget management.

Phase 5 (T-L) rewrite: the per-component shrink path is now a strict
plan→evict→migrate→write_SHM pipeline driven by ``ShrinkPlanner``.

Flow for a Faiss shrink (target < current pool):

    1. min_guarantee gate            — early; no side effects on rejection
                                       (audit fix P1-4)
    2. get_pool_layout               — atomic snapshot (T-F)
    3. ShrinkPlanner.plan(...)       — Phase-1 cold eviction plan +
                                       Phase-2 inter-GPU migration plan
    4. coordinated_shrink_evict_lists — Phase-1 executor (T-H)
    5. coordinated_shrink_migrate     — Phase-2 executor (T-I)
    6. set_memory_budget_per_device   — strong-sync SHM write (T-K)

Any ConnectorError from steps 4-6 aborts the pipeline and records a
``budget_set_failed`` ScalingEvent. INV-3 (no SHM write on partial
migration) is enforced by the connector's ConnectorError translation
(Phase 4 T-J).

Non-Faiss components and Faiss expand/no-shrink paths fall through to
the legacy direct ``set_memory_budget`` call.
"""

import logging
import os
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from ..exceptions import ComponentNotFoundError, ConnectorError
from ..policy.strategies import AllocationStrategy, CooperativeStrategy
from ..registry import ComponentHandle, ComponentRegistry
from ..types import (
    BudgetSnapshot,
    MemoryInfo,
    PendingShrinkIntent,
    PendingShrinkStatus,
    PriorityTier,
    ResizeStatus,
    ScalingEvent,
)
from .shrink_planner import ShrinkPlan, ShrinkPlanner


logger = logging.getLogger(__name__)
_SHRINK_TARGET_TOLERANCE_BYTES = 64 * 1024 * 1024


class MemoryOrchestrator:
    """Cross-component memory budget orchestration with priority awareness.

    Computes and applies memory budgets using pluggable AllocationStrategy
    implementations. Each component's connector receives the new budget
    via ``set_memory_budget*``; Faiss shrinks additionally go through the
    coordinated plan→evict→migrate pipeline.
    """

    def __init__(
        self,
        registry: ComponentRegistry,
        event_recorder: Optional[Callable[[ScalingEvent], None]] = None,
        shrink_planner: Optional[ShrinkPlanner] = None,
    ):
        self._registry = registry
        self._lock = threading.RLock()
        self._event_recorder = event_recorder
        # Allow tests / advanced configs to inject a tuned planner.
        self._planner = shrink_planner or ShrinkPlanner()
        self._pending_shrink_intents: Dict[str, PendingShrinkIntent] = {}

    # ------------------------------------------------------------------ #
    # ScalingEvent helper
    # ------------------------------------------------------------------ #
    def _record_scaling_event(
        self,
        event_type: str,
        component_name: str,
        bytes_changed: int,
        reason: str,
        priority: Optional[PriorityTier] = None,
        success: bool = True,
        error_message: Optional[str] = None,
    ) -> None:
        if self._event_recorder:
            event = ScalingEvent(
                timestamp=datetime.now(),
                event_type=event_type,
                component_name=component_name,
                bytes_changed=bytes_changed,
                reason=reason,
                priority=priority,
                success=success,
                error_message=error_message,
            )
            self._event_recorder(event)

    # ------------------------------------------------------------------ #
    # Public: rebalance
    # ------------------------------------------------------------------ #
    def rebalance(
        self,
        strategy: AllocationStrategy,
        total_budget: int,
        dry_run: bool = False,
        respect_bounds: bool = False,
    ) -> Dict[str, int]:
        """Rebalance memory budgets across all components.

        Args:
            strategy: Allocation strategy to compute target per-component
                budget.
            total_budget: Total GPU memory budget to distribute.
            dry_run: If True, return targets without writing anything.
            respect_bounds: If True, components whose current SHM budget is
                already within ``[min_guarantee, max_limit]`` are left alone
                (no SHM write, ``skipped_in_bounds`` scaling event recorded).
                Out-of-bounds components are still adjusted, with target
                clamped to ``[min_guarantee, max_limit]``. Default False
                preserves the aggressive legacy behavior expected by tests.

        Returns:
            Dict mapping component name to target bytes (the strategy's
            computed values; note that when ``respect_bounds`` is True some
            of those values are NOT written to SHM).
        """
        with self._lock:
            components = self._registry.list_components()
            if not components or total_budget <= 0:
                return {}

            targets = strategy.compute_allocation(components, total_budget)

            if dry_run:
                return targets

            shrink_actions = []
            expand_actions = []
            for name, target in targets.items():
                try:
                    handle = self._registry.get(name)
                except ComponentNotFoundError:
                    continue
                if respect_bounds and self._is_current_budget_in_bounds(handle, name):
                    continue
                effective_target = int(target)
                if respect_bounds:
                    effective_target = self._clamp_to_bounds(handle, effective_target)
                current_desired = self._desired_budget_for_apply_decision(handle)
                action = (handle, name, effective_target, current_desired)
                if effective_target < current_desired:
                    shrink_actions.append(action)
                else:
                    expand_actions.append(action)

            generic_shrink_pending = False
            for handle, name, effective_target, _ in shrink_actions:
                self._apply_target(handle, name, effective_target)
                if not self._component_actual_within_target(
                    handle, effective_target
                ):
                    generic_shrink_pending = True
                    self._record_scaling_event(
                        event_type="rebalance",
                        component_name=name,
                        bytes_changed=0,
                        reason="actual_budget_not_released",
                        priority=handle.memory_config.priority_tier,
                        success=False,
                    )

            # Rebalance is shrink-first. If a shrink is still pending by
            # actual-budget accounting, do not hand that capacity to expanders.
            self.process_pending_shrink_intents()
            pending_shrink = (
                self.has_pending_shrink_intents() or generic_shrink_pending
            )
            for handle, name, effective_target, current_capacity in expand_actions:
                if pending_shrink and effective_target > current_capacity:
                    self._record_scaling_event(
                        event_type="rebalance",
                        component_name=name,
                        bytes_changed=0,
                        reason="expand_blocked_by_pending_shrink",
                        priority=handle.memory_config.priority_tier,
                        success=False,
                    )
                    continue
                self._apply_target(handle, name, effective_target)

            return targets

    def apply_component_target(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
        record_events: bool = True,
    ) -> bool:
        """Apply one component target through the same path as rebalance.

        Runtime scaling and direct budget APIs need the Faiss coordinated
        shrink path too; otherwise they bypass the planner and often leave a
        PARTIAL pool state. ``record_events=False`` lets callers emit their own
        domain-specific ScalingEvent without duplicating rebalance events.
        """
        with self._lock:
            return self._apply_target(
                handle, name, int(target), record_events=record_events
            )

    def has_pending_shrink_intents(self) -> bool:
        """Return True when any shrink intent still owns unreleased capacity."""
        return any(
            intent.status != PendingShrinkStatus.DONE
            for intent in self._pending_shrink_intents.values()
        )

    def process_pending_shrink_intents(self) -> bool:
        """Retry force shrink for pending intents against a fresh snapshot."""
        for name, intent in list(self._pending_shrink_intents.items()):
            if intent.status in (PendingShrinkStatus.DONE, PendingShrinkStatus.FAILED):
                continue
            try:
                handle = self._registry.get(name)
            except ComponentNotFoundError:
                intent.status = PendingShrinkStatus.FAILED
                intent.error_message = "component not found"
                self._pending_shrink_intents.pop(name, None)
                continue
            self._force_shrink_if_fresh_snapshot(
                handle,
                intent,
                record_events=True,
            )
        return self.has_pending_shrink_intents()

    # ------------------------------------------------------------------ #
    # respect_bounds helpers
    # ------------------------------------------------------------------ #
    def _is_current_budget_in_bounds(
        self, handle: ComponentHandle, name: str
    ) -> bool:
        """Return True if handle's current SHM budget is within [min, max].

        Records a ``skipped_in_bounds`` ScalingEvent when it returns True, so
        the decision is observable via ``gmm scaling log``.
        """
        min_g = int(handle.memory_config.min_guarantee or 0)
        max_l = handle.memory_config.max_limit
        max_l_int = int(max_l) if max_l is not None else None
        try:
            current = self._desired_budget_for_apply_decision(handle)
        except Exception as exc:
            logger.debug(
                "[respect_bounds:%s] get_current_budget failed (%s); "
                "falling through to normal apply.",
                name, exc,
            )
            return False
        if current <= 0:
            return False
        if current < min_g:
            return False
        if max_l_int is not None and current > max_l_int:
            return False
        self._record_scaling_event(
            event_type="rebalance",
            component_name=name,
            bytes_changed=0,
            reason="skipped_in_bounds",
            priority=handle.memory_config.priority_tier,
            success=True,
        )
        logger.info(
            "[respect_bounds:%s] current=%d in [%d, %s]; skipping SHM write.",
            name, current, min_g,
            max_l_int if max_l_int is not None else "inf",
        )
        return True

    def _clamp_to_bounds(self, handle: ComponentHandle, target: int) -> int:
        """Clamp target to [min_guarantee, max_limit] (used for respect_bounds)."""
        min_g = int(handle.memory_config.min_guarantee or 0)
        max_l = handle.memory_config.max_limit
        target = max(target, min_g)
        if max_l is not None:
            target = min(target, int(max_l))
        return target

    def _read_budget_snapshot(
        self, handle: ComponentHandle
    ) -> Optional[BudgetSnapshot]:
        getter = getattr(handle.connector, "get_budget_snapshot", None)
        if not callable(getter):
            return None
        try:
            snapshot = getter()
        except Exception as exc:
            logger.debug(
                "[budget_snapshot:%s] get_budget_snapshot failed: %s",
                handle.name, exc,
            )
            return None
        if isinstance(snapshot, BudgetSnapshot):
            return snapshot
        return None

    def _budget_for_apply_decision(self, handle: ComponentHandle) -> int:
        """Actual capacity baseline used for accounting and release checks.

        Faiss budget commands are per-GPU, so use the maximum per-device actual
        capacity to avoid treating an unreleased GPU as already shrunk. This
        must not be used to classify whether a new desired target is shrink or
        expand; rollback targets can be above desired while still below actual.
        """
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is not None:
            if (
                handle.caps.uses_per_device_budget
                and snapshot.per_device_actual
            ):
                return max(int(v) for v in snapshot.per_device_actual.values())
            return int(snapshot.actual_budget_bytes)
        return int(handle.connector.get_current_budget())

    def _desired_budget_for_apply_decision(self, handle: ComponentHandle) -> int:
        """Desired budget baseline used to classify target direction.

        Direction must be based on MemInfo.total_size / desired target, not on
        actual ownership. After a partial Faiss shrink, actual can remain above
        both the failed target and the rollback target; using actual there turns
        rollback into another coordinated shrink/migration.
        """
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is not None:
            if (
                handle.caps.uses_per_device_budget
                and snapshot.per_device_desired
            ):
                values = [
                    int(v) for v in snapshot.per_device_desired.values()
                    if int(v) > 0
                ]
                if values:
                    return max(values)
            return int(snapshot.desired_budget_bytes)
        return int(handle.connector.get_current_budget())

    def _component_actual_within_target(
        self,
        handle: ComponentHandle,
        target: int,
    ) -> bool:
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is None:
            return True
        threshold = int(target) + _SHRINK_TARGET_TOLERANCE_BYTES
        if handle.caps.uses_per_device_budget and snapshot.per_device_actual:
            return all(int(v) <= threshold for v in snapshot.per_device_actual.values())
        return int(snapshot.actual_budget_bytes) <= threshold

    # ------------------------------------------------------------------ #
    # Per-component dispatch
    # ------------------------------------------------------------------ #
    def _apply_target(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
        record_events: bool = True,
    ) -> bool:
        """Apply ``target`` bytes to one component, choosing path by capability."""
        # Classify direction by desired budget, not actual ownership. Actual is
        # deliberately used later for capacity accounting, but using it here
        # turns rollback/expand after a partial shrink into another Faiss
        # coordinated shrink and can migrate lists while trying to recover.
        try:
            old_budget = self._desired_budget_for_apply_decision(handle)
        except Exception as exc:
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=0,
                    reason="get_current_budget_failed",
                    success=False,
                    error_message=str(exc),
                )
            return False

        # Coordinated shrink path: only for components that declare a migratory
        # (coordinated evict->migrate) shrink effect, and only when shrinking.
        is_shrink = target < old_budget
        routes_coordinated = handle.caps.routes_coordinated_shrink
        if (routes_coordinated and is_shrink
                and not getattr(handle.connector, "supports_atomic_budget_effect", False)):
            return self._coordinated_shrink_faiss(
                handle, name, target, record_events=record_events
            )
        return self._direct_set_budget(
            handle, name, target, record_events=record_events
        )

    # ------------------------------------------------------------------ #
    # Direct path (components without a coordinated shrink, or expand / no-op)
    # ------------------------------------------------------------------ #
    def _direct_set_budget(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
        record_events: bool = True,
    ) -> bool:
        try:
            converged = handle.connector.set_memory_budget(target)
        except Exception as exc:
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=0,
                    reason="budget_set_failed",
                    success=False,
                    error_message=str(exc),
                )
            return False
        if record_events:
            self._record_scaling_event(
                event_type="rebalance",
                component_name=name,
                bytes_changed=target,
                reason="budget_set" if converged else "budget_set_partial",
                priority=handle.memory_config.priority_tier,
                success=True,
            )
        return bool(converged)

    # ------------------------------------------------------------------ #
    # Coordinated-shrink path (Faiss)
    # ------------------------------------------------------------------ #
    def _coordinated_shrink_faiss(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
        record_events: bool = True,
    ) -> bool:
        connector = handle.connector

        # 1. Early min_guarantee gate (audit P1-4).
        min_g = int(handle.memory_config.min_guarantee or 0)
        if target < min_g:
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=0,
                    reason="below_min_guarantee",
                    success=False,
                    error_message=(
                        f"target {target} < min_guarantee {min_g}; "
                        "no side effects executed."
                    ),
                )
            logger.warning(
                "[coordinated_shrink:%s] target %d < min_guarantee %d; aborting.",
                name, target, min_g,
            )
            return False

        intent = self._register_pending_shrink_intent(handle, name, target)

        # 2. Snapshot. If layout RPC fails or the connector lacks the new
        #    interface, fall back to the legacy direct write — safer than
        #    blocking a budget update altogether.
        if not (
            hasattr(connector, "get_pool_layout")
            and hasattr(connector, "coordinated_shrink_evict_lists")
            and hasattr(connector, "coordinated_shrink_migrate")
            and hasattr(connector, "set_memory_budget_per_device")
        ):
            logger.info(
                "[coordinated_shrink:%s] connector lacks coordinated APIs; "
                "falling back to direct Faiss budget set.",
                name,
            )
            return self._set_faiss_shrink_budget_and_maybe_force(
                handle,
                name,
                target,
                intent,
                record_events=record_events,
                success_reason="faiss_shrink_ok",
                partial_reason="faiss_shrink_partial_convergence",
            )

        try:
            layout = connector.get_pool_layout()
        except Exception as exc:
            logger.warning(
                "[coordinated_shrink:%s] get_pool_layout failed (%s); "
                "falling back to direct Faiss budget set.",
                name, exc,
            )
            return self._set_faiss_shrink_budget_and_maybe_force(
                handle,
                name,
                target,
                intent,
                record_events=record_events,
                success_reason="faiss_shrink_ok",
                partial_reason="faiss_shrink_partial_convergence",
            )

        # 3. Plan. Per-GPU pool target = elastic budget (pool-only).
        #    Budget unification: total_bytes IS the elastic budget, no subtraction
        #    needed. The C++ pollLoop reads rawBudget directly as poolTarget.
        per_gpu_target_pool: Dict[int, int] = {}
        for k, shard in layout.items():
            if k == "__meta__":
                continue
            try:
                g = int(k)
            except (TypeError, ValueError):
                continue
            # Budget unification: per_gpu_target is elastic (pool-only), no subtraction
            # needed. Fixed overhead is constant, not in budget.
            per_gpu_target_pool[g] = max(0, target)

        try:
            plan: ShrinkPlan = self._planner.plan(layout, per_gpu_target_pool)
        except Exception as exc:
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=0,
                    reason="planner_failed",
                    success=False,
                    error_message=str(exc),
                )
            logger.exception("[coordinated_shrink:%s] planner failed", name)
            return False

        logger.info(
            "[coordinated_shrink:%s] plan summary: %s; feasible=%s",
            name, plan.summary, plan.feasible,
        )

        # 4. Phase-1 evictions (cold lists → CPU). Skip RPC when empty so
        #    the no-op path stays cheap.
        evict_dict = {
            g: list(p.evict_list_ids)
            for g, p in plan.per_gpu.items() if p.evict_list_ids
        }
        if evict_dict:
            try:
                ev = connector.coordinated_shrink_evict_lists(evict_dict)
                logger.info(
                    "[coordinated_shrink:%s] evict ok: total_bytes=%d, n=%d",
                    name,
                    int(ev.get("total_bytes_evicted", 0)),
                    int(ev.get("n_evicted", 0)),
                )
            except ConnectorError as exc:
                if record_events:
                    self._record_scaling_event(
                        event_type="rebalance",
                        component_name=name,
                        bytes_changed=0,
                        reason="evict_lists_failed",
                        success=False,
                        error_message=str(exc),
                    )
                logger.error(
                    "[coordinated_shrink:%s] evict failed; aborting before "
                    "migrate/SHM-write (INV-3): %s",
                    name, exc,
                )
                return False

        # 5. Phase-2 inter-GPU migrations.
        if plan.migrations:
            try:
                mg = connector.coordinated_shrink_migrate(
                    [m.to_dict() for m in plan.migrations]
                )
                logger.info(
                    "[coordinated_shrink:%s] migrate ok: bytes=%d, "
                    "nvlink=%d, cpu_fb=%d",
                    name,
                    int(mg.get("bytes_transferred", 0)),
                    int(mg.get("nvlink_transfers", 0)),
                    int(mg.get("cpu_fallbacks", 0)),
                )
            except ConnectorError as exc:
                if record_events:
                    self._record_scaling_event(
                        event_type="rebalance",
                        component_name=name,
                        bytes_changed=0,
                        reason="migrate_failed",
                        success=False,
                        error_message=str(exc),
                    )
                logger.error(
                    "[coordinated_shrink:%s] migrate failed; SHM not "
                    "written (INV-3): %s",
                    name, exc,
                )
                return False

        # 6. Strong-sync SHM write — only reached when evict + migrate ACK.
        return self._set_faiss_shrink_budget_and_maybe_force(
            handle,
            name,
            target,
            intent,
            record_events=record_events,
            success_reason="coordinated_shrink_ok"
            if plan.feasible
            else "coordinated_shrink_partial_balance",
            partial_reason="coordinated_shrink_partial_convergence",
        )

    def _set_faiss_shrink_budget_and_maybe_force(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
        intent: PendingShrinkIntent,
        record_events: bool,
        success_reason: str,
        partial_reason: str,
    ) -> bool:
        connector = handle.connector
        try:
            if hasattr(connector, "set_memory_budget_per_device"):
                results = connector.set_memory_budget_per_device(target)
            else:
                converged = connector.set_memory_budget(target)
                results = {} if converged else {
                    0: type(
                        "_BudgetResult",
                        (),
                        {
                            "status": ResizeStatus.FAILED,
                            "actual_budget": target + _SHRINK_TARGET_TOLERANCE_BYTES + 1,
                            "error": "direct set_memory_budget did not converge",
                        },
                    )()
                }
        except Exception as exc:
            intent.status = PendingShrinkStatus.FAILED
            intent.error_message = str(exc)
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=0,
                    reason="set_memory_budget_failed",
                    success=False,
                    error_message=str(exc),
                )
            logger.exception(
                "[coordinated_shrink:%s] set_memory_budget_per_device raised",
                name,
            )
            return False

        if self._shrink_reached_target(results, target):
            self._mark_shrink_done(intent)
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=target,
                    reason=success_reason,
                    priority=handle.memory_config.priority_tier,
                    success=True,
                )
            return True

        self._update_intent_from_results(intent, results)
        force_ok = self._force_shrink_if_fresh_snapshot(
            handle,
            intent,
            record_events=record_events,
        )
        if force_ok:
            if record_events:
                self._record_scaling_event(
                    event_type="rebalance",
                    component_name=name,
                    bytes_changed=target,
                    reason="force_shrink_ok",
                    priority=handle.memory_config.priority_tier,
                    success=True,
                )
            return True

        failed = {
            d: (
                getattr(r, "error", "")
                or f"{getattr(r, 'status', ResizeStatus.FAILED).name}: "
                f"actual={getattr(r, 'actual_budget', 0)} target={target}"
            )
            for d, r in results.items()
            if not self._device_reached_shrink_target(r, target)
        }
        if record_events:
            self._record_scaling_event(
                event_type="rebalance",
                component_name=name,
                bytes_changed=target,
                reason=partial_reason,
                priority=handle.memory_config.priority_tier,
                success=False,
                error_message=str(failed or intent.error_message),
            )
        return False

    def _register_pending_shrink_intent(
        self,
        handle: ComponentHandle,
        name: str,
        target: int,
    ) -> PendingShrinkIntent:
        snapshot = self._read_budget_snapshot(handle)
        device_ids = []
        if snapshot is not None:
            device_ids = sorted(
                set(snapshot.per_device_actual.keys())
                | set(snapshot.per_device_desired.keys())
            )
        if not device_ids:
            device_ids = [0]
        intent = PendingShrinkIntent(
            component_name=name,
            component_type=handle.component_type,
            target_budget_bytes=int(target),
            per_device_target={int(d): int(target) for d in device_ids},
        )
        self._pending_shrink_intents[name] = intent
        return intent

    def _update_intent_from_results(
        self,
        intent: PendingShrinkIntent,
        results: Dict[int, Any],
    ) -> None:
        observed_actual = {
            int(d): int(getattr(r, "actual_budget", 0))
            for d, r in (results or {}).items()
            if int(getattr(r, "actual_budget", 0)) > 0
        }
        if observed_actual:
            intent.last_observed_actual = observed_actual
        intent.status = PendingShrinkStatus.SOFT_PENDING

    def _force_shrink_if_fresh_snapshot(
        self,
        handle: ComponentHandle,
        intent: PendingShrinkIntent,
        record_events: bool,
    ) -> bool:
        snapshot = self._read_budget_snapshot(handle)
        if snapshot is None:
            return False
        if snapshot.timestamp <= intent.requested_at:
            return False

        intent.fresh_snapshot_at = snapshot.timestamp
        actuals = snapshot.per_device_actual or {0: snapshot.actual_budget_bytes}
        intent.last_observed_actual = {
            int(d): int(v) for d, v in actuals.items()
        }
        if self._snapshot_reached_shrink_target(snapshot, intent):
            self._mark_shrink_done(intent)
            return True

        if not self._snapshot_exceeds_shrink_target(snapshot, intent):
            return False

        intent.status = PendingShrinkStatus.FORCE_WARNING
        if record_events:
            self._record_scaling_event(
                event_type="rebalance",
                component_name=intent.component_name,
                bytes_changed=0,
                reason="force_warning",
                priority=handle.memory_config.priority_tier,
                success=False,
                error_message=str(intent.last_observed_actual),
            )

        now = datetime.now()
        if intent.last_force_attempt_at is not None:
            elapsed_s = (
                now - intent.last_force_attempt_at
            ).total_seconds()
            retry_interval_s = max(
                0.5,
                float(os.environ.get("GMM_FORCE_SHRINK_RETRY_INTERVAL_S", "5.0")),
            )
            if elapsed_s < retry_interval_s:
                logger.debug(
                    "[force_shrink:%s] retry deferred for %.1fs "
                    "(attempts=%d, last_error=%s)",
                    intent.component_name,
                    retry_interval_s - elapsed_s,
                    intent.force_attempts,
                    intent.error_message,
                )
                return False

        connector = handle.connector
        if not hasattr(connector, "set_memory_budget_per_device"):
            intent.status = PendingShrinkStatus.FAILED
            intent.error_message = "connector lacks force shrink API"
            return False

        intent.status = PendingShrinkStatus.FORCE_RUNNING
        intent.force_attempts += 1
        intent.last_force_attempt_at = now
        try:
            results = connector.set_memory_budget_per_device(
                intent.target_budget_bytes,
                force=True,
            )
        except Exception as exc:
            intent.status = PendingShrinkStatus.FORCE_WARNING
            intent.error_message = str(exc)
            logger.warning(
                "[force_shrink:%s] force set_memory_budget_per_device failed: %s",
                intent.component_name, exc,
            )
            return False

        self._update_intent_from_results(intent, results)
        if self._shrink_reached_target(results, intent.target_budget_bytes):
            self._mark_shrink_done(intent)
            return True
        intent.status = PendingShrinkStatus.FORCE_WARNING
        errors = [
            str(getattr(r, "error", ""))
            for r in (results or {}).values()
            if str(getattr(r, "error", ""))
        ]
        intent.error_message = "; ".join(errors) or str(intent.last_observed_actual)
        return False

    def _snapshot_reached_shrink_target(
        self,
        snapshot: BudgetSnapshot,
        intent: PendingShrinkIntent,
    ) -> bool:
        actuals = snapshot.per_device_actual or {0: snapshot.actual_budget_bytes}
        fallback_actual = max((int(v) for v in actuals.values()), default=0)
        for device_id, target in intent.per_device_target.items():
            actual = int(actuals.get(device_id, fallback_actual))
            if actual > int(target) + _SHRINK_TARGET_TOLERANCE_BYTES:
                return False
        return True

    def _snapshot_exceeds_shrink_target(
        self,
        snapshot: BudgetSnapshot,
        intent: PendingShrinkIntent,
    ) -> bool:
        actuals = snapshot.per_device_actual or {0: snapshot.actual_budget_bytes}
        fallback_actual = max((int(v) for v in actuals.values()), default=0)
        for device_id, target in intent.per_device_target.items():
            actual = int(actuals.get(device_id, fallback_actual))
            if actual > int(target) + _SHRINK_TARGET_TOLERANCE_BYTES:
                return True
        return False

    def _mark_shrink_done(self, intent: PendingShrinkIntent) -> None:
        intent.status = PendingShrinkStatus.DONE
        self._pending_shrink_intents.pop(intent.component_name, None)

    def _shrink_reached_target(self, results: Dict[int, Any], target: int) -> bool:
        if not results:
            return True
        return all(
            self._device_reached_shrink_target(r, target)
            for r in results.values()
        )

    @staticmethod
    def _device_reached_shrink_target(result: Any, target: int) -> bool:
        """True only when a shrink actually released enough capacity.

        ``ResizeStatus.PARTIAL`` is data-safe, but it is not capacity-safe when
        actual_budget remains above the requested target. Allow a single 64 MiB
        chunk-boundary gap for C++'s documented Success no-op case; larger gaps
        must block the following expansion.
        """
        if result.status == ResizeStatus.FAILED:
            return False
        if result.status == ResizeStatus.PENDING:
            return False
        return int(result.actual_budget) <= int(target) + _SHRINK_TARGET_TOLERANCE_BYTES

    # ------------------------------------------------------------------ #
    # System-wide stats
    # ------------------------------------------------------------------ #
    def get_system_memory_stats(self) -> MemoryInfo:
        """Get aggregate memory stats for all components."""
        total_total = 0
        total_used = 0

        for handle in self._registry.list_components():
            try:
                snapshot = self._read_budget_snapshot(handle)
                stats = handle.connector.get_memory_stats()
                if snapshot is not None:
                    total_total += snapshot.actual_budget_bytes
                else:
                    total_total += stats.total_bytes
                total_used += stats.used_bytes
            except Exception:
                continue

        return MemoryInfo(
            total_bytes=total_total,
            used_bytes=total_used,
            prealloc_bytes=0,
        )
