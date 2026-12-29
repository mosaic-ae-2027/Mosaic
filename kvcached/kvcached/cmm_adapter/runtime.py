"""Runtime adapter between KVCached journals and the generic GMM protocol."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Tuple

from cmm.action import (
    NO_OBSERVED_SERVICE_DEMAND,
    SERVICE_BREAKPOINT_CROSSED,
    SERVICE_BREAKPOINT_NOT_CROSSED,
    ComponentActionProgressCertificate,
)
from cmm.transition_profile import BudgetTransitionObservation
from gmm.online.transaction import ComponentTransitionBinding
from gmm.online.transaction import EXACT
from kvcached.cmm_adapter.transition import bind_kvcached_transitions
from kvcached.integration.sglang.ame_budget_terminal import (
    commit_budget_command,
    commit_reclaim_intent,
    read_budget_command,
    read_budget_terminal,
)
from kvcached.integration.sglang.ame_cmm_state_stamp import (
    commit_cmm_state_request,
    wait_cmm_state_terminal,
)


class KVCachedRuntimeAdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class KVCachedComponentBinding:
    component_id: str
    ipc_name: str

    def __post_init__(self) -> None:
        if not self.component_id.strip() or not self.ipc_name.strip():
            raise KVCachedRuntimeAdapterError(
                "component id and IPC name must be nonempty"
            )


class KVCachedRuntimeAdapter:
    """Issue commands and close native state at the CMM/GMM boundary.

    State capture happens only during action binding/revalidation.  Candidate
    evaluation remains in the asynchronous quote sidecar and this adapter
    never runs in the SGLang scheduler process.
    """

    def __init__(
        self,
        bindings: Tuple[KVCachedComponentBinding, ...],
        *,
        semantic_epoch: int | Callable[[], int],
        terminal_timeout_s: float = 30.0,
        capture_timeout_s: float = 30.0,
        capture_id_prefix: str,
        transition_observers: Mapping[
            str, Callable[[BudgetTransitionObservation], None]
        ] | None = None,
        transition_progress_probes: Mapping[
            str, Callable[[], Mapping[str, Any]]
        ] | None = None,
    ) -> None:
        self._bindings = {binding.component_id: binding for binding in bindings}
        if not bindings or len(self._bindings) != len(bindings):
            raise KVCachedRuntimeAdapterError(
                "component bindings must be nonempty and unique"
            )
        if not callable(semantic_epoch) and (
            isinstance(semantic_epoch, bool) or semantic_epoch < 0
        ):
            raise KVCachedRuntimeAdapterError("semantic epoch is invalid")
        if min(terminal_timeout_s, capture_timeout_s) <= 0:
            raise KVCachedRuntimeAdapterError("adapter timeouts must be positive")
        if not capture_id_prefix.strip():
            raise KVCachedRuntimeAdapterError("capture prefix must be nonempty")
        self._semantic_epoch = semantic_epoch
        self.terminal_timeout_s = float(terminal_timeout_s)
        self.capture_timeout_s = float(capture_timeout_s)
        self.capture_id_prefix = capture_id_prefix
        self._capture_index = 0
        self._transition_observers = dict(transition_observers or {})
        if set(self._transition_observers) - set(self._bindings):
            raise KVCachedRuntimeAdapterError(
                "transition observer names an unknown component"
            )
        self._transition_progress_probes = dict(
            transition_progress_probes or {}
        )
        if set(self._transition_progress_probes) - set(self._bindings):
            raise KVCachedRuntimeAdapterError(
                "transition progress probe names an unknown component"
            )
        self._transition_progress_anchors: dict[str, Mapping[str, Any]] = {}

    @property
    def semantic_epoch(self) -> int:
        raw = self._semantic_epoch() if callable(self._semantic_epoch) else self._semantic_epoch
        if isinstance(raw, bool) or int(raw) < 0:
            raise KVCachedRuntimeAdapterError("semantic epoch reader returned invalid data")
        return int(raw)

    @semantic_epoch.setter
    def semantic_epoch(self, value: int) -> None:
        """Rebind commands after action-grade capture revalidation.

        State capture can overlap a newer semantic journal cut. The global
        controller reauthorizes the same byte move against that cut before it
        commits; subsequent component commands must carry the newly
        authorized epoch.
        """

        if isinstance(value, bool) or int(value) < 0:
            raise KVCachedRuntimeAdapterError("semantic epoch is invalid")
        self._semantic_epoch = int(value)

    def _binding(self, component_id: str) -> KVCachedComponentBinding:
        try:
            return self._bindings[component_id]
        except KeyError as exc:
            raise KVCachedRuntimeAdapterError(
                f"unknown component id: {component_id}"
            ) from exc

    def commit_budget(
        self,
        component_id: str,
        target_budget_bytes: int,
        budget_generation: int,
        decision_id: str,
    ) -> Mapping[str, Any]:
        binding = self._binding(component_id)
        probe = self._transition_progress_probes.get(component_id)
        anchor = None if probe is None else dict(probe())
        command = commit_budget_command(
            binding.ipc_name,
            component_instance_id=component_id,
            decision_id=decision_id,
            semantic_epoch=self.semantic_epoch,
            budget_generation=budget_generation,
            requested_total_bytes=target_budget_bytes,
        ).to_mapping()
        if anchor is not None:
            self._transition_progress_anchors[component_id] = anchor
        return command

    def stage_reclaim_intents(
        self,
        *,
        source_budgets: Mapping[str, int],
        target_budgets: Mapping[str, int],
        decision_id: str,
        lease_seconds: float = 45.0,
    ) -> tuple[Mapping[str, Any], ...]:
        """Ask donors to drain admission before any byte is transferred."""

        source = {str(key): int(value) for key, value in source_budgets.items()}
        target = {str(key): int(value) for key, value in target_budgets.items()}
        if set(source) != set(self._bindings) or set(target) != set(source):
            raise KVCachedRuntimeAdapterError(
                "reclaim-intent budget domain differs"
            )
        rows = []
        for component_id, binding in self._bindings.items():
            donor_target = (
                target[component_id]
                if target[component_id] < source[component_id]
                else None
            )
            rows.append(
                commit_reclaim_intent(
                    binding.ipc_name,
                    component_instance_id=component_id,
                    decision_id=decision_id,
                    semantic_epoch=self.semantic_epoch,
                    target_budget_bytes=donor_target,
                    lease_seconds=lease_seconds,
                )
            )
        return tuple(rows)

    def clear_reclaim_intents(self, *, decision_id: str) -> None:
        for component_id, binding in self._bindings.items():
            commit_reclaim_intent(
                binding.ipc_name,
                component_instance_id=component_id,
                decision_id=decision_id,
                semantic_epoch=self.semantic_epoch,
                target_budget_bytes=None,
            )

    def wait_budget(
        self, component_id: str, command: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        binding = self._binding(component_id)
        digest = str(command.get("command_digest") or "")
        if not digest:
            raise KVCachedRuntimeAdapterError("budget command has no digest")
        deadline = time.monotonic() + self.terminal_timeout_s
        last = None
        while time.monotonic() < deadline:
            current = read_budget_terminal(binding.ipc_name)
            if current is not None and current.get("command_digest") == digest:
                last = current
                if current.get("terminal_status") == "FAILED" or (
                    current.get("terminal_status") == "CONVERGED"
                    and current.get("strong_terminal") is True
                ):
                    if current.get("terminal_status") == "CONVERGED":
                        commit_reclaim_intent(
                            binding.ipc_name,
                            component_instance_id=component_id,
                            decision_id=(
                                f"{command.get('decision_id', 'budget')}:"
                                "reclaim-converged"
                            ),
                            semantic_epoch=self.semantic_epoch,
                            target_budget_bytes=None,
                        )
                    return current
            time.sleep(0.05)
        raise TimeoutError(
            f"component strong budget terminal timed out: {component_id}; last={last}"
        )

    def read_existing_command(self, component_id: str) -> Mapping[str, Any] | None:
        command = read_budget_command(self._binding(component_id).ipc_name)
        return None if command is None else command.to_mapping()

    def read_existing_terminal(self, component_id: str) -> Mapping[str, Any] | None:
        return read_budget_terminal(self._binding(component_id).ipc_name)

    def observe_transition_terminal(
        self,
        component_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
        started_at_monotonic_ns: int,
        finished_at_monotonic_ns: int,
    ) -> None:
        observer = self._transition_observers.get(str(component_id))
        if observer is None:
            return
        elapsed = max(
            0.0,
            (
                int(finished_at_monotonic_ns)
                - int(started_at_monotonic_ns)
            )
            / 1_000_000_000,
        )
        stall_fraction = None
        anchor = self._transition_progress_anchors.pop(
            str(component_id), None
        )
        probe = self._transition_progress_probes.get(str(component_id))
        if anchor is not None and probe is not None:
            current = probe()
            rate = anchor.get("expected_rate")
            completed = int(current.get("completion_count", 0)) - int(
                anchor.get("completion_count", 0)
            )
            if (
                elapsed > 0.0
                and rate is not None
                and float(rate) > 0.0
                and int(anchor.get("outstanding_work", 0)) > 0
                and int(current.get("outstanding_work", 0)) > 0
                and completed >= 0
            ):
                stall_fraction = min(
                    1.0,
                    max(
                        0.0,
                        1.0
                        - float(completed)
                        / max(float(rate) * elapsed, 1e-12),
                    ),
                )
        observer(
            BudgetTransitionObservation(
                source_budget_bytes=int(source_budget_bytes),
                target_budget_bytes=int(target_budget_bytes),
                elapsed_seconds=elapsed,
                finished_monotonic_ns=int(finished_at_monotonic_ns),
                shared_execution_stall_fraction=stall_fraction,
            )
        )

    def capture_state(self, targets: Mapping[str, int]) -> Mapping[str, Mapping[str, Any]]:
        """Capture target-specific native state for private adapter work only."""

        normalized = {str(component): int(target) for component, target in targets.items()}
        if set(normalized) != set(self._bindings):
            raise KVCachedRuntimeAdapterError("capture target domain differs")
        self._capture_index += 1
        capture_id = f"{self.capture_id_prefix}:capture:{self._capture_index}"
        for component_id, binding in self._bindings.items():
            commit_cmm_state_request(
                binding.ipc_name,
                capture_id=capture_id,
                component_instance_id=component_id,
                candidate_target_budget_bytes=(normalized[component_id],),
            )
        states = {}
        for component_id, binding in self._bindings.items():
            terminal = wait_cmm_state_terminal(
                binding.ipc_name,
                capture_id=capture_id,
                component_instance_id=component_id,
                timeout_s=self.capture_timeout_s,
                candidate_target_budget_bytes=(normalized[component_id],),
            )
            stamp = terminal.get("state_stamp")
            if terminal.get("status") != "OBSERVED" or not isinstance(stamp, Mapping):
                raise KVCachedRuntimeAdapterError(
                    f"component state capture failed: {component_id}"
                )
            states[component_id] = stamp
        return states

    def capture_transition_bindings(
        self, targets: Mapping[str, int]
    ) -> Mapping[str, ComponentTransitionBinding]:
        """Revalidate receivers cheaply and request exact stamps for donors.

        Receiver residency is not consumed by the donor-first protocol.  Its
        strongly converged budget journal is therefore a complete binding,
        while a donor still requires a fresh scheduler-owned reclaim proof.
        This keeps non-donor engines off the expensive radix traversal path.
        """

        normalized = {str(component): int(target) for component, target in targets.items()}
        if set(normalized) != set(self._bindings):
            raise KVCachedRuntimeAdapterError("capture target domain differs")
        result: dict[str, ComponentTransitionBinding] = {}
        donor_targets: dict[str, int] = {}
        for component_id, target in normalized.items():
            terminal = self.read_existing_terminal(component_id)
            if not isinstance(terminal, Mapping) or not (
                terminal.get("terminal_status") == "CONVERGED"
                and terminal.get("strong_terminal") is True
            ):
                raise KVCachedRuntimeAdapterError(
                    f"component budget journal is not converged: {component_id}"
                )
            source = int(terminal.get("requested_total_bytes", -1))
            generation = int(terminal.get("applied_budget_generation", -1))
            if source <= 0 or generation < 0:
                raise KVCachedRuntimeAdapterError(
                    f"component budget journal is malformed: {component_id}"
                )
            if target < source:
                donor_targets[component_id] = target
                continue
            epoch = str(
                terminal.get("terminal_digest")
                or terminal.get("command_digest")
                or f"budget-generation:{generation}"
            )
            result[component_id] = ComponentTransitionBinding(
                component_id=component_id,
                source_budget_bytes=source,
                target_budget_bytes=target,
                budget_generation=generation,
                physical_epoch=epoch,
                feasibility=EXACT,
            )
        if donor_targets:
            # ``capture_state`` requires a complete target domain because one
            # capture id is a coherent multi-component request.  Issue donor
            # requests directly so receivers never enter the scheduler hook.
            self._capture_index += 1
            capture_id = f"{self.capture_id_prefix}:donor:{self._capture_index}"
            donor_states = {}
            for component_id, target in donor_targets.items():
                binding = self._binding(component_id)
                commit_cmm_state_request(
                    binding.ipc_name,
                    capture_id=capture_id,
                    component_instance_id=component_id,
                    candidate_target_budget_bytes=(target,),
                )
            for component_id, target in donor_targets.items():
                binding = self._binding(component_id)
                terminal = wait_cmm_state_terminal(
                    binding.ipc_name,
                    capture_id=capture_id,
                    component_instance_id=component_id,
                    timeout_s=self.capture_timeout_s,
                    candidate_target_budget_bytes=(target,),
                )
                stamp = terminal.get("state_stamp")
                if terminal.get("status") != "OBSERVED" or not isinstance(
                    stamp, Mapping
                ):
                    raise KVCachedRuntimeAdapterError(
                        f"donor state capture failed: {component_id}"
                    )
                donor_states[component_id] = stamp
            result.update(bind_kvcached_transitions(donor_states, donor_targets))
        return result

    def certify_action_progress(
        self,
        *,
        source_budgets: Mapping[str, int],
        target_budgets: Mapping[str, int],
        state_stamps: Mapping[str, Mapping[str, Any]],
    ) -> tuple[ComponentActionProgressCertificate, ...]:
        """Lower receiver-local relief state into an opaque action certificate.

        The adapter may inspect its native admission frontier, but callers see
        only whether the proposed growth reaches a material service step.
        Donors are absent from the result because exact reclaim bindings are
        already their authority.
        """

        source = {str(key): int(value) for key, value in source_budgets.items()}
        target = {str(key): int(value) for key, value in target_budgets.items()}
        if set(source) != set(self._bindings) or set(target) != set(source):
            raise KVCachedRuntimeAdapterError(
                "action-progress budget domain differs"
            )
        if set(state_stamps) != set(source):
            raise KVCachedRuntimeAdapterError(
                "action-progress state domain differs"
            )
        certificates = []
        for component_id in sorted(source):
            if target[component_id] <= source[component_id]:
                continue
            stamp = state_stamps[component_id]
            physical = stamp.get("physical_state")
            if not isinstance(physical, Mapping):
                raise KVCachedRuntimeAdapterError(
                    f"component action state is malformed: {component_id}"
                )
            budget = physical.get("budget") or {}
            if int(budget.get("actual_bytes", -1)) != source[component_id]:
                raise KVCachedRuntimeAdapterError(
                    f"component action state is stale: {component_id}"
                )
            progress = physical.get("service_progress") or {}
            relief = progress.get("admission_relief_frontier") or {}
            waiting_demand = bool(
                int(progress.get("pending_work_count", 0) or 0) > 0
                or int(relief.get("live_paused_root_count", 0) or 0) > 0
            )
            waiting_count = max(
                int(progress.get("pending_work_count", 0) or 0),
                int(relief.get("live_paused_root_count", 0) or 0),
            )
            points = tuple(
                row
                for row in (relief.get("points", ()) or ())
                if isinstance(row, Mapping)
                and int(row.get("target_budget_bytes", -1))
                > source[component_id]
                and int(row.get("additional_admissible_root_count", 0) or 0)
                > 0
            )
            crossed_gain = 0
            for row in points:
                if not isinstance(row, Mapping):
                    continue
                if (
                    int(row.get("target_budget_bytes", -1))
                    <= target[component_id]
                    and int(row.get("additional_admissible_root_count", 0) or 0)
                    > 0
                ):
                    crossed_gain = max(
                        crossed_gain,
                        int(
                            row.get("additional_admissible_root_count", 0)
                            or 0
                        ),
                    )
            crossed = crossed_gain > 0
            next_target = min(
                (
                    int(row["target_budget_bytes"])
                    for row in points
                    if int(row["target_budget_bytes"]) > target[component_id]
                ),
                default=None,
            )
            if not waiting_demand:
                breakpoint_progress = None
            elif crossed:
                breakpoint_progress = 1.0
            elif next_target is None:
                breakpoint_progress = None
            else:
                distance = next_target - source[component_id]
                breakpoint_progress = min(
                    1.0,
                    max(
                        0.0,
                        (target[component_id] - source[component_id])
                        / float(distance),
                    ),
                )
            status = (
                SERVICE_BREAKPOINT_CROSSED
                if crossed
                else SERVICE_BREAKPOINT_NOT_CROSSED
                if waiting_demand
                else NO_OBSERVED_SERVICE_DEMAND
            )
            minimum = max(
                0, int(progress.get("minimum_service_budget_bytes", 0) or 0)
            )
            certificates.append(
                ComponentActionProgressCertificate(
                    component_instance_id=component_id,
                    source_budget_bytes=source[component_id],
                    target_budget_bytes=target[component_id],
                    status=status,
                    service_feasible=(
                        str(progress.get("status") or "") != "PROGRESS_BLOCKED"
                        or target[component_id] >= minimum
                    ),
                    semantic_epoch=self.semantic_epoch,
                    physical_epoch=str(
                        stamp.get("physical_state_digest")
                        or physical.get("physical_state_digest")
                        or ""
                    ),
                    next_service_breakpoint_progress_fraction=(
                        breakpoint_progress
                    ),
                    relieved_waiting_fraction_lower=(
                        0.0
                        if waiting_count <= 0
                        else min(1.0, crossed_gain / float(waiting_count))
                    ),
                )
            )
        return tuple(certificates)
