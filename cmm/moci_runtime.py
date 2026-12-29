"""Durable MOCI action adapter for component-private quote providers.

The generic GMM transaction protocol needs an opaque transition binding and a
strong terminal for every component.  Shared-weight CMMs expose those through
MOCI rather than the KVCached scheduler journal.  This adapter closes that
mechanism gap without adding policy: it validates a provider target, persists
the command, waits for byte convergence, and feeds measured transition time
back to the owning CMM profile.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from cmm.transition_profile import BudgetTransitionObservation
from cmm.weight_runtime import SharedWeightCMMRuntime
from cmm.weight_profile_store import write_transition_profile
from gmm.cli.client import GMMClient
from gmm.online.transaction import EXACT, INFEASIBLE, ComponentTransitionBinding
from gmm.online.contracts import FEASIBLE
from orchestration.io import atomic_write_json, canonical_digest, load_json_object


class MOCIRuntimeAdapterError(RuntimeError):
    pass


ReadinessProbe = Callable[[int], bool]


class MOCIProviderRuntimeAdapter:
    """Implement the existing runtime transaction protocol over MOCI RPC."""

    def __init__(
        self,
        *,
        client: GMMClient,
        providers: Sequence[SharedWeightCMMRuntime],
        journal_directory: str | Path,
        readiness_probes: Mapping[str, ReadinessProbe] | None = None,
        terminal_timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 0.05,
        profile_state_directory: str | Path | None = None,
    ) -> None:
        rows = tuple(providers)
        self._providers = {
            provider.component_instance_id: provider for provider in rows
        }
        if not rows or len(rows) != len(self._providers):
            raise MOCIRuntimeAdapterError(
                "provider set must be nonempty and uniquely identified"
            )
        probes = dict(readiness_probes or {})
        if set(probes) - set(self._providers):
            raise MOCIRuntimeAdapterError("readiness probe names an unknown provider")
        if terminal_timeout_seconds <= 0.0 or poll_interval_seconds <= 0.0:
            raise MOCIRuntimeAdapterError("adapter timing controls must be positive")
        self._client = client
        self._journal = Path(journal_directory)
        self._profile_state = (
            None
            if profile_state_directory is None
            else Path(profile_state_directory)
        )
        self._probes = probes
        self._timeout = float(terminal_timeout_seconds)
        self._poll = float(poll_interval_seconds)

    @staticmethod
    def _file_stem(component_id: str) -> str:
        digest = hashlib.sha256(component_id.encode()).hexdigest()[:16]
        return f"component-{digest}"

    def _command_path(self, component_id: str) -> Path:
        return self._journal / f"{self._file_stem(component_id)}.command.json"

    def _terminal_path(self, component_id: str) -> Path:
        return self._journal / f"{self._file_stem(component_id)}.terminal.json"

    def _provider(self, component_id: str) -> SharedWeightCMMRuntime:
        try:
            return self._providers[component_id]
        except KeyError as exc:
            raise MOCIRuntimeAdapterError(
                f"unknown component provider: {component_id}"
            ) from exc

    def read_existing_command(self, component_id: str) -> Mapping[str, Any] | None:
        provider = self._provider(component_id)
        return load_json_object(self._command_path(component_id))

    def read_existing_terminal(self, component_id: str) -> Mapping[str, Any] | None:
        self._provider(component_id)
        return load_json_object(self._terminal_path(component_id))

    def _generation(self, component_id: str, source_budget: int) -> int:
        command = self.read_existing_command(component_id)
        terminal = self.read_existing_terminal(component_id)
        if command is None and terminal is None:
            return 0
        if not isinstance(command, Mapping) or not isinstance(terminal, Mapping):
            raise MOCIRuntimeAdapterError(
                f"component action journal is incomplete: {component_id}"
            )
        generation = int(terminal.get("applied_budget_generation", -1))
        if not (
            terminal.get("terminal_status") == "CONVERGED"
            and terminal.get("strong_terminal") is True
            and terminal.get("command_digest") == command.get("command_digest")
            and int(terminal.get("requested_total_bytes", -1)) == source_budget
            and generation >= 0
        ):
            raise MOCIRuntimeAdapterError(
                f"component action journal drifted from MOCI state: {component_id}"
            )
        return generation

    def capture_transition_bindings(
        self, targets: Mapping[str, int]
    ) -> Mapping[str, ComponentTransitionBinding]:
        normalized = {str(component): int(target) for component, target in targets.items()}
        if set(normalized) != set(self._providers):
            raise MOCIRuntimeAdapterError("target and provider component sets differ")
        # Reconcile a command whose RPC reply/terminal was lost before taking
        # a new physical cut. Never compare a new command with an old terminal
        # and permanently poison subsequent generations as journal drift.
        for component in sorted(self._providers):
            command = self.read_existing_command(component)
            terminal = self.read_existing_terminal(component)
            if isinstance(command, Mapping) and (
                not isinstance(terminal, Mapping)
                or terminal.get("command_digest") != command.get("command_digest")
                or terminal.get("strong_terminal") is not True
            ):
                self.wait_budget(component, command)
        observed_ns = time.monotonic_ns()
        observations = {
            component: self._providers[component].sample(
                observed_at_monotonic_ns=observed_ns
            )
            for component in sorted(self._providers)
        }
        cut_ns = time.monotonic_ns()
        result = {}
        for component in sorted(self._providers):
            source = int(observations[component].budget_bytes)
            target = normalized[component]
            provider = self._providers[component]
            domain = provider.get_budget_domain()
            if not domain.contains(target):
                feasibility = INFEASIBLE
                epoch = canonical_digest(
                    {"component": component, "source": source, "target": target}
                )
                certificate = None
            else:
                quote = provider.quote_targets((target,), cut_monotonic_ns=cut_ns)
                target_certificate = quote.certificate(target)
                feasibility = (
                    EXACT
                    if target_certificate.preview.feasibility == FEASIBLE
                    and target_certificate.service_quote.service_feasible
                    else INFEASIBLE
                )
                epoch = target_certificate.preview.physical_epoch
                certificate = (
                    canonical_digest(
                        {
                            "schema_version": "ame.opaque-moci-transition-binding.v1",
                            "component_id": component,
                            "source_budget_bytes": source,
                            "target_budget_bytes": target,
                            "physical_epoch": epoch,
                        }
                    )
                    if target < source and feasibility == EXACT
                    else None
                )
            result[component] = ComponentTransitionBinding(
                component_id=component,
                source_budget_bytes=source,
                target_budget_bytes=target,
                budget_generation=self._generation(component, source),
                physical_epoch=epoch,
                feasibility=feasibility,
                action_certificate=certificate,
            )
        return result

    def _submission_path(self, component_id: str) -> Path:
        return self._journal / f"{self._file_stem(component_id)}.submission.json"

    def _submit_command(self, component_id: str, command: Mapping[str, Any], *, retry_failed: bool = False) -> Mapping[str, Any]:
        query = getattr(self._client, "get_budget_operation", None)
        if not callable(query):
            response = self._client.set_memory_budget(component_id, int(command["requested_total_bytes"]))
        else:
            try:
                response = self._client.set_memory_budget(
                    component_id, int(command["requested_total_bytes"]),
                    operation_id=str(command["command_digest"]), retry_failed=retry_failed,
                )
            except (TimeoutError, ConnectionError):
                # The daemon may have completed the original operation. Query
                # that exact ID; a transport exception is not a rejection.
                response = query(component_id, str(command["command_digest"]))
                if response.get("operation_state") == "UNKNOWN":
                    raise MOCIRuntimeAdapterError(
                        f"budget operation outcome remains unknown: {component_id}"
                    )
        atomic_write_json(self._submission_path(component_id), {
            "command_digest": command["command_digest"], "response": dict(response),
        })
        return response

    @staticmethod
    def _validated_effect_receipt(component_id: str, target: int, response: Mapping[str, Any]) -> Mapping[str, Any] | None:
        if not response.get("effect_receipt_required", False):
            return None
        receipt = response.get("effect_receipt")
        if not isinstance(receipt, Mapping):
            raise MOCIRuntimeAdapterError(f"native effect receipt missing: {component_id}")
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        if not (
            receipt.get("schema_version") == "gmm.component-budget-effect-receipt.v1"
            and receipt.get("terminal_class") == "EFFECT_READY"
            and receipt.get("component_instance_id") == component_id
            and int(receipt.get("requested_total_bytes", -1)) == target
            and receipt.get("receipt_digest") == canonical_digest(body)
            and isinstance(receipt.get("opaque_effect_receipt_digest"), str)
            and len(receipt["opaque_effect_receipt_digest"]) == 64
        ):
            raise MOCIRuntimeAdapterError(f"invalid or unbound native effect receipt: {component_id}")
        return dict(receipt)

    def commit_budget(
        self,
        component_id: str,
        target: int,
        generation: int,
        decision_id: str,
    ) -> Mapping[str, Any]:
        provider = self._provider(component_id)
        source = provider.sample().budget_bytes
        body = {
            "schema_version": "ame.moci-budget-command.v1",
            "component_instance_id": component_id,
            "decision_id": str(decision_id),
            "budget_generation": int(generation),
            "source_total_bytes": int(source),
            "requested_total_bytes": int(target),
            "started_at_monotonic_ns": time.monotonic_ns(),
        }
        command = {**body, "command_digest": canonical_digest(body)}
        command_path = self._command_path(component_id)
        previous_command = load_json_object(command_path)
        atomic_write_json(command_path, command)
        response = self._submit_command(component_id, command)
        if not bool(response.get("success", False)):
            # The daemon has definitively rejected the budget mutation.  Its
            # current budget remains the source generation, so this command is
            # not an uncertain in-flight write and must not poison every later
            # tick as an incomplete journal generation.
            # ``command.json`` is the durable half of the last converged
            # command/terminal pair.  A speculative command overwrites it
            # before the RPC so a crash can be detected.  If the daemon
            # definitively rejects that RPC, restore the previous command;
            # merely unlinking the new one would leave the previous terminal
            # orphaned and make every later generation look incomplete.
            if isinstance(previous_command, Mapping):
                atomic_write_json(command_path, dict(previous_command))
            else:
                command_path.unlink(missing_ok=True)
            raise MOCIRuntimeAdapterError(
                f"component budget commit was rejected: {component_id}; "
                f"response={response}"
            )
        # ``converged`` is only a synchronous fast-path observation.  MOCI
        # components are allowed to accept a command and finish an asynchronous
        # residency transition later; ``wait_budget`` is the single authority
        # for byte convergence plus the component-owned readiness terminal.
        return command

    def wait_budget(
        self, component_id: str, command: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        self._provider(component_id)
        target = int(command["requested_total_bytes"])
        generation = int(command["budget_generation"])
        deadline = time.monotonic() + self._timeout
        last: Mapping[str, Any] | None = None
        retries = 0
        query = getattr(self._client, "get_budget_operation", None)
        saved = load_json_object(self._submission_path(component_id)) or {}
        response = saved.get("response", {}) if saved.get("command_digest") == command["command_digest"] else {}
        while time.monotonic() < deadline:
            if callable(query):
                response = query(component_id, str(command["command_digest"]))
                if response.get("operation_id") != command["command_digest"]:
                    raise MOCIRuntimeAdapterError(f"budget operation ID mismatch: {component_id}")
                state = response.get("operation_state")
                if state == "FAILED" and retries < 3:
                    retries += 1
                    response = self._submit_command(component_id, command, retry_failed=True)
                    state = response.get("operation_state")
                if state == "FAILED" and retries >= 3:
                    raise MOCIRuntimeAdapterError(
                        f"budget operation failed after {retries} retries: {component_id}; response={response}"
                    )
                if state not in {"CONVERGED", "PENDING"}:
                    last = response
                    time.sleep(self._poll)
                    continue
                if response.get("component") != component_id or int(response.get("budget_bytes", -1)) != target:
                    raise MOCIRuntimeAdapterError(f"budget operation target mismatch: {component_id}")
            receipt = self._validated_effect_receipt(component_id, target, response)
            stats = self._client.get_memory_stats(component_id)
            last = stats
            desired = int(
                stats.get(
                    "allocation_desired_budget_bytes",
                    stats.get("desired_budget_bytes", stats.get("total_bytes", -1)),
                )
            )
            actual = int(
                stats.get(
                    "allocation_actual_budget_bytes",
                    stats.get("actual_budget_bytes", desired),
                )
            )
            used = int(stats.get("used_bytes", 0))
            prealloc = int(stats.get("prealloc_bytes", 0))
            ready = self._probes.get(component_id, lambda _target: True)(target)
            if desired == target and actual == target and used + prealloc <= target and ready:
                finished_ns = time.monotonic_ns()
                physical = {
                    "desired_total_bytes": target,
                    "applied_total_bytes": target,
                    "in_shrink": False,
                    "target_total_bytes": None,
                    "used_bytes": used,
                    "prealloc_bytes": prealloc,
                    "mapped_resident_bytes": actual,
                }
                body = {
                    "schema_version": "ame.moci-budget-terminal.v1",
                    "terminal_status": "CONVERGED",
                    "strong_terminal": True,
                    "command_digest": command["command_digest"],
                    "requested_total_bytes": target,
                    "applied_budget_generation": generation,
                    "physical_state": physical,
                    "finished_at_monotonic_ns": finished_ns,
                    "terminal_class": "EFFECT_READY" if receipt is not None else "CAPACITY_CONVERGED",
                    "component_effect_receipt": receipt,
                    "operation_id": command["command_digest"] if callable(query) else None,
                }
                terminal = {**body, "terminal_digest": canonical_digest(body)}
                atomic_write_json(self._terminal_path(component_id), terminal)
                return terminal
            time.sleep(self._poll)
        raise TimeoutError(
            f"MOCI component strong terminal timed out: {component_id}; last={last}"
        )

    def observe_transition_terminal(
        self,
        component_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
        started_at_monotonic_ns: int,
        finished_at_monotonic_ns: int,
    ) -> None:
        """Feed generic transaction timing back to the component-local model."""

        provider = self._provider(component_id)
        observation = BudgetTransitionObservation(
            source_budget_bytes=int(source_budget_bytes),
            target_budget_bytes=int(target_budget_bytes),
            elapsed_seconds=max(
                0.0,
                (
                    int(finished_at_monotonic_ns)
                    - int(started_at_monotonic_ns)
                )
                / 1_000_000_000,
            ),
            finished_monotonic_ns=int(finished_at_monotonic_ns),
        )
        provider.observe_transition(observation)
        if self._profile_state is not None:
            write_transition_profile(
                self._profile_state,
                component_instance_id=component_id,
                budget_domain=provider.get_budget_domain(),
                observations=provider.transition_observations,
            )
