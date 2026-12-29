"""Compose component-local transaction adapters behind one GMM boundary.

The global transaction executor operates on component ids, byte budgets, and
opaque strong terminals.  Different CMM mechanisms may implement those
operations differently (for example, scheduler journals or MOCI RPC), but
that mechanism choice belongs at this dispatch boundary rather than in GMM
policy.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from gmm.online.transaction import ComponentTransitionBinding, RuntimeTransactionAdapter


class CompositeRuntimeTransactionAdapterError(ValueError):
    pass


class CompositeRuntimeTransactionAdapter:
    """Route generic transaction operations to their owning CMM adapters.

    An adapter is registered with the exact component ids it owns.  Capture
    requests are grouped by adapter so each CMM still observes a coherent
    local cut.  The GMM-facing executor sees only the ordinary
    ``RuntimeTransactionAdapter`` protocol and therefore contains no
    component-kind dispatch.
    """

    def __init__(
        self,
        bindings: Sequence[tuple[Sequence[str], RuntimeTransactionAdapter]],
    ) -> None:
        rows = tuple(bindings)
        if not rows:
            raise CompositeRuntimeTransactionAdapterError(
                "at least one runtime adapter is required"
            )
        self._by_component: dict[str, RuntimeTransactionAdapter] = {}
        self._components_by_adapter: dict[int, tuple[str, ...]] = {}
        self._adapter_by_identity: dict[int, RuntimeTransactionAdapter] = {}
        grouped: dict[int, list[str]] = defaultdict(list)
        for raw_components, adapter in rows:
            components = tuple(sorted({str(value) for value in raw_components}))
            if not components or any(not value for value in components):
                raise CompositeRuntimeTransactionAdapterError(
                    "adapter component ids must be nonempty"
                )
            identity = id(adapter)
            prior = self._adapter_by_identity.get(identity)
            if prior is not None and prior is not adapter:
                raise CompositeRuntimeTransactionAdapterError(
                    "runtime adapter identity collision"
                )
            self._adapter_by_identity[identity] = adapter
            for component in components:
                if component in self._by_component:
                    raise CompositeRuntimeTransactionAdapterError(
                        f"component has multiple runtime adapters: {component}"
                    )
                self._by_component[component] = adapter
                grouped[identity].append(component)
        self._components_by_adapter = {
            identity: tuple(sorted(components))
            for identity, components in grouped.items()
        }

    @property
    def component_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_component))

    def _adapter(self, component_id: str) -> RuntimeTransactionAdapter:
        try:
            return self._by_component[str(component_id)]
        except KeyError as exc:
            raise CompositeRuntimeTransactionAdapterError(
                f"component has no runtime adapter: {component_id}"
            ) from exc

    def capture_transition_bindings(
        self, targets: Mapping[str, int]
    ) -> Mapping[str, ComponentTransitionBinding]:
        normalized = {
            str(component): int(target) for component, target in targets.items()
        }
        if set(normalized) != set(self._by_component):
            raise CompositeRuntimeTransactionAdapterError(
                "transition target and adapter component sets differ"
            )
        result: dict[str, ComponentTransitionBinding] = {}
        for identity, components in self._components_by_adapter.items():
            adapter = self._adapter_by_identity[identity]
            local_targets = {
                component: normalized[component] for component in components
            }
            local = adapter.capture_transition_bindings(local_targets)
            if set(local) != set(local_targets):
                raise CompositeRuntimeTransactionAdapterError(
                    "local adapter returned a different component set"
                )
            overlap = set(result).intersection(local)
            if overlap:
                raise CompositeRuntimeTransactionAdapterError(
                    "local transition bindings overlap"
                )
            result.update(local)
        return result

    def commit_budget(
        self,
        component_id: str,
        target: int,
        generation: int,
        decision_id: str,
    ) -> Mapping[str, Any]:
        return self._adapter(component_id).commit_budget(
            component_id, target, generation, decision_id
        )

    def wait_budget(
        self, component_id: str, command: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return self._adapter(component_id).wait_budget(component_id, command)

    def read_existing_command(
        self, component_id: str
    ) -> Mapping[str, Any] | None:
        return self._adapter(component_id).read_existing_command(component_id)

    def read_existing_terminal(
        self, component_id: str
    ) -> Mapping[str, Any] | None:
        return self._adapter(component_id).read_existing_terminal(component_id)

    def observe_transition_terminal(
        self,
        component_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
        started_at_monotonic_ns: int,
        finished_at_monotonic_ns: int,
    ) -> None:
        adapter = self._adapter(component_id)
        observer = getattr(adapter, "observe_transition_terminal", None)
        if not callable(observer):
            return
        observer(
            component_id,
            source_budget_bytes=int(source_budget_bytes),
            target_budget_bytes=int(target_budget_bytes),
            started_at_monotonic_ns=int(started_at_monotonic_ns),
            finished_at_monotonic_ns=int(finished_at_monotonic_ns),
        )
