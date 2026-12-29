from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ContinuationLease:
    root_id: str
    application_id: str
    component_id: str
    backend_session_id: str | None
    application_role: str | None = None
    parent_application_id: str | None = None


@dataclass(frozen=True)
class LeaseReleaseDecision:
    root_id: str
    application_id: str
    component_id: str | None
    backend_session_id: str | None
    scope_release: str
    protected_application_ids: tuple[str, ...]
    protected_root_ids: tuple[str, ...]
    cross_root_protection: bool
    component_retirement_authorized: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["protected_application_ids"] = list(
            self.protected_application_ids
        )
        payload["protected_root_ids"] = list(self.protected_root_ids)
        return payload


@dataclass
class ContinuationLeaseCoordinator:
    """Process-global lease aggregate shared by concurrently running roots.

    Scope release and component retirement are distinct: a terminal child can
    close its own CMM session immediately, while component retirement remains
    forbidden until no continuation in any root leases that component.
    """

    _active: dict[tuple[str, str], ContinuationLease] = field(
        default_factory=dict, init=False
    )
    _terminal: set[tuple[str, str]] = field(default_factory=set, init=False)
    _materialized_request_counts: dict[tuple[str, str], int] = field(
        default_factory=dict, init=False
    )
    _inflight_request_counts: dict[tuple[str, str], int] = field(
        default_factory=dict, init=False
    )
    _last_completed_context_tokens: dict[tuple[str, str], int] = field(
        default_factory=dict, init=False
    )
    # A completed assistant turn that emitted a tool call has a materialized
    # language-level continuation: after the tool returns, this same agent
    # session must resume.  This is an observed control-flow fact, not a
    # transition probability or a future trace suffix.
    _must_resume_after_tool: set[tuple[str, str]] = field(
        default_factory=set, init=False
    )
    # A terminal child establishes a realized program-order return edge to
    # its parent. The private identity join lives only for the root lifetime;
    # AMS later exposes de-identified component-pair root mass.
    _returned_sources_by_parent: dict[tuple[str, str], set[str]] = field(
        default_factory=dict, init=False
    )
    _semantic_generation: int = field(default=0, init=False)
    _generation_listener: Callable[[int], None] | None = field(
        default=None, init=False, repr=False
    )
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )

    def _advance_generation(self) -> None:
        self._semantic_generation += 1
        if self._generation_listener is not None:
            self._generation_listener(self._semantic_generation)

    def set_generation_listener(
        self, listener: Callable[[int], None] | None
    ) -> None:
        """Install the constant-time semantic-generation beacon writer.

        The callback must be constant-time and must not consult a controller or
        CMM.  It runs under the coordinator lock so the published generation
        changes in the same critical section as the semantic state.
        """

        with self._lock:
            if (
                listener is not None
                and self._generation_listener is not None
                and self._generation_listener is not listener
            ):
                raise RuntimeError("semantic generation listener is already installed")
            self._generation_listener = listener
            if listener is not None:
                listener(self._semantic_generation)

    def reserve(
        self,
        *,
        root_id: str,
        application_id: str,
        component_id: str,
        application_role: str | None = None,
        parent_application_id: str | None = None,
    ) -> ContinuationLease:
        key = (root_id, application_id)
        lease = ContinuationLease(
            root_id=root_id,
            application_id=application_id,
            component_id=component_id,
            backend_session_id=None,
            application_role=application_role,
            parent_application_id=parent_application_id,
        )
        with self._lock:
            if key in self._terminal:
                raise RuntimeError(
                    f"cannot bind terminal continuation: root={root_id} "
                    f"application={application_id}"
                )
            existing = self._active.get(key)
            if existing and existing.component_id != component_id:
                raise RuntimeError(
                    f"continuation lease changed identity: old={existing} new={lease}"
                )
            if existing:
                if (
                    existing.application_role is not None
                    and application_role not in (None, existing.application_role)
                ):
                    raise RuntimeError(
                        "continuation lease changed role: "
                        f"old={existing.application_role} new={application_role}"
                    )
                if (
                    existing.parent_application_id is not None
                    and parent_application_id
                    not in (None, existing.parent_application_id)
                ):
                    raise RuntimeError(
                        "continuation lease changed parent: "
                        f"old={existing.parent_application_id} "
                        f"new={parent_application_id}"
                    )
                if (
                    existing.application_role is None
                    and application_role is not None
                ) or (
                    existing.parent_application_id is None
                    and parent_application_id is not None
                ):
                    existing = ContinuationLease(
                        root_id=existing.root_id,
                        application_id=existing.application_id,
                        component_id=existing.component_id,
                        backend_session_id=existing.backend_session_id,
                        application_role=(
                            existing.application_role or application_role
                        ),
                        parent_application_id=(
                            existing.parent_application_id
                            or parent_application_id
                        ),
                    )
                    self._active[key] = existing
                    self._advance_generation()
                return existing
            self._active[key] = lease
            self._materialized_request_counts.setdefault(key, 0)
            self._inflight_request_counts.setdefault(key, 0)
            self._last_completed_context_tokens.setdefault(key, 0)
            self._advance_generation()
            return lease

    def materialize_request(
        self,
        *,
        root_id: str,
        application_id: str,
        component_id: str,
        application_role: str | None,
        parent_application_id: str | None,
    ) -> tuple[ContinuationLease, int]:
        """Record one online-visible request prefix before CMM dispatch."""

        with self._lock:
            lease = self.reserve(
                root_id=root_id,
                application_id=application_id,
                component_id=component_id,
                application_role=application_role,
                parent_application_id=parent_application_id,
            )
            key = (root_id, application_id)
            count = self._materialized_request_counts.get(key, 0) + 1
            self._materialized_request_counts[key] = count
            # The promised resume is now materialized as the arriving request.
            self._must_resume_after_tool.discard(key)
            self._inflight_request_counts[key] = (
                self._inflight_request_counts.get(key, 0) + 1
            )
            self._advance_generation()
            return lease, count

    def complete_request(
        self,
        *,
        root_id: str,
        application_id: str,
        completed_context_tokens: int | None = None,
    ) -> int:
        """Retire one request and materialize its reusable continuation size.

        ``completed_context_tokens`` is the realized prompt plus completion
        length reported by the inference backend.  It describes state that
        already exists at this program cut; it is not a prediction or a
        requested generation bound.
        """

        key = (root_id, application_id)
        with self._lock:
            count = self._inflight_request_counts.get(key, 0)
            if key not in self._active or count <= 0:
                raise RuntimeError(
                    "cannot complete a request without an active materialization: "
                    f"root={root_id} application={application_id}"
                )
            if completed_context_tokens is not None:
                if (
                    not isinstance(completed_context_tokens, int)
                    or isinstance(completed_context_tokens, bool)
                    or completed_context_tokens < 0
                ):
                    raise ValueError(
                        "completed_context_tokens must be a nonnegative integer"
                    )
                self._last_completed_context_tokens[key] = (
                    completed_context_tokens
                )
            remaining = count - 1
            self._inflight_request_counts[key] = remaining
            # A concurrent parent may observe the child's terminal tool result
            # while the proxy is still finishing that child's final backend
            # response.  ``release_after_close`` marks such a lease terminal
            # but deliberately keeps its materialization until this drain.
            # Removing it here preserves the request-completion invariant and
            # publishes one final snapshot with no stale continuation.
            if remaining == 0 and key in self._terminal:
                self._active.pop(key, None)
                self._materialized_request_counts.pop(key, None)
                self._inflight_request_counts.pop(key, None)
                self._last_completed_context_tokens.pop(key, None)
                self._must_resume_after_tool.discard(key)
            self._advance_generation()
            return remaining

    def set_next_request_obligation(
        self,
        *,
        root_id: str,
        application_id: str,
        must_resume_after_tool: bool,
    ) -> None:
        """Publish an observed local continuation obligation.

        A tool call in the completed assistant message means the agent loop
        has not reached a terminal state and will resume the same backend
        session after executing that tool.  The obligation expires at the
        next request materialization or explicit continuation close.
        """

        key = (root_id, application_id)
        with self._lock:
            if key not in self._active:
                return
            before = key in self._must_resume_after_tool
            if must_resume_after_tool:
                self._must_resume_after_tool.add(key)
            else:
                self._must_resume_after_tool.discard(key)
            if before != must_resume_after_tool:
                self._advance_generation()

    def bind(
        self,
        *,
        root_id: str,
        application_id: str,
        component_id: str,
        backend_session_id: str,
    ) -> ContinuationLease:
        """Confirm the CMM identity for a previously reserved continuation."""

        self.reserve(
            root_id=root_id,
            application_id=application_id,
            component_id=component_id,
        )
        key = (root_id, application_id)
        with self._lock:
            existing = self._active[key]
            if existing.backend_session_id not in (None, backend_session_id):
                raise RuntimeError(
                    "continuation lease changed backend session: "
                    f"old={existing.backend_session_id} new={backend_session_id}"
                )
            confirmed = ContinuationLease(
                root_id=root_id,
                application_id=application_id,
                component_id=component_id,
                backend_session_id=backend_session_id,
                application_role=existing.application_role,
                parent_application_id=existing.parent_application_id,
            )
            if confirmed != existing:
                self._active[key] = confirmed
                self._advance_generation()
            return confirmed

    def release_after_close(
        self, *, root_id: str, application_id: str
    ) -> LeaseReleaseDecision:
        """Commit a semantic release only after the CMM close is acknowledged."""

        key = (root_id, application_id)
        with self._lock:
            inflight = self._inflight_request_counts.get(key, 0)
            if inflight > 0:
                lease = self._active.get(key)
                newly_terminal = key not in self._terminal
                self._terminal.add(key)
                if newly_terminal:
                    self._advance_generation()
                if lease is None:
                    raise RuntimeError(
                        "inflight terminal continuation has no active lease"
                    )
                if lease.parent_application_id is not None:
                    self._returned_sources_by_parent.setdefault(
                        (root_id, lease.parent_application_id), set()
                    ).add(lease.component_id)
                protected_leases = tuple(
                    sorted(
                        (active.root_id, active.application_id)
                        for active in self._active.values()
                        if active.component_id == lease.component_id
                    )
                )
                return LeaseReleaseDecision(
                    root_id=root_id,
                    application_id=application_id,
                    component_id=lease.component_id,
                    backend_session_id=lease.backend_session_id,
                    scope_release="CMM_SESSION_CLOSED_INFLIGHT_DRAINING",
                    protected_application_ids=tuple(
                        item[1] for item in protected_leases
                    ),
                    protected_root_ids=tuple(
                        sorted({item[0] for item in protected_leases})
                    ),
                    cross_root_protection=any(
                        item[0] != root_id for item in protected_leases
                    ),
                    component_retirement_authorized=False,
                    reason=(
                        "terminal scope remains semantically live until its "
                        "already-materialized request drains"
                    ),
                )
            lease = self._active.pop(key, None)
            self._materialized_request_counts.pop(key, None)
            self._inflight_request_counts.pop(key, None)
            self._last_completed_context_tokens.pop(key, None)
            self._must_resume_after_tool.discard(key)
            newly_terminal = key not in self._terminal
            self._terminal.add(key)
            if lease is not None or newly_terminal:
                self._advance_generation()
            if lease is None:
                return LeaseReleaseDecision(
                    root_id=root_id,
                    application_id=application_id,
                    component_id=None,
                    backend_session_id=None,
                    scope_release="NO_RESOURCE_LEASE",
                    protected_application_ids=(),
                    protected_root_ids=(),
                    cross_root_protection=False,
                    component_retirement_authorized=False,
                    reason="terminal continuation had no bound GPU resource lease",
                )
            if lease.parent_application_id is not None:
                self._returned_sources_by_parent.setdefault(
                    (root_id, lease.parent_application_id), set()
                ).add(lease.component_id)
            protected_leases = tuple(
                sorted(
                    (
                        active.root_id,
                        active.application_id,
                    )
                    for active in self._active.values()
                    if active.component_id == lease.component_id
                )
            )
            protected = tuple(item[1] for item in protected_leases)
            protected_roots = tuple(sorted({item[0] for item in protected_leases}))
            return LeaseReleaseDecision(
                root_id=root_id,
                application_id=application_id,
                component_id=lease.component_id,
                backend_session_id=lease.backend_session_id,
                scope_release=(
                    "CMM_SESSION_CLOSED"
                    if lease.backend_session_id
                    else "OPEN_RESERVATION_RELEASED"
                ),
                protected_application_ids=protected,
                protected_root_ids=protected_roots,
                cross_root_protection=any(
                    protected_root != root_id
                    for protected_root in protected_roots
                ),
                component_retirement_authorized=not protected,
                reason=(
                    "all continuation leases on the component are released"
                    if not protected
                    else "other roots or continuations still lease the component"
                ),
            )

    def release_root(self, root_id: str) -> None:
        """Remove bookkeeping after all root-local CMMs have been closed."""

        with self._lock:
            keys = [key for key in self._active if key[0] == root_id]
            for key in keys:
                self._active.pop(key)
                self._materialized_request_counts.pop(key, None)
                self._inflight_request_counts.pop(key, None)
                self._last_completed_context_tokens.pop(key, None)
                self._must_resume_after_tool.discard(key)
                self._terminal.add(key)
            returned_keys = [
                key for key in self._returned_sources_by_parent if key[0] == root_id
            ]
            for key in returned_keys:
                self._returned_sources_by_parent.pop(key, None)
            if keys or returned_keys:
                self._advance_generation()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_component: dict[str, list[str]] = {}
            for lease in self._active.values():
                by_component.setdefault(lease.component_id, []).append(
                    lease.application_id
                )
            lease_table = [
                {
                    **asdict(lease),
                    "materialized_request_count": (
                        self._materialized_request_counts.get(
                            (lease.root_id, lease.application_id), 0
                        )
                    ),
                    "last_completed_context_tokens": (
                        self._last_completed_context_tokens.get(
                            (lease.root_id, lease.application_id), 0
                        )
                    ),
                    "next_request_obligation": (
                        "MUST_RESUME_AFTER_TOOL"
                        if (lease.root_id, lease.application_id)
                        in self._must_resume_after_tool
                        else "MAY_RESUME"
                    ),
                    **(
                        {
                            "returned_from_component_ids": sorted(
                                self._returned_sources_by_parent[
                                    (lease.root_id, lease.application_id)
                                ]
                            )
                        }
                        if (lease.root_id, lease.application_id)
                        in self._returned_sources_by_parent
                        else {}
                    ),
                }
                for lease in sorted(
                    self._active.values(),
                    key=lambda item: (
                        item.component_id,
                        item.root_id,
                        item.application_id,
                    ),
                )
            ]
            return {
                "active_lease_count": len(self._active),
                "terminal_scope_count": len(self._terminal),
                "active_by_component": {
                    component: sorted(applications)
                    for component, applications in sorted(by_component.items())
                },
                "active_lease_table": lease_table,
            }

    def online_snapshot(self) -> dict[str, Any]:
        """Return one atomic lease/in-flight snapshot for online AMS control.

        The generation is a process-global seqlock.  A controller may use the
        snapshot only if the same generation remains current after its OS/CMM
        observation window.
        """

        with self._lock:
            lease_table = [
                {
                    **asdict(lease),
                    "materialized_request_count": (
                        self._materialized_request_counts.get(
                            (lease.root_id, lease.application_id), 0
                        )
                    ),
                    "inflight_request_count": (
                        self._inflight_request_counts.get(
                            (lease.root_id, lease.application_id), 0
                        )
                    ),
                    "last_completed_context_tokens": (
                        self._last_completed_context_tokens.get(
                            (lease.root_id, lease.application_id), 0
                        )
                    ),
                    "next_request_obligation": (
                        "MUST_RESUME_AFTER_TOOL"
                        if (lease.root_id, lease.application_id)
                        in self._must_resume_after_tool
                        else "MAY_RESUME"
                    ),
                    **(
                        {
                            "returned_from_component_ids": sorted(
                                self._returned_sources_by_parent[
                                    (lease.root_id, lease.application_id)
                                ]
                            )
                        }
                        if (lease.root_id, lease.application_id)
                        in self._returned_sources_by_parent
                        else {}
                    ),
                }
                for lease in sorted(
                    self._active.values(),
                    key=lambda item: (
                        item.component_id,
                        item.root_id,
                        item.application_id,
                    ),
                )
            ]
            active_requests = [
                {
                    "root_id": lease.root_id,
                    "continuation_id": lease.application_id,
                    "target_component_id": lease.component_id,
                }
                for lease in sorted(
                    self._active.values(),
                    key=lambda item: (
                        item.root_id,
                        item.application_id,
                        item.component_id,
                    ),
                )
                if self._inflight_request_counts.get(
                    (lease.root_id, lease.application_id), 0
                )
                > 0
            ]
            return {
                "schema_version": "ame.opencode-online-semantic-state.v2",
                "semantic_generation": self._semantic_generation,
                "active_lease_table": lease_table,
                "proxy_active_requests": active_requests,
                "progress_conservation_unit": "ROOT",
            }
