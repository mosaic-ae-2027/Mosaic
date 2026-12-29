from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .publisher import SemanticSnapshotPublisher
from .runtime import ContinuationLeaseCoordinator, LeaseReleaseDecision


@dataclass
class AMSProgramHooks:
    """Component-neutral hooks at agent continuation and call boundaries.

    The integration owns component invocation and CMM session lifecycle.  AMS
    records only control-flow facts and publishes complete snapshots after a
    CMM scope is bound.  It never calls a CMM or imports a GMM policy.
    """

    state: ContinuationLeaseCoordinator
    publisher: SemanticSnapshotPublisher | None = None

    @classmethod
    def from_config(
        cls,
        *,
        enabled: bool,
        publisher_config_path: str | Path | None = None,
    ) -> "AMSProgramHooks | None":
        if not enabled:
            if publisher_config_path is not None and str(publisher_config_path).strip():
                raise ValueError(
                    "AMS publication requires continuation-scoped component sessions"
                )
            return None
        state = ContinuationLeaseCoordinator()
        return cls(
            state,
            SemanticSnapshotPublisher.from_config_file(
                state, publisher_config_path
            ),
        )

    def call_enter(
        self,
        *,
        root_id: str,
        continuation_id: str,
        component_id: str,
        role: str | None = None,
        parent_continuation_id: str | None = None,
    ) -> int:
        _, ordinal = self.state.materialize_request(
            root_id=root_id,
            application_id=continuation_id,
            component_id=component_id,
            application_role=role,
            parent_application_id=parent_continuation_id,
        )
        return ordinal

    def scope_bound(
        self,
        *,
        root_id: str,
        continuation_id: str,
        component_id: str,
        scope_id: str,
        call_ordinal: int,
    ) -> Mapping[str, Any] | None:
        self.state.bind(
            root_id=root_id,
            application_id=continuation_id,
            component_id=component_id,
            backend_session_id=scope_id,
        )
        return self._publish(
            event_kind="REQUEST_MATERIALIZED",
            source_identity={
                "root_id": root_id,
                "application_id": continuation_id,
                "request_ordinal": call_ordinal,
            },
        )

    def call_exit(
        self,
        *,
        root_id: str,
        continuation_id: str,
        call_ordinal: int,
        completed_context_tokens: int | None = None,
        must_resume: bool = False,
    ) -> Mapping[str, Any] | None:
        remaining = self.state.complete_request(
            root_id=root_id,
            application_id=continuation_id,
            completed_context_tokens=completed_context_tokens,
        )
        self.state.set_next_request_obligation(
            root_id=root_id,
            application_id=continuation_id,
            must_resume_after_tool=must_resume,
        )
        return self._publish(
            event_kind="REQUEST_COMPLETED",
            source_identity={
                "root_id": root_id,
                "application_id": continuation_id,
                "request_ordinal": call_ordinal,
                "remaining_inflight_request_count": remaining,
                "completed_context_tokens": completed_context_tokens,
            },
        )

    def continuation_closed(
        self, *, root_id: str, continuation_id: str
    ) -> LeaseReleaseDecision:
        """Commit release after the integration has closed the CMM scope."""

        return self.state.release_after_close(
            root_id=root_id,
            application_id=continuation_id,
        )

    def root_closed(self, root_id: str) -> Mapping[str, Any] | None:
        self.state.release_root(root_id)
        return self._publish(
            event_kind="ROOT_RELEASED",
            source_identity={"root_id": root_id},
        )

    def snapshot(self) -> dict[str, Any]:
        return self.state.snapshot()

    def close(self) -> None:
        if self.publisher is not None:
            self.publisher.close()

    def _publish(
        self, *, event_kind: str, source_identity: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        if self.publisher is None:
            return None
        return self.publisher.publish_transition(
            event_kind=event_kind,
            source_identity=source_identity,
        )
