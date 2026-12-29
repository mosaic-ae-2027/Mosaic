"""Experimental G2 candidate-blind admission followed by treatment wait."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from experiments.ame.opencode_g2_admission_sampler import (
    AtomicG2AdmissionLedger,
    G2AdmissionError,
    G2Disposition,
    classify_G2_sample,
    fail_closed_G2_selection,
)
from experiments.ame.opencode_state_stratified_sampler import (
    SemanticBin,
    StateStratifiedSample,
    coherent_primary_physical_features,
)

from .event_capture import CMMStateEndpoint, FileEventStateCapture
from .event_treatment import FileEventTreatmentWaiter
from .state_stratified_event_capture import (
    StateStratifiedEventCapture,
    _atomic_write,
    _CheapPhysicalReader,
    _digest,
    _nonempty,
    _region,
)


CONFIG_ENV = "OPENCODE_AME_G2_STATE_STRATIFIED_CAPTURE_CONFIG"
KNOWN_CANDIDATE_IDS = {"P64_C96", "P56_C104", "P48_C112"}
FORBIDDEN_CONFIG_KEYS = {
    "candidate",
    "candidate_id",
    "candidate_vectors",
    "assignment",
    "assignment_digest",
    "arm",
    "donor",
    "receiver",
    "donor_target_pages",
    "receiver_target_pages",
    "parent_pages",
    "child_pages",
}


class G2StateStratifiedCaptureError(RuntimeError):
    pass


def _contains_assignment_data(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            str(key).lower() in FORBIDDEN_CONFIG_KEYS
            or _contains_assignment_data(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_assignment_data(item) for item in value)
    return isinstance(value, str) and value in KNOWN_CANDIDATE_IDS


class G2StateStratifiedEventCapture(StateStratifiedEventCapture):
    """Admit one event without a candidate, then wait for its frozen treatment."""

    def __init__(
        self,
        *,
        attempt: int,
        G2_treatment_waiter: FileEventTreatmentWaiter,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.attempt = attempt
        self.G2_treatment_waiter = G2_treatment_waiter

    @classmethod
    def from_environment(
        cls, root_id: str, cancel_event: threading.Event | None
    ) -> "G2StateStratifiedEventCapture | None":
        raw_path = os.getenv(CONFIG_ENV, "").strip()
        if not raw_path:
            return None
        path = Path(raw_path).resolve()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise G2StateStratifiedCaptureError(
                f"cannot load G2 capture config: {path}"
            ) from exc
        if (
            config.get("schema_version")
            != "ame.opencode-g2-state-stratified-event-capture.v1"
        ):
            raise G2StateStratifiedCaptureError("unexpected G2 capture schema")
        if _contains_assignment_data(config):
            raise G2StateStratifiedCaptureError(
                "candidate or assignment data crossed into the sampler config"
            )
        roots = config.get("root_ids")
        if not isinstance(roots, list) or root_id not in roots:
            return None
        if config.get("budget_action") is not None:
            raise G2StateStratifiedCaptureError(
                "G2 admission config must precede every budget action"
            )
        raw_components = config.get("components")
        if not isinstance(raw_components, Mapping) or set(raw_components) != {
            "child",
            "parent",
        }:
            raise G2StateStratifiedCaptureError(
                "G2 capture requires child and parent components"
            )
        components = tuple(
            CMMStateEndpoint(
                name=role,
                ipc_name=_nonempty(
                    "component ipc", raw_components[role]["ipc_name"]
                ),
                component_instance_id=_nonempty(
                    "component id", raw_components[role]["component_instance_id"]
                ),
            )
            for role in ("child", "parent")
        )
        semantic_bins = tuple(
            SemanticBin(
                semantic_bin_id=_nonempty(
                    "semantic bin id", item.get("semantic_bin_id")
                ),
                region=_region(item["region"]),
                independent_launch_quota=1,
            )
            for item in config["semantic_bins"]
        )
        target_bin_id = _nonempty(
            "target semantic bin id", config.get("target_semantic_bin_id")
        )
        if [item.semantic_bin_id for item in semantic_bins].count(target_bin_id) != 1:
            raise G2StateStratifiedCaptureError(
                "target semantic bin has no unique definition"
            )
        sampler_launch_id = _nonempty(
            "sampler launch id", config.get("sampler_launch_id")
        )
        frozen_targets = config.get("frozen_targets")
        if (
            not isinstance(frozen_targets, Mapping)
            or frozen_targets.get(sampler_launch_id) != target_bin_id
            or any(
                value not in {item.semantic_bin_id for item in semantic_bins}
                for value in frozen_targets.values()
            )
        ):
            raise G2StateStratifiedCaptureError(
                "candidate-blind frozen target map is incomplete or inconsistent"
            )
        output_dir = Path(config["output_dir"]).resolve()
        root_scale = int(config["root_scale"])
        ledger = AtomicG2AdmissionLedger(
            Path(config["admission_ledger_path"]),
            experiment_id=_nonempty("experiment id", config.get("experiment_id")),
            frozen_targets={str(key): str(value) for key, value in frozen_targets.items()},
            maximum_attempts_per_cell=int(config["maximum_attempts_per_cell"]),
        )
        cheap = config["cheap_state"]
        cheap_reader = _CheapPhysicalReader(
            ipc_names={
                role: raw_components[role]["ipc_name"] for role in raw_components
            },
            root_scale=root_scale,
            maximum_staleness_ms=float(cheap["maximum_staleness_ms"]),
        )
        raw_treatment = config.get("treatment_terminal")
        if not isinstance(raw_treatment, Mapping):
            raise G2StateStratifiedCaptureError(
                "G2 admitted request requires a treatment waiter"
            )
        treatment_waiter = FileEventTreatmentWaiter(
            run_id=_nonempty("treatment run id", raw_treatment.get("run_id")),
            directory=Path(raw_treatment["directory"]).resolve(),
            timeout_s=float(raw_treatment["timeout_s"]),
            poll_interval_s=float(raw_treatment.get("poll_interval_s", 0.001)),
            cancel_event=cancel_event,
        )
        capture = config["coherent_capture"]
        return cls(
            attempt=int(config["attempt"]),
            G2_treatment_waiter=treatment_waiter,
            launch_id=sampler_launch_id,
            cohort_id=_nonempty("experiment id", config.get("experiment_id")),
            root_id=root_id,
            root_scale=root_scale,
            semantic_component_id=_nonempty(
                "semantic component id", config.get("semantic_component_id")
            ),
            eligible_component_id=_nonempty(
                "eligible component id", config.get("eligible_component_id")
            ),
            target_semantic_bin_id=target_bin_id,
            physical_stratum=_region(config["physical_stratum"]),
            semantic_bins=semantic_bins,
            ledger=ledger,
            cheap_reader=cheap_reader,
            screen_dir=output_dir / "screens",
            sequence=-1,
            agent="__adaptive_g2__",
            output_dir=output_dir / "events",
            components=components,
            timeout_s=float(capture["timeout_s"]),
            poll_interval_s=float(capture["poll_interval_s"]),
            maximum_cross_component_skew_ns=int(
                float(capture["maximum_cross_component_skew_ms"]) * 1e6
            ),
            max_revalidation_rounds=int(capture["max_revalidation_rounds"]),
            capture_only_trigger=False,
            treatment_waiter=None,
            cancel_event=cancel_event,
        )

    @property
    def _target_bin(self) -> SemanticBin:
        return next(
            item
            for item in self.semantic_bins
            if item.semantic_bin_id == self.target_semantic_bin_id
        )

    def capture_if_target(
        self,
        *,
        completed_request_count: int,
        agent: str | None,
        application_id: str,
        parent_application_id: str | None,
        target_component_id: str,
        resource_scope_bindings: Mapping[str, Any],
        request_shape: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if (
            target_component_id != self.eligible_component_id
            or not parent_application_id
            or not agent
        ):
            return None
        arrived_ns = time.monotonic_ns()
        identity_preimage_digest = _digest(
            {
                "root_id": self.root_id,
                "application_id": application_id,
                "completed_request_count": completed_request_count,
                "arrived_monotonic_ns": arrived_ns,
            }
        )
        screen_id = f"g2-screen-{identity_preimage_digest}"
        sample: StateStratifiedSample | None = None
        semantic: Mapping[str, Any] | None = None
        cheap_raw: Mapping[str, Any] | None = None
        try:
            physical_features, physical_digest, cheap_raw = self.cheap_reader.read()
            sample, semantic = self._semantic_sample(
                agent=agent,
                application_id=application_id,
                parent_application_id=parent_application_id,
                target_component_id=target_component_id,
                resource_scope_bindings=resource_scope_bindings,
                request_shape=request_shape,
                physical_features=physical_features,
                physical_digest=physical_digest,
            )
            selection = classify_G2_sample(
                sample,
                physical_stratum=self.physical_stratum,
                target_semantic_bin=self._target_bin,
                launch_consumed=(
                    self.ledger.launch_admitted(self.launch_id)
                    or self.ledger.attempt_consumed(self.launch_id, self.attempt)
                ),
            )
        except Exception as exc:
            selection = fail_closed_G2_selection(
                stratum_id=self.physical_stratum.region_id,
                evidence_digest=identity_preimage_digest,
                reason=f"{type(exc).__name__}: {exc}",
            )
        screen_body = {
            "schema_version": "ame.opencode-g2-screen-record.v1",
            "sampler_launch_id": self.launch_id,
            "attempt": self.attempt,
            "screen_id": screen_id,
            "identity_preimage_digest": identity_preimage_digest,
            "arrived_at_monotonic_ns": arrived_ns,
            "semantic_digest": None if sample is None else sample.semantic_digest,
            "semantic_features": None if sample is None else sample.semantic_features,
            "cheap_physical_stamp_digest": (
                None if sample is None else sample.physical_stamp_digest
            ),
            "cheap_physical_features": (
                None if sample is None else sample.physical_features
            ),
            "cheap_physical_raw": cheap_raw,
            "selection": selection.to_mapping(),
            "candidate_assignment": None,
            "budget_action": None,
        }
        screen_body = {**screen_body, "screen_digest": _digest(screen_body)}
        screen_path = self._write_screen(screen_body)
        if (
            selection.disposition is not G2Disposition.ADMIT_RESPONSE_COHORT
            or sample is None
            or semantic is None
        ):
            return None

        with self._adaptive_lock:
            claim = self.ledger.try_claim(
                sampler_launch_id=self.launch_id,
                attempt=self.attempt,
                selection=selection,
                sample=sample,
            )
            if not claim.claimed:
                return None
            self.sequence = completed_request_count
            self.agent = agent
            try:
                reference = FileEventStateCapture.capture_if_target(
                    self,
                    completed_request_count=completed_request_count,
                    agent=agent,
                    application_id=application_id,
                    parent_application_id=parent_application_id,
                    target_component_id=target_component_id,
                    resource_scope_bindings=resource_scope_bindings,
                    request_shape=request_shape,
                )
                if reference is None:
                    raise G2StateStratifiedCaptureError(
                        "claimed G2 event did not enter coherent capture"
                    )
                observed_path = Path(reference["observed_path"])
                observed = json.loads(observed_path.read_text(encoding="utf-8"))
                coherent_features = coherent_primary_physical_features(
                    observed, root_scale=self.root_scale
                )
                coherent_sample = StateStratifiedSample(
                    semantic_digest=sample.semantic_digest,
                    physical_stamp_digest=observed["event_state_digest"],
                    semantic_features=sample.semantic_features,
                    physical_features=coherent_features,
                )
                coherent_selection = classify_G2_sample(
                    coherent_sample,
                    physical_stratum=self.physical_stratum,
                    target_semantic_bin=self._target_bin,
                    launch_consumed=False,
                )
                ledger = self.ledger.finalize(
                    sampler_launch_id=self.launch_id,
                    attempt=self.attempt,
                    coherent_selection=coherent_selection,
                )
            except Exception as exc:
                try:
                    self.ledger.finalize(
                        sampler_launch_id=self.launch_id,
                        attempt=self.attempt,
                        coherent_selection=None,
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )
                except G2AdmissionError:
                    pass
                raise

        decision_body = {
            "schema_version": "ame.opencode-g2-coherent-admission.v1",
            "sampler_launch_id": self.launch_id,
            "attempt": self.attempt,
            "screen_id": screen_id,
            "screen_path": str(screen_path),
            "screen_digest": screen_body["screen_digest"],
            "claimed_event_monotonic_ns": arrived_ns,
            "admitted_monotonic_ns": time.monotonic_ns(),
            "semantic_bin_id": coherent_selection.semantic_bin_id,
            "semantic_digest": semantic["semantic_digest"],
            "semantic_projection": semantic,
            "coherent_event_state_digest": observed["event_state_digest"],
            "coherent_physical_features": coherent_features,
            "coherent_selection": coherent_selection.to_mapping(),
            "selection_digest": coherent_selection.selection_digest,
            "ledger_digest": ledger["ledger_digest"],
            "candidate_assignment": None,
            "budget_action": None,
        }
        decision_body = {
            **decision_body,
            "admission_digest": _digest(decision_body),
        }
        decision_path = self.screen_dir / f"{screen_id}.coherent.json"
        _atomic_write(decision_path, decision_body)

        treatment_terminal = None
        if (
            coherent_selection.disposition
            is G2Disposition.ADMIT_RESPONSE_COHORT
        ):
            treatment_failed_path = (
                self.output_dir / f"{screen_id}.treatment-failed.json"
            )
            try:
                treatment_terminal = self.G2_treatment_waiter.wait(
                    capture_id=observed["capture_id"],
                    event_state_digest=observed["event_state_digest"],
                )
            except Exception as exc:
                failure = {
                    "schema_version": "ame.opencode-g2-treatment-wait-failure.v1",
                    "sampler_launch_id": self.launch_id,
                    "attempt": self.attempt,
                    "capture_id": observed["capture_id"],
                    "event_state_digest": observed["event_state_digest"],
                    "admission_digest": decision_body["admission_digest"],
                    "failed_at_monotonic_ns": time.monotonic_ns(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "budget_action": None,
                }
                _atomic_write(
                    treatment_failed_path,
                    {**failure, "failure_digest": _digest(failure)},
                )
                raise

        return {
            **reference,
            "G2_state_stratified_admission": {
                "screen_path": str(screen_path),
                "screen_digest": screen_body["screen_digest"],
                "decision_path": str(decision_path),
                "admission_digest": decision_body["admission_digest"],
                "coherent_disposition": coherent_selection.disposition.value,
                "semantic_bin_id": coherent_selection.semantic_bin_id,
                "candidate_assignment_at_admission": None,
                "budget_action_at_admission": None,
            },
            "treatment_terminal": treatment_terminal,
            "actuation": (
                None
                if treatment_terminal is None
                else {
                    "candidate_id": treatment_terminal.get("candidate_id"),
                    "terminal_status": treatment_terminal["terminal_status"],
                    "terminal_digest": treatment_terminal["terminal_digest"],
                }
            ),
        }
