"""Experimental two-stage, non-actuating G1b event sampler."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from experiments.ame.opencode_state_stratified_sampler import (
    AtomicSamplingLedger,
    ClosedInterval,
    FeatureRegion,
    SampleDisposition,
    SemanticBin,
    StateStratifiedSample,
    StateStratifiedSamplerError,
    classify_state_stratified_sample,
    coherent_primary_physical_features,
    fail_closed_selection,
)
from gmm.ipc.serving_shm import ServingInfoShmChannel
from gmm.semantic import compile_prefix_semantic_projection
from kvcached.cli.utils import get_kv_cache_limit

from .event_capture import CMMStateEndpoint, FileEventStateCapture


CONFIG_ENV = "OPENCODE_AME_STATE_STRATIFIED_CAPTURE_CONFIG"


class StateStratifiedEventCaptureError(RuntimeError):
    pass


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StateStratifiedEventCaptureError(
            "capture payload must be finite JSON"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StateStratifiedEventCaptureError(f"{name} must be nonempty")
    return value


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _region(raw: Mapping[str, Any]) -> FeatureRegion:
    intervals = raw.get("intervals")
    if not isinstance(intervals, Mapping):
        raise StateStratifiedEventCaptureError("feature region needs intervals")
    return FeatureRegion.create(
        _nonempty("region id", raw.get("region_id")),
        {
            str(name): ClosedInterval(item["minimum"], item["maximum"])
            for name, item in intervals.items()
            if isinstance(item, Mapping)
        },
    )


class _CheapPhysicalReader:
    def __init__(
        self,
        *,
        ipc_names: Mapping[str, str],
        root_scale: int,
        maximum_staleness_ms: float,
    ) -> None:
        if set(ipc_names) != {"child", "parent"}:
            raise StateStratifiedEventCaptureError(
                "cheap reader requires child and parent IPCs"
            )
        if root_scale <= 0 or maximum_staleness_ms <= 0:
            raise StateStratifiedEventCaptureError(
                "cheap reader scale and staleness must be positive"
            )
        self.ipc_names = dict(ipc_names)
        self.root_scale = root_scale
        self.maximum_staleness_us = int(maximum_staleness_ms * 1_000)
        self.channels = {
            role: ServingInfoShmChannel(
                f"/dev/shm/kvcached_serving_info_{ipc_name}"
            )
            for role, ipc_name in self.ipc_names.items()
        }

    def read(self) -> tuple[dict[str, float], str, dict[str, Any]]:
        now_us = time.time_ns() // 1_000
        raw: dict[str, Any] = {}
        features: dict[str, float] = {}
        for role in ("child", "parent"):
            ipc_name = self.ipc_names[role]
            memory = get_kv_cache_limit(ipc_name)
            serving = self.channels[role].read(role)
            if memory is None or memory.total_size <= 0:
                raise StateStratifiedEventCaptureError(
                    f"missing cheap memory state for {role}"
                )
            staleness_us = now_us - int(serving.last_update_ts_us)
            if (
                not serving.serving_enabled
                or serving.last_update_ts_us <= 0
                or staleness_us < 0
                or staleness_us > self.maximum_staleness_us
            ):
                raise StateStratifiedEventCaptureError(
                    f"stale cheap serving state for {role}"
                )
            inflight = int(serving.in_flight_count)
            pending = int(serving.pending_count)
            running = inflight - pending
            if min(memory.used_size, inflight, pending, running) < 0:
                raise StateStratifiedEventCaptureError(
                    f"negative cheap physical state for {role}"
                )
            features[f"{role}_used_fraction"] = (
                float(memory.used_size) / float(memory.total_size)
            )
            features[f"{role}_inflight_per_root"] = inflight / self.root_scale
            features[f"{role}_pending_per_root"] = pending / self.root_scale
            features[f"{role}_running_per_root"] = running / self.root_scale
            raw[role] = {
                "ipc_name": ipc_name,
                "limit_bytes": int(memory.total_size),
                "used_bytes": int(memory.used_size),
                "arrival_count": int(serving.arrival_count),
                "completion_count": int(serving.completion_count),
                "pending_count": pending,
                "running_count_derived": running,
                "last_update_ts_us": int(serving.last_update_ts_us),
                "observed_staleness_us": staleness_us,
            }
        body = {
            "schema_version": "ame.g1b-cheap-physical-screen.v1",
            "captured_at_unix_us": now_us,
            "root_scale": self.root_scale,
            "components": raw,
            "features": features,
            "budget_action": None,
        }
        return features, _digest(body), body


class StateStratifiedEventCapture(FileEventStateCapture):
    """Screen all eligible natural events and coherently sample at most one."""

    def __init__(
        self,
        *,
        launch_id: str,
        cohort_id: str,
        root_id: str,
        root_scale: int,
        semantic_component_id: str,
        eligible_component_id: str,
        target_semantic_bin_id: str,
        physical_stratum: FeatureRegion,
        semantic_bins: tuple[SemanticBin, ...],
        ledger: AtomicSamplingLedger,
        cheap_reader: _CheapPhysicalReader,
        screen_dir: Path,
        **base: Any,
    ) -> None:
        super().__init__(root_id=root_id, **base)
        self.launch_id = launch_id
        self.cohort_id = cohort_id
        self.root_scale = root_scale
        self.semantic_component_id = semantic_component_id
        self.eligible_component_id = eligible_component_id
        self.target_semantic_bin_id = target_semantic_bin_id
        self.physical_stratum = physical_stratum
        self.semantic_bins = semantic_bins
        self.ledger = ledger
        self.cheap_reader = cheap_reader
        self.screen_dir = screen_dir
        self._adaptive_lock = threading.Lock()

    @classmethod
    def from_environment(
        cls, root_id: str, cancel_event: threading.Event | None
    ) -> "StateStratifiedEventCapture | None":
        raw_path = os.getenv(CONFIG_ENV, "").strip()
        if not raw_path:
            return None
        path = Path(raw_path).resolve()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StateStratifiedEventCaptureError(
                f"cannot load state-stratified capture config: {path}"
            ) from exc
        if (
            config.get("schema_version")
            != "ame.opencode-state-stratified-event-capture.v1"
        ):
            raise StateStratifiedEventCaptureError(
                "unexpected state-stratified capture schema"
            )
        roots = config.get("root_ids")
        if not isinstance(roots, list) or root_id not in roots:
            return None
        if config.get("budget_action") is not None:
            raise StateStratifiedEventCaptureError(
                "state-stratified sampler must be non-actuating"
            )
        raw_components = config.get("components")
        if not isinstance(raw_components, Mapping) or set(raw_components) != {
            "child",
            "parent",
        }:
            raise StateStratifiedEventCaptureError(
                "capture requires child and parent components"
            )
        components = tuple(
            CMMStateEndpoint(
                name=role,
                ipc_name=_nonempty("component ipc", raw_components[role]["ipc_name"]),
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
                independent_launch_quota=int(item["independent_launch_quota"]),
            )
            for item in config["semantic_bins"]
        )
        if len({item.semantic_bin_id for item in semantic_bins}) != len(
            semantic_bins
        ):
            raise StateStratifiedEventCaptureError("semantic bin ids must be unique")
        target_bin_id = _nonempty(
            "target semantic bin id", config.get("target_semantic_bin_id")
        )
        if target_bin_id not in {item.semantic_bin_id for item in semantic_bins}:
            raise StateStratifiedEventCaptureError(
                "target semantic bin is not in the frozen bin set"
            )
        output_dir = Path(config["output_dir"]).resolve()
        root_scale = int(config["root_scale"])
        ledger = AtomicSamplingLedger(
            Path(config["cohort_ledger_path"]),
            cohort_id=_nonempty("cohort id", config.get("cohort_id")),
            semantic_bin_quotas={
                item.semantic_bin_id: item.independent_launch_quota
                for item in semantic_bins
            },
        )
        cheap = config["cheap_state"]
        cheap_reader = _CheapPhysicalReader(
            ipc_names={role: raw_components[role]["ipc_name"] for role in raw_components},
            root_scale=root_scale,
            maximum_staleness_ms=float(cheap["maximum_staleness_ms"]),
        )
        capture = config["coherent_capture"]
        return cls(
            launch_id=_nonempty("launch id", config.get("launch_id")),
            cohort_id=_nonempty("cohort id", config.get("cohort_id")),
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
            agent="__adaptive_g1b__",
            output_dir=output_dir / "events",
            components=components,
            timeout_s=float(capture["timeout_s"]),
            poll_interval_s=float(capture["poll_interval_s"]),
            maximum_cross_component_skew_ns=int(
                float(capture["maximum_cross_component_skew_ms"]) * 1e6
            ),
            max_revalidation_rounds=int(capture["max_revalidation_rounds"]),
            capture_only_trigger=False,
            cancel_event=cancel_event,
        )

    def _semantic_sample(
        self,
        *,
        agent: str,
        application_id: str,
        parent_application_id: str | None,
        target_component_id: str,
        resource_scope_bindings: Mapping[str, Any],
        request_shape: Mapping[str, Any] | None,
        physical_features: Mapping[str, float],
        physical_digest: str,
    ) -> tuple[StateStratifiedSample, Mapping[str, Any]]:
        rows = [row for values in resource_scope_bindings.values() for row in values]
        active_roots = sorted({str(row["root_id"]) for row in rows})
        shape = request_shape or {}
        target_rows = resource_scope_bindings.get(target_component_id) or []
        current_binding = next(
            row
            for row in target_rows
            if row["application_continuation_id"] == application_id
            and row["application_role"] == agent
        )
        semantic = compile_prefix_semantic_projection(
            resource_scope_bindings,
            root_weights={root_id: 1.0 for root_id in active_roots},
            current_event={
                "application_role": agent,
                "target_component_id": target_component_id,
                "continuation_request_ordinal": int(
                    current_binding["materialized_request_count"]
                ),
                "has_parent_application": bool(parent_application_id),
                "message_count": shape.get("message_count"),
                "serialized_chars": shape.get("serialized_chars"),
                "requested_generation_bound_tokens": shape.get(
                    "requested_generation_bound_tokens"
                ),
            },
        ).to_mapping()
        component = semantic["components"].get(self.semantic_component_id) or {}
        child_count = int(component.get("live_continuation_count") or 0)
        if child_count <= 0:
            raise StateStratifiedEventCaptureError(
                "semantic component has no live continuation"
            )
        semantic_features = {
            "child_materialized_request_mean": float(
                component["materialized_request_count_sum"]
            )
            / child_count,
            "open_root_count": float(semantic["aggregate"]["open_root_count"]),
        }
        return (
            StateStratifiedSample(
                semantic_digest=semantic["semantic_digest"],
                physical_stamp_digest=physical_digest,
                semantic_features=semantic_features,
                physical_features=dict(physical_features),
            ),
            semantic,
        )

    def _write_screen(self, body: Mapping[str, Any]) -> Path:
        path = self.screen_dir / f"{body['screen_id']}.json"
        _atomic_write(path, body)
        return path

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
        screen_id = f"g1b-screen-{identity_preimage_digest}"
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
            counts = self.ledger.admitted_counts()
            selection = classify_state_stratified_sample(
                sample,
                physical_stratum=self.physical_stratum,
                semantic_bins=tuple(
                    item
                    for item in self.semantic_bins
                    if item.semantic_bin_id == self.target_semantic_bin_id
                ),
                committed_independent_launches=counts,
            )
        except Exception as exc:
            selection = fail_closed_selection(
                stratum_id=self.physical_stratum.region_id,
                reason=f"{type(exc).__name__}: {exc}",
                evidence_digest=identity_preimage_digest,
            )
        screen_body = {
            "schema_version": "ame.opencode-g1b-screen-record.v1",
            "launch_id": self.launch_id,
            "cohort_id": self.cohort_id,
            "screen_id": screen_id,
            "identity_preimage_digest": identity_preimage_digest,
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
            "budget_action": None,
        }
        screen_body = {**screen_body, "screen_digest": _digest(screen_body)}
        screen_path = self._write_screen(screen_body)
        if (
            selection.disposition
            is not SampleDisposition.ADMIT_NO_ACTION_COHORT
            or sample is None
            or semantic is None
        ):
            return None
        with self._adaptive_lock:
            claim = self.ledger.try_claim(
                launch_id=self.launch_id, selection=selection, sample=sample
            )
            if not claim.admitted:
                return None
            self.sequence = completed_request_count
            self.agent = agent
            try:
                reference = super().capture_if_target(
                    completed_request_count=completed_request_count,
                    agent=agent,
                    application_id=application_id,
                    parent_application_id=parent_application_id,
                    target_component_id=target_component_id,
                    resource_scope_bindings=resource_scope_bindings,
                    request_shape=request_shape,
                )
                if reference is None:
                    raise StateStratifiedEventCaptureError(
                        "claimed event did not enter coherent capture"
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
                counts = self.ledger.admitted_counts()
                claimed_bin = selection.semantic_bin_id
                assert claimed_bin is not None
                quota = next(
                    item.independent_launch_quota
                    for item in self.semantic_bins
                    if item.semantic_bin_id == claimed_bin
                )
                counts[claimed_bin] = min(counts.get(claimed_bin, 0), quota - 1)
                coherent_selection = classify_state_stratified_sample(
                    coherent_sample,
                    physical_stratum=self.physical_stratum,
                    semantic_bins=tuple(
                        item
                        for item in self.semantic_bins
                        if item.semantic_bin_id == self.target_semantic_bin_id
                    ),
                    committed_independent_launches=counts,
                )
                ledger = self.ledger.finalize(
                    launch_id=self.launch_id,
                    coherent_selection=coherent_selection,
                )
            except Exception as exc:
                try:
                    self.ledger.finalize(
                        launch_id=self.launch_id,
                        coherent_selection=None,
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )
                except StateStratifiedSamplerError:
                    pass
                raise
        decision_body = {
            "schema_version": "ame.opencode-g1b-coherent-decision.v1",
            "launch_id": self.launch_id,
            "screen_id": screen_id,
            "screen_path": str(screen_path),
            "screen_digest": screen_body["screen_digest"],
            "semantic_digest": semantic["semantic_digest"],
            "coherent_event_state_digest": observed["event_state_digest"],
            "coherent_physical_features": coherent_features,
            "coherent_selection": coherent_selection.to_mapping(),
            "ledger_digest": ledger["ledger_digest"],
            "budget_action": None,
        }
        decision_body = {
            **decision_body,
            "decision_digest": _digest(decision_body),
        }
        decision_path = self.screen_dir / f"{screen_id}.coherent.json"
        _atomic_write(decision_path, decision_body)
        return {
            **reference,
            "state_stratified_sampling": {
                "screen_path": str(screen_path),
                "screen_digest": screen_body["screen_digest"],
                "decision_path": str(decision_path),
                "decision_digest": decision_body["decision_digest"],
                "coherent_disposition": coherent_selection.disposition.value,
                "semantic_bin_id": coherent_selection.semantic_bin_id,
                "budget_action": None,
            },
            "actuation": None,
        }
