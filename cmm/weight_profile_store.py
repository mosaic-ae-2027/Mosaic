"""Durable component-local service and transition support.

The store contains only byte-domain movements and measured wall time.  It is
bound to the CMM-published budget domain and never enters a public GMM quote.
Persisted rows preserve causal order, while process-local monotonic timestamps
are deliberately rebased when restored so profiles survive controller restarts
and host reboots without pretending that clocks are globally comparable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from cmm.transition_profile import BudgetTransitionObservation
from cmm.service_rate import CompletedWorkWindow
from gmm.types import BudgetDomain


SCHEMA_VERSION = "ams.component-transition-profile.v3"
SERVICE_SCHEMA_VERSION = "ams.component-service-profile.v2"
_LEGACY_TRANSITION_SCHEMA_VERSION = "ams.shared-weight-transition-profile.v1"
_LEGACY_COMPONENT_TRANSITION_SCHEMA_VERSION = "ams.component-transition-profile.v2"
_LEGACY_SERVICE_SCHEMA_VERSION = "ams.shared-weight-service-profile.v1"


class SharedWeightProfileStoreError(ValueError):
    pass


def _domain_mapping(domain: BudgetDomain) -> Mapping[str, Any]:
    return {
        "minimum_bytes": int(domain.minimum_bytes),
        "maximum_bytes": int(domain.maximum_bytes),
        "quantum_bytes": int(domain.quantum_bytes),
        "discrete_points_bytes": [
            int(value) for value in domain.discrete_points_bytes
        ],
    }


def transition_profile_path(
    directory: str | Path, component_instance_id: str
) -> Path:
    component = str(component_instance_id).strip()
    if not component:
        raise SharedWeightProfileStoreError("component id must be nonempty")
    digest = hashlib.sha256(component.encode()).hexdigest()[:16]
    return Path(directory) / f"component-{digest}.transition-profile.json"


def service_profile_path(
    directory: str | Path, component_instance_id: str
) -> Path:
    component = str(component_instance_id).strip()
    if not component:
        raise SharedWeightProfileStoreError("component id must be nonempty")
    digest = hashlib.sha256(component.encode()).hexdigest()[:16]
    return Path(directory) / f"component-{digest}.service-profile.json"


def load_transition_profile(
    directory: str | Path,
    *,
    component_instance_id: str,
    budget_domain: BudgetDomain,
) -> tuple[BudgetTransitionObservation, ...]:
    path = transition_profile_path(directory, component_instance_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ()
    except json.JSONDecodeError as exc:
        raise SharedWeightProfileStoreError(
            f"transition profile is malformed: {path}"
        ) from exc
    if not isinstance(value, Mapping) or value.get("schema_version") not in {
        SCHEMA_VERSION,
        _LEGACY_COMPONENT_TRANSITION_SCHEMA_VERSION,
        _LEGACY_TRANSITION_SCHEMA_VERSION,
    }:
        raise SharedWeightProfileStoreError("unsupported transition profile schema")
    if value.get("component_instance_id") != component_instance_id:
        raise SharedWeightProfileStoreError("transition profile component mismatch")
    if value.get("budget_domain") != _domain_mapping(budget_domain):
        raise SharedWeightProfileStoreError("transition profile budget domain mismatch")
    rows = value.get("observations")
    if not isinstance(rows, list):
        raise SharedWeightProfileStoreError("transition profile observations are absent")
    result = []
    for sequence, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise SharedWeightProfileStoreError("transition observation is malformed")
        result.append(
            BudgetTransitionObservation(
                source_budget_bytes=int(row["source_budget_bytes"]),
                target_budget_bytes=int(row["target_budget_bytes"]),
                elapsed_seconds=float(row["elapsed_seconds"]),
                finished_monotonic_ns=sequence,
                shared_execution_stall_fraction=(
                    None
                    if row.get("shared_execution_stall_fraction") is None
                    else float(row["shared_execution_stall_fraction"])
                ),
            )
        )
    return tuple(result)


def write_transition_profile(
    directory: str | Path,
    *,
    component_instance_id: str,
    budget_domain: BudgetDomain,
    observations: Sequence[BudgetTransitionObservation],
) -> Path:
    path = transition_profile_path(directory, component_instance_id)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "component_instance_id": component_instance_id,
        "budget_domain": _domain_mapping(budget_domain),
        "observations": [
            {
                "sequence": sequence,
                "source_budget_bytes": int(row.source_budget_bytes),
                "target_budget_bytes": int(row.target_budget_bytes),
                "elapsed_seconds": float(row.elapsed_seconds),
                "shared_execution_stall_fraction": (
                    None
                    if row.shared_execution_stall_fraction is None
                    else float(row.shared_execution_stall_fraction)
                ),
            }
            for sequence, row in enumerate(observations, start=1)
        ],
        "native_component_state_exposed": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def load_service_profile(
    directory: str | Path,
    *,
    component_instance_id: str,
    budget_domain: BudgetDomain,
) -> Mapping[int, tuple[CompletedWorkWindow, ...]]:
    """Restore disjoint rate windows with process-local clocks rebased."""

    path = service_profile_path(directory, component_instance_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise SharedWeightProfileStoreError(
            f"service profile is malformed: {path}"
        ) from exc
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version")
        not in {SERVICE_SCHEMA_VERSION, _LEGACY_SERVICE_SCHEMA_VERSION}
    ):
        raise SharedWeightProfileStoreError("unsupported service profile schema")
    if value.get("component_instance_id") != component_instance_id:
        raise SharedWeightProfileStoreError("service profile component mismatch")
    if value.get("budget_domain") != _domain_mapping(budget_domain):
        raise SharedWeightProfileStoreError("service profile budget domain mismatch")
    rows = value.get("observations")
    if not isinstance(rows, list):
        raise SharedWeightProfileStoreError("service profile observations are absent")
    result: dict[int, list[CompletedWorkWindow]] = {}
    cursors: dict[int, int] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise SharedWeightProfileStoreError("service observation is malformed")
        budget = int(row["budget_bytes"])
        if not budget_domain.contains(budget):
            raise SharedWeightProfileStoreError(
                "service observation lies outside the budget domain"
            )
        exposure_ns = max(1, round(float(row["exposure_seconds"]) * 1e9))
        start = cursors.get(budget, 1)
        finish = start + exposure_ns
        result.setdefault(budget, []).append(
            CompletedWorkWindow(
                started_at_monotonic_ns=start,
                finished_at_monotonic_ns=finish,
                completed_work_units=float(row["completed_work_units"]),
            )
        )
        cursors[budget] = finish + 1
    return {budget: tuple(windows) for budget, windows in result.items()}


def write_service_profile(
    directory: str | Path,
    *,
    component_instance_id: str,
    budget_domain: BudgetDomain,
    observations: Mapping[int, Sequence[CompletedWorkWindow]],
) -> Path:
    path = service_profile_path(directory, component_instance_id)
    rows = []
    sequence = 0
    for budget, windows in sorted(observations.items()):
        if not budget_domain.contains(int(budget)):
            raise SharedWeightProfileStoreError(
                "service observation lies outside the budget domain"
            )
        for window in windows:
            sequence += 1
            rows.append(
                {
                    "sequence": sequence,
                    "budget_bytes": int(budget),
                    "exposure_seconds": float(window.exposure_seconds),
                    "completed_work_units": float(window.completed_work_units),
                }
            )
    payload = {
        "schema_version": SERVICE_SCHEMA_VERSION,
        "component_instance_id": component_instance_id,
        "budget_domain": _domain_mapping(budget_domain),
        "observations": rows,
        "native_component_state_exposed": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
