"""Load component-neutral shared-weight CMM providers from deployment data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from cmm.gmm_rpc_connector import GMMRPCConnector
from cmm.http_summary import CMMHttpReadinessProbe, CMMHttpSummaryReader
from cmm.weight_runtime import SharedWeightCMMRuntime, SharedWeightRuntimeConfig
from cmm.weight_profile_store import load_service_profile, load_transition_profile
from gmm.cli.client import GMMClient


SCHEMA_VERSION = "ame.shared-weight-cmm-deployment.v1"


class SharedWeightDeploymentError(ValueError):
    pass


def load_shared_weight_deployment(path: str | Path) -> tuple[Mapping[str, Any], ...]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != SCHEMA_VERSION:
        raise SharedWeightDeploymentError(
            "unsupported shared-weight deployment schema"
        )
    raw_rows = value.get("components")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise SharedWeightDeploymentError(
            "shared-weight deployment has no components"
        )
    rows = tuple(dict(row) for row in raw_rows if isinstance(row, Mapping))
    if len(rows) != len(raw_rows):
        raise SharedWeightDeploymentError("component deployment row is malformed")
    component_ids = tuple(str(row.get("component_instance_id") or "") for row in rows)
    if any(not value for value in component_ids) or len(set(component_ids)) != len(rows):
        raise SharedWeightDeploymentError(
            "component deployment identities must be nonempty and unique"
        )
    for row in rows:
        if not str(row.get("summary_base_url") or ""):
            raise SharedWeightDeploymentError("component summary endpoint is absent")
        if not str(row.get("summary_path") or ""):
            raise SharedWeightDeploymentError("component summary path is absent")
        if not isinstance(row.get("profile"), Mapping):
            raise SharedWeightDeploymentError("component profile is absent")
    return rows


@dataclass
class SharedWeightRuntimeSet:
    """Owned provider set and its transport resources."""

    runtimes: tuple[SharedWeightCMMRuntime, ...]
    readers: tuple[CMMHttpSummaryReader, ...]
    readiness_probes: Mapping[str, CMMHttpReadinessProbe]

    def close(self) -> None:
        for reader in self.readers:
            reader.close()
        for probe in self.readiness_probes.values():
            probe.close()

    def __enter__(self) -> "SharedWeightRuntimeSet":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def create_shared_weight_runtimes(
    *,
    client: GMMClient,
    deployment_path: str | Path,
    program_demand_path: str | Path,
    summary_base_overrides: Mapping[str, str] | None = None,
    profile_state_directory: str | Path | None = None,
) -> SharedWeightRuntimeSet:
    """Instantiate providers without interpreting component kind.

    The deployment supplies only identity, transport, and CMM-local profile
    bounds.  Dense versus sparse behavior is discovered through the
    connector-published ``BudgetDomain`` and local observations.
    """

    rows = load_shared_weight_deployment(deployment_path)
    overrides = {str(key): str(value) for key, value in (summary_base_overrides or {}).items()}
    known = {str(row["component_instance_id"]) for row in rows}
    if set(overrides) - known:
        raise SharedWeightDeploymentError(
            "summary endpoint override names an unknown component"
        )
    readers = []
    readiness_probes = {}
    runtimes = []
    try:
        for row in rows:
            component = str(row["component_instance_id"])
            reader = CMMHttpSummaryReader(
                overrides.get(component, str(row["summary_base_url"])),
                str(row["summary_path"]),
            )
            readers.append(reader)
            readiness_path = str(row.get("readiness_path") or "")
            if readiness_path:
                readiness_probes[component] = CMMHttpReadinessProbe(
                    overrides.get(component, str(row["summary_base_url"])),
                    readiness_path,
                )
            runtime = SharedWeightCMMRuntime.with_program_journal(
                connector=GMMRPCConnector(client, component),
                weight_demand_reader=reader,
                program_demand_path=program_demand_path,
                config=SharedWeightRuntimeConfig(**dict(row["profile"])),
                profile_state_directory=profile_state_directory,
            )
            if profile_state_directory is not None:
                runtime.restore_service_windows(
                    load_service_profile(
                        profile_state_directory,
                        component_instance_id=component,
                        budget_domain=runtime.get_budget_domain(),
                    )
                )
                runtime.restore_transition_observations(
                    load_transition_profile(
                        profile_state_directory,
                        component_instance_id=component,
                        budget_domain=runtime.get_budget_domain(),
                    )
                )
            runtimes.append(runtime)
        return SharedWeightRuntimeSet(
            tuple(runtimes), tuple(readers), readiness_probes
        )
    except Exception:
        for reader in readers:
            reader.close()
        for probe in readiness_probes.values():
            probe.close()
        raise
