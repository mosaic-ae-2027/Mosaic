#!/usr/bin/env python3
"""Resolve model-specific deployment inputs outside the GMM policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


REPO = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO / "orchestration/configs/model_pair_deployments.json"


class DeploymentConfigError(ValueError):
    pass


def _config_digest(model: Path) -> str:
    config = model.resolve() / "config.json"
    if not config.is_file():
        raise DeploymentConfigError(f"model config does not exist: {config}")
    return hashlib.sha256(config.read_bytes()).hexdigest()


def resolve_deployment(
    *, parent_model: Path, child_model: Path, registry: Path = DEFAULT_REGISTRY
) -> Mapping[str, Any] | None:
    payload = json.loads(registry.resolve().read_text(encoding="utf-8"))
    if payload.get("schema_version") != "ours.model-pair-deployments.v1":
        raise DeploymentConfigError("unexpected deployment registry schema")
    key = (_config_digest(parent_model), _config_digest(child_model))
    matches = [
        row
        for row in payload.get("deployments", ())
        if (
            row.get("parent_config_sha256"),
            row.get("child_config_sha256"),
        )
        == key
    ]
    if len(matches) > 1:
        raise DeploymentConfigError("duplicate model-pair deployment")
    if not matches:
        return None
    row = dict(matches[0])
    for field in (
        "engine_config",
        "parent_recovery_profile",
        "child_recovery_profile",
    ):
        if row.get(field):
            row[field] = str((REPO / str(row[field])).resolve())
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-model", type=Path, required=True)
    parser.add_argument("--child-model", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--lines",
        action="store_true",
        help="print fixed-order lines for the shell launchers",
    )
    args = parser.parse_args()
    row = resolve_deployment(
        parent_model=args.parent_model,
        child_model=args.child_model,
        registry=args.registry,
    )
    result = dict(row or {})
    if args.lines:
        print("1" if row is not None else "0")
        print(result.get("engine_config", ""))
        print(result.get("default_pool_gib", ""))
        print(result.get("parent_recovery_profile", ""))
        print(result.get("child_recovery_profile", ""))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
