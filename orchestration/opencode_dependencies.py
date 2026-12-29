"""Optional immutable offline Python packages for real OpenCode tool calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "opencode.offline-python-dependencies.v1"
CONTAINER_ROOT = "/opt/opencode-wheelhouse"


def verify_wheelhouse(root: str | Path) -> dict:
    """Verify the exact package set before it is used in a timed experiment."""
    root = Path(root).resolve(strict=True)
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported offline dependency manifest")
    wheels = manifest.get("wheels")
    if not isinstance(wheels, dict) or not wheels:
        raise ValueError("offline dependency manifest must contain package hashes")
    directory = root / "wheels"
    actual = {p.name for p in directory.iterdir()}
    if actual != set(wheels):
        raise ValueError("offline package inventory differs from manifest")
    for name, expected in wheels.items():
        path = directory / name
        if Path(name).name != name or not name.endswith(".whl") or path.is_symlink() or not path.is_file():
            raise ValueError("offline package must be a regular wheel file")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"offline package hash mismatch: {name}")
    return {"schema": SCHEMA, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "wheel_count": len(wheels), "wheels": wheels}


def docker_wheelhouse_args(root: str | Path) -> list[str]:
    """Bind verified files read-only; keep task install commands unchanged."""
    root = Path(root).resolve(strict=True)
    verify_wheelhouse(root)
    if "," in str(root):
        raise ValueError("offline dependency path cannot contain a Docker mount separator")
    return ["--mount", f"type=bind,src={root},dst={CONTAINER_ROOT},readonly",
            "--env", "PIP_NO_INDEX=1",
            "--env", f"PIP_FIND_LINKS={CONTAINER_ROOT}/wheels",
            "--env", "PIP_DISABLE_PIP_VERSION_CHECK=1"]


def qualified_wheelhouse(root: str | Path, task_ids: list[str]) -> dict:
    """Reject a benchmark population whose task images were not qualified."""
    root = Path(root).resolve(strict=True)
    identity = verify_wheelhouse(root)
    validation_bytes = (root / "validation.json").read_bytes()
    validation = json.loads(validation_bytes)
    if validation.get("status") != "PASSED" or validation.get("offline_dependency_identity") != identity:
        raise ValueError("offline dependencies do not match a passed container qualification")
    cases = validation.get("cases", [])
    if not cases or any(row.get("passed") is not True or row.get("network_disconnected") is not True for row in cases):
        raise ValueError("offline dependency qualification is incomplete")
    qualified = {row["task"] for row in cases}
    missing = set(task_ids) - qualified
    if missing:
        raise ValueError("offline dependencies not qualified for tasks: " + ", ".join(sorted(missing)))
    return {**identity, "qualification_sha256": hashlib.sha256(validation_bytes).hexdigest(),
            "qualified_tasks": sorted(qualified)}
