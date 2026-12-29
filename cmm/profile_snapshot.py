"""Immutable, deployment-bound snapshots of component-local CMM profiles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence


DESCRIPTOR_SCHEMA = "ams.cmm-profile-deployment.v1"
SNAPSHOT_SCHEMA = "ams.cmm-profile-snapshot.v1"
DESCRIPTOR_FILE = "deployment.json"
SNAPSHOT_FILE = "snapshot.json"


class ComponentProfileSnapshotError(ValueError):
    pass


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as exc:
        raise ComponentProfileSnapshotError(
            "profile metadata must be finite canonical JSON"
        ) from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: str | Path) -> Mapping[str, Any]:
    root = Path(path).resolve(strict=True)
    if root.is_file():
        stat = root.stat()
        result: dict[str, Any] = {
            "kind": "FILE",
            "path": str(root),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
        # Configuration and manifests are cheap enough to bind by content.
        # Large model/index payloads are bound by resolved path, size, and
        # mtime so snapshot construction never hashes hundreds of GiB.
        if stat.st_size <= 8 * 1024 * 1024:
            result["sha256"] = _sha256_file(root)
        return result
    if not root.is_dir():
        raise ComponentProfileSnapshotError(
            f"deployment artifact is neither file nor directory: {root}"
        )
    rows = []
    for item in sorted(value for value in root.rglob("*") if value.is_file()):
        stat = item.stat()
        rows.append(
            {
                "relative_path": str(item.relative_to(root)),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    return {
        "kind": "DIRECTORY",
        "path": str(root),
        "file_count": len(rows),
        "manifest_sha256": _sha256_bytes(_canonical(rows)),
    }


def build_deployment_descriptor(
    *,
    identities: Mapping[str, str | int | float | bool],
    artifacts: Mapping[str, str | Path],
    hardware: Sequence[Mapping[str, Any]] = (),
) -> Mapping[str, Any]:
    """Build the immutable preimage used to admit a warm-start profile."""

    normalized_identities = {
        str(key): value for key, value in sorted(identities.items())
    }
    normalized_artifacts = {
        str(key): _artifact_identity(value)
        for key, value in sorted(artifacts.items())
    }
    rows = tuple(dict(row) for row in hardware)
    return {
        "schema_version": DESCRIPTOR_SCHEMA,
        "identities": normalized_identities,
        "artifacts": normalized_artifacts,
        "hardware": sorted(rows, key=lambda row: _canonical(row)),
    }


def deployment_fingerprint(descriptor: Mapping[str, Any]) -> str:
    if descriptor.get("schema_version") != DESCRIPTOR_SCHEMA:
        raise ComponentProfileSnapshotError(
            "unsupported profile deployment descriptor"
        )
    return _sha256_bytes(_canonical(descriptor))


def write_deployment_descriptor(
    path: str | Path, descriptor: Mapping[str, Any]
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **dict(descriptor),
        "deployment_fingerprint": deployment_fingerprint(descriptor),
    }
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def load_deployment_descriptor(path: str | Path) -> Mapping[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ComponentProfileSnapshotError(
            "profile deployment descriptor is malformed"
        )
    raw = {key: item for key, item in value.items() if key != "deployment_fingerprint"}
    fingerprint = deployment_fingerprint(raw)
    if value.get("deployment_fingerprint") != fingerprint:
        raise ComponentProfileSnapshotError(
            "profile deployment fingerprint is invalid"
        )
    return dict(value)


def _profile_files(directory: Path) -> tuple[Path, ...]:
    rows = tuple(
        sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.name.endswith("-profile.json")
        )
    )
    if not rows:
        raise ComponentProfileSnapshotError("component profile directory is empty")
    for path in rows:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping) or not str(
            value.get("component_instance_id") or ""
        ):
            raise ComponentProfileSnapshotError(
                f"component profile is malformed: {path}"
            )
    return rows


def freeze_profile_snapshot(
    *,
    profile_directory: str | Path,
    deployment_descriptor_path: str | Path,
    output_directory: str | Path,
) -> Path:
    """Create one immutable snapshot; existing destinations are rejected."""

    source = Path(profile_directory)
    descriptor_path = Path(deployment_descriptor_path)
    descriptor = load_deployment_descriptor(descriptor_path)
    target = Path(output_directory)
    if target.exists():
        raise ComponentProfileSnapshotError(
            f"profile snapshot already exists: {target}"
        )
    profiles = _profile_files(source)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    shutil.copy2(descriptor_path, temporary / DESCRIPTOR_FILE)
    file_rows = {}
    for profile in profiles:
        destination = temporary / profile.name
        shutil.copy2(profile, destination)
        file_rows[profile.name] = {
            "size_bytes": destination.stat().st_size,
            "sha256": _sha256_file(destination),
        }
    manifest = {
        "schema_version": SNAPSHOT_SCHEMA,
        "deployment_fingerprint": descriptor["deployment_fingerprint"],
        "profile_files": file_rows,
    }
    (temporary / SNAPSHOT_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def _portable_deployment_equivalent(
    frozen: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    """Allow staged AE copies whose mount path, mtime, or driver patch differs."""

    if frozen.get("schema_version") != DESCRIPTOR_SCHEMA:
        return False
    if current.get("schema_version") != DESCRIPTOR_SCHEMA:
        return False
    if frozen.get("identities") != current.get("identities"):
        return False
    frozen_hw = [
        (row.get("logical_device_index"), row.get("product"))
        for row in frozen.get("hardware", ())
    ]
    current_hw = [
        (row.get("logical_device_index"), row.get("product"))
        for row in current.get("hardware", ())
    ]
    if frozen_hw != current_hw:
        return False
    frozen_art = frozen.get("artifacts")
    current_art = current.get("artifacts")
    if not isinstance(frozen_art, Mapping) or not isinstance(current_art, Mapping):
        return False
    if set(frozen_art) != set(current_art):
        return False
    for key, f_meta in frozen_art.items():
        c_meta = current_art[key]
        if not isinstance(f_meta, Mapping) or not isinstance(c_meta, Mapping):
            return False
        if f_meta.get("kind") != c_meta.get("kind"):
            return False
        if f_meta.get("kind") == "FILE":
            if f_meta.get("size_bytes") != c_meta.get("size_bytes"):
                return False
            if "sha256" in f_meta and f_meta.get("sha256") != c_meta.get("sha256"):
                return False
    return True


def restore_profile_snapshot(
    *,
    snapshot_directory: str | Path,
    deployment_descriptor_path: str | Path,
    output_directory: str | Path,
) -> tuple[Path, ...]:
    """Verify deployment identity and copy an immutable seed into one run."""

    snapshot = Path(snapshot_directory)
    current = load_deployment_descriptor(deployment_descriptor_path)
    frozen = load_deployment_descriptor(snapshot / DESCRIPTOR_FILE)
    manifest = json.loads((snapshot / SNAPSHOT_FILE).read_text(encoding="utf-8"))
    expected = current["deployment_fingerprint"]
    frozen_fp = frozen.get("deployment_fingerprint")
    exact_match = (
        manifest.get("deployment_fingerprint") == expected
        and frozen_fp == expected
    )
    portable_match = (
        manifest.get("deployment_fingerprint") == frozen_fp
        and _portable_deployment_equivalent(frozen, current)
    )
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != SNAPSHOT_SCHEMA
        or not (exact_match or portable_match)
    ):
        raise ComponentProfileSnapshotError(
            "profile snapshot belongs to a different deployment"
        )
    rows = manifest.get("profile_files")
    if not isinstance(rows, Mapping) or not rows:
        raise ComponentProfileSnapshotError("profile snapshot has no files")
    target = Path(output_directory)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ComponentProfileSnapshotError(
            "profile seed destination must be empty"
        )
    restored = []
    for name, metadata in sorted(rows.items()):
        source = snapshot / str(name)
        if (
            not isinstance(metadata, Mapping)
            or int(metadata.get("size_bytes", -1)) != source.stat().st_size
            or metadata.get("sha256") != _sha256_file(source)
        ):
            raise ComponentProfileSnapshotError(
                f"profile snapshot file failed verification: {name}"
            )
        destination = target / str(name)
        shutil.copy2(source, destination)
        restored.append(destination)
    return tuple(restored)
