import json

import pytest

from cmm.profile_snapshot import (
    ComponentProfileSnapshotError,
    build_deployment_descriptor,
    freeze_profile_snapshot,
    restore_profile_snapshot,
    write_deployment_descriptor,
)


def _descriptor(tmp_path, *, model="model-a"):
    artifact = tmp_path / model
    artifact.mkdir(exist_ok=True)
    (artifact / "config.json").write_text('{"layers": 2}\n')
    return build_deployment_descriptor(
        identities={"component_set": "execution,embedder,index", "tp": 4},
        artifacts={"model": artifact},
        hardware=({"product": "test-gpu", "driver": "1"},),
    )


def _profile(directory, component="execution"):
    directory.mkdir(exist_ok=True)
    path = directory / "component-test.service-profile.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "ams.component-service-profile.v2",
                "component_instance_id": component,
                "observations": [],
            }
        )
    )
    return path


def test_snapshot_round_trip_is_deployment_bound_and_immutable(tmp_path):
    deployment = tmp_path / "deployment.json"
    write_deployment_descriptor(deployment, _descriptor(tmp_path))
    profiles = tmp_path / "profiles"
    source = _profile(profiles)
    snapshot = tmp_path / "snapshot"

    freeze_profile_snapshot(
        profile_directory=profiles,
        deployment_descriptor_path=deployment,
        output_directory=snapshot,
    )
    source.write_text("corrupted after freeze")
    restored = restore_profile_snapshot(
        snapshot_directory=snapshot,
        deployment_descriptor_path=deployment,
        output_directory=tmp_path / "restored",
    )

    assert len(restored) == 1
    assert json.loads(restored[0].read_text())["component_instance_id"] == "execution"
    with pytest.raises(ComponentProfileSnapshotError, match="already exists"):
        freeze_profile_snapshot(
            profile_directory=profiles,
            deployment_descriptor_path=deployment,
            output_directory=snapshot,
        )


def test_snapshot_rejects_a_different_deployment(tmp_path):
    deployment = tmp_path / "deployment.json"
    write_deployment_descriptor(deployment, _descriptor(tmp_path, model="model-a"))
    profiles = tmp_path / "profiles"
    _profile(profiles)
    snapshot = tmp_path / "snapshot"
    freeze_profile_snapshot(
        profile_directory=profiles,
        deployment_descriptor_path=deployment,
        output_directory=snapshot,
    )
    other = tmp_path / "other.json"
    write_deployment_descriptor(other, _descriptor(tmp_path, model="model-b"))

    with pytest.raises(ComponentProfileSnapshotError, match="different deployment"):
        restore_profile_snapshot(
            snapshot_directory=snapshot,
            deployment_descriptor_path=other,
            output_directory=tmp_path / "restored",
        )


def test_snapshot_rejects_profile_tampering(tmp_path):
    deployment = tmp_path / "deployment.json"
    write_deployment_descriptor(deployment, _descriptor(tmp_path))
    profiles = tmp_path / "profiles"
    source = _profile(profiles)
    snapshot = tmp_path / "snapshot"
    freeze_profile_snapshot(
        profile_directory=profiles,
        deployment_descriptor_path=deployment,
        output_directory=snapshot,
    )
    (snapshot / source.name).write_text("tampered")

    with pytest.raises(ComponentProfileSnapshotError, match="failed verification"):
        restore_profile_snapshot(
            snapshot_directory=snapshot,
            deployment_descriptor_path=deployment,
            output_directory=tmp_path / "restored",
        )
