import hashlib
import json

import pytest

from orchestration.opencode_dependencies import SCHEMA, docker_wheelhouse_args, verify_wheelhouse


def fixture_bundle(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel = wheels / "example-1.0-py3-none-any.whl"
    wheel.write_bytes(b"test wheel bytes")
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": SCHEMA, "wheels": {
        wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest()}}))
    return tmp_path, wheel


def test_inventory_digest_and_readonly_install_environment(tmp_path):
    root, _ = fixture_bundle(tmp_path)
    identity = verify_wheelhouse(root)
    assert identity["wheel_count"] == 1
    args = docker_wheelhouse_args(root)
    assert f"type=bind,src={root},dst=/opt/opencode-wheelhouse,readonly" in args
    assert "PIP_NO_INDEX=1" in args
    assert "PIP_FIND_LINKS=/opt/opencode-wheelhouse/wheels" in args


def test_changed_package_is_rejected(tmp_path):
    root, wheel = fixture_bundle(tmp_path)
    wheel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_wheelhouse(root)


def test_extra_candidate_version_is_rejected(tmp_path):
    root, wheel = fixture_bundle(tmp_path)
    (wheel.parent / "example-2.0-py3-none-any.whl").write_bytes(b"additional version")
    with pytest.raises(ValueError, match="inventory"):
        verify_wheelhouse(root)


def test_missing_package_is_rejected(tmp_path):
    root, wheel = fixture_bundle(tmp_path)
    wheel.unlink()
    with pytest.raises(ValueError, match="inventory"):
        verify_wheelhouse(root)


def test_unqualified_full_task_population_is_rejected(tmp_path):
    from orchestration.opencode_dependencies import qualified_wheelhouse
    root, _ = fixture_bundle(tmp_path)
    (root / "validation.json").write_text(json.dumps({"status": "PASSED",
        "offline_dependency_identity": verify_wheelhouse(root),
        "cases": [{"task": "repo__short-1", "passed": True, "network_disconnected": True}]}))
    assert qualified_wheelhouse(root, ["repo__short-1"])["qualified_tasks"] == ["repo__short-1"]
    with pytest.raises(ValueError, match="not qualified"):
        qualified_wheelhouse(root, ["repo__short-1", "repo__full-2"])


def test_validation_for_another_manifest_is_rejected(tmp_path):
    from orchestration.opencode_dependencies import qualified_wheelhouse
    root, _ = fixture_bundle(tmp_path)
    (root / "validation.json").write_text(json.dumps({"status": "PASSED",
        "offline_dependency_identity": {"manifest_sha256": "another-manifest"}, "cases": []}))
    with pytest.raises(ValueError, match="do not match"):
        qualified_wheelhouse(root, ["repo__short-1"])
