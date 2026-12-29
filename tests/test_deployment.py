import hashlib
import json
from pathlib import Path

from orchestration.deployment import resolve_deployment


def _model(tmp_path: Path, name: str, payload: bytes) -> Path:
    model = tmp_path / name
    model.mkdir()
    (model / "config.json").write_bytes(payload)
    return model


def test_deployment_is_selected_by_model_config_not_path_name(tmp_path: Path) -> None:
    parent = _model(tmp_path, "renamed-parent", b'{"layers": 8}')
    child = _model(tmp_path, "renamed-child", b'{"layers": 4}')
    registry = tmp_path / "deployments.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "ours.model-pair-deployments.v1",
                "deployments": [
                    {
                        "parent_config_sha256": hashlib.sha256(
                            (parent / "config.json").read_bytes()
                        ).hexdigest(),
                        "child_config_sha256": hashlib.sha256(
                            (child / "config.json").read_bytes()
                        ).hexdigest(),
                        "engine_config": "engine.json",
                        "default_pool_gib": 45,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    deployment = resolve_deployment(
        parent_model=parent, child_model=child, registry=registry
    )

    assert deployment is not None
    assert deployment["default_pool_gib"] == 45
    assert deployment["engine_config"] == str(
        (Path(__file__).resolve().parents[1] / "engine.json").resolve()
    )


def test_unregistered_pair_has_no_implicit_budget(tmp_path: Path) -> None:
    parent = _model(tmp_path, "parent", b"parent")
    child = _model(tmp_path, "child", b"child")
    registry = tmp_path / "deployments.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "ours.model-pair-deployments.v1",
                "deployments": [],
            }
        ),
        encoding="utf-8",
    )

    assert (
        resolve_deployment(
            parent_model=parent, child_model=child, registry=registry
        )
        is None
    )
