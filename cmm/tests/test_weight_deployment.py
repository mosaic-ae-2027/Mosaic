import json

import pytest

from cmm.weight_deployment import (
    SharedWeightDeploymentError,
    load_shared_weight_deployment,
)


def test_deployment_has_no_component_kind_or_native_policy(tmp_path):
    path = tmp_path / "components.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "ame.shared-weight-cmm-deployment.v1",
                "components": [
                    {
                        "component_instance_id": "opaque-a",
                        "summary_base_url": "unix:/tmp/a.sock",
                        "summary_path": "/summary",
                        "profile": {"physical_rate_lower": 0.1},
                    }
                ],
            }
        )
    )

    rows = load_shared_weight_deployment(path)

    assert rows[0]["component_instance_id"] == "opaque-a"
    assert "kind" not in rows[0]
    assert "model" not in rows[0]


def test_deployment_rejects_duplicate_component_identity(tmp_path):
    path = tmp_path / "components.json"
    row = {
        "component_instance_id": "same",
        "summary_base_url": "http://127.0.0.1:1",
        "summary_path": "/summary",
        "profile": {},
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": "ame.shared-weight-cmm-deployment.v1",
                "components": [row, row],
            }
        )
    )
    with pytest.raises(SharedWeightDeploymentError):
        load_shared_weight_deployment(path)
