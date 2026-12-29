import json

import pytest

from gmm.semantic import (
    SemanticProjectionError,
    compile_prefix_semantic_projection,
)


def _bindings(child_count=2):
    return {
        "llm:parent:kv": [
            {
                "root_id": "root-a",
                "application_continuation_id": "parent-a",
                "backend_session_id": "backend-parent-a",
                "application_role": "swe-lead",
                "parent_application_continuation_id": None,
                "materialized_request_count": 3,
            },
            {
                "root_id": "root-b",
                "application_continuation_id": "parent-b",
                "backend_session_id": "backend-parent-b",
                "application_role": "swe-lead",
                "parent_application_continuation_id": None,
                "materialized_request_count": 4,
            },
        ],
        "llm:child:kv": [
            {
                "root_id": "root-a",
                "application_continuation_id": "child-a",
                "backend_session_id": "backend-child-a",
                "application_role": "investigator",
                "parent_application_continuation_id": "parent-a",
                "materialized_request_count": child_count,
            },
            {
                "root_id": "root-b",
                "application_continuation_id": "child-b",
                "backend_session_id": "backend-child-b",
                "application_role": "investigator",
                "parent_application_continuation_id": "parent-b",
                "materialized_request_count": child_count,
            },
        ],
    }


def test_projection_preserves_roots_and_parent_child_exposure_without_ids():
    projection = compile_prefix_semantic_projection(
        _bindings(),
        root_weights={"root-a": 1.0, "root-b": 2.0},
        current_event={
            "application_role": "investigator",
            "target_component_id": "llm:child:kv",
            "continuation_request_ordinal": 2,
            "has_parent_application": True,
            "message_count": 8,
        },
    )
    value = projection.to_mapping()

    assert value["aggregate"]["open_root_count"] == 2
    assert value["aggregate"]["root_weight_sum"] == 3.0
    assert value["aggregate"]["live_parent_child_edge_count"] == 2
    assert value["components"]["llm:parent:kv"][
        "suspended_parent_continuation_count"
    ] == 2
    assert value["components"]["llm:child:kv"]["exposed_root_weight_sum"] == 3.0
    assert len(value["root_cohorts"]) == 2
    serialized = json.dumps(value, sort_keys=True)
    for raw_id in (
        "root-a",
        "root-b",
        "parent-a",
        "child-a",
        "backend-child-a",
    ):
        assert raw_id not in serialized


def test_semantic_digest_changes_with_prefix_but_not_runtime_identity():
    left = compile_prefix_semantic_projection(
        _bindings(child_count=2),
        root_weights={"root-a": 1.0, "root-b": 1.0},
    )
    renamed = json.loads(json.dumps(_bindings(child_count=2)))
    replacements = {
        "root-a": "root-x",
        "root-b": "root-y",
        "parent-a": "parent-x",
        "parent-b": "parent-y",
        "child-a": "child-x",
        "child-b": "child-y",
        "backend-parent-a": "backend-parent-x",
        "backend-parent-b": "backend-parent-y",
        "backend-child-a": "backend-child-x",
        "backend-child-b": "backend-child-y",
    }
    for rows in renamed.values():
        for row in rows:
            for field, value in list(row.items()):
                if value in replacements:
                    row[field] = replacements[value]
    right = compile_prefix_semantic_projection(
        renamed,
        root_weights={"root-x": 1.0, "root-y": 1.0},
    )
    later = compile_prefix_semantic_projection(
        _bindings(child_count=5),
        root_weights={"root-a": 1.0, "root-b": 1.0},
    )

    assert left.semantic_digest == right.semantic_digest
    assert left.identity_preimage_digest != right.identity_preimage_digest
    assert left.semantic_digest != later.semantic_digest


def test_projection_rejects_oracle_fields_and_missing_live_parent():
    with pytest.raises(SemanticProjectionError, match="unapproved fields"):
        compile_prefix_semantic_projection(
            _bindings(),
            root_weights={"root-a": 1.0, "root-b": 1.0},
            current_event={"future_request_count": 10},
        )

    missing_parent = _bindings()
    missing_parent["llm:parent:kv"] = missing_parent["llm:parent:kv"][1:]
    with pytest.raises(SemanticProjectionError, match="live parent binding"):
        compile_prefix_semantic_projection(
            missing_parent,
            root_weights={"root-a": 1.0, "root-b": 1.0},
        )
