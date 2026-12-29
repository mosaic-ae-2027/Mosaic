import pytest

from ams.effects import (
    ProgramEffectCompilerError,
    compile_component_may_call_effects,
)


DECLARATION = {
    "schema_version": "ame.program-effects.v1",
    "effects": [
        {
            "op": "MAY_CALL",
            "source_role": "lead",
            "target_roles": ["investigator", "planner", "reviewer"],
        }
    ],
}


def test_role_calls_collapse_to_one_component_effect():
    effects = compile_component_may_call_effects(
        DECLARATION,
        role_to_component={
            "lead": "parent",
            "investigator": "child",
            "planner": "child",
            "reviewer": "child",
        },
    )
    assert len(effects) == 1
    assert effects[0].source_component_id == "parent"
    assert effects[0].target_component_ids == ("child",)
    public = effects[0].to_mapping()
    assert public["source_role_names_exposed"] is False
    assert "lead" not in str(public)


def test_missing_role_route_is_rejected():
    with pytest.raises(ProgramEffectCompilerError):
        compile_component_may_call_effects(
            DECLARATION,
            role_to_component={"lead": "parent", "investigator": "child"},
        )
