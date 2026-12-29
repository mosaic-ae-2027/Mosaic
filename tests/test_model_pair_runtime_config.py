import json
from pathlib import Path

from orchestration.build_contract import build
from orchestration.initialize_pool import model_geometry
from orchestration.validate_recovery import validate_bindings


REPO = Path(__file__).resolve().parents[1]


def test_qwen14b_4b_geometry_is_derived_from_live_configs():
    parent = model_geometry(Path("/opt/mosaic-ae/models/Qwen3-14B"), role="parent")
    child = model_geometry(Path("/opt/mosaic-ae/models/Qwen3-4B"), role="child")
    assert parent["page_group_bytes"] == 160 * 1024**2
    assert child["page_group_bytes"] == 144 * 1024**2
    assert parent["tokens_per_page_group"] == child["tokens_per_page_group"] == 1024


def test_qwen8b_4b_geometry_and_recovery_profiles_are_compatible():
    parent = model_geometry(Path("/opt/mosaic-ae/models/Qwen3-8B"), role="parent")
    child = model_geometry(Path("/opt/mosaic-ae/models/Qwen3-4B"), role="child")
    assert parent["page_group_bytes"] == child["page_group_bytes"] == 144 * 1024**2
    assert parent["tokens_per_page_group"] == child["tokens_per_page_group"] == 1024

    result = validate_bindings(
        (
            (
                "opencode-parent-qwen3-8b",
                Path("/opt/mosaic-ae/models/Qwen3-8B"),
                REPO
                / "results/ame_phase1/"
                "opencode_qwen8b_4b_v14_parent_recovery_envelope_r0_20260811.json",
            ),
            (
                "opencode-child-qwen3-4b",
                Path("/opt/mosaic-ae/models/Qwen3-4B"),
                REPO
                / "results/ame_phase1/"
                "opencode_qwen8b_4b_v14_child_recovery_envelope_r0_20260811.json",
            ),
        )
    )
    assert result["status"] == "RECOVERY_PROFILES_ADMITTED"
    assert result["initial_expected_cost_mode"] == "MECHANISM_PRIOR_ONLY"
    assert result["runtime_residual_correction_prior_ready"] is True
    assert result["runtime_recovery_observation_source_attached"] is False


def test_qwen8b_4b_contract_preserves_48gib_pool(tmp_path: Path):
    output = tmp_path / "contract.json"
    value = build(
        parent_model=Path("/opt/mosaic-ae/models/Qwen3-8B"),
        child_model=Path("/opt/mosaic-ae/models/Qwen3-4B"),
        parent_ipc="parent-ipc",
        child_ipc="child-ipc",
        parent_component_id="opencode-parent-qwen3-8b",
        child_component_id="opencode-child-qwen3-4b",
        engine_config=Path(
            "agent_playground/opencode-agent-team/configs/prestarted-qwen-8b-4b-ame.json"
        ),
        pool_budget_bytes=48 * 1024**3,
        reserve_bytes=0,
        output=output,
    )
    assert sum(value["runtime_pool"]["component_budgets"].values()) + value[
        "runtime_pool"
    ]["reserve_bytes"] == 48 * 1024**3
    assert value["budget_geometry"]["parent"]["page_group_bytes"] == value[
        "budget_geometry"
    ]["child"]["page_group_bytes"]


def test_runtime_contract_preserves_54gib_pool_with_alignment_reserve(tmp_path: Path):
    output = tmp_path / "contract.json"
    build(
        parent_model=Path("/opt/mosaic-ae/models/Qwen3-14B"),
        child_model=Path("/opt/mosaic-ae/models/Qwen3-4B"),
        parent_ipc="parent-ipc",
        child_ipc="child-ipc",
        parent_component_id="parent-14b",
        child_component_id="child-4b",
        engine_config=Path("agent_playground/opencode-agent-team/configs/prestarted-qwen-14b-4b.json"),
        pool_budget_bytes=54 * 1024**3,
        reserve_bytes=0,
        output=output,
    )
    value = json.loads(output.read_text(encoding="utf-8"))
    runtime_pool = value["runtime_pool"]
    assert sum(runtime_pool["component_budgets"].values()) + runtime_pool["reserve_bytes"] == 54 * 1024**3
    assert runtime_pool["reserve_bytes"] == 272 * 1024**2
    assert value["claim_boundary"]["component_native_state_exposed_to_gmm"] is False


def test_heterogeneous_candidates_use_reserve_instead_of_lcm_exchange(tmp_path: Path):
    output = tmp_path / "contract.json"
    value = build(
        parent_model=Path("/opt/mosaic-ae/models/Qwen3-14B"),
        child_model=Path("/opt/mosaic-ae/models/Qwen3-4B"),
        parent_ipc="parent-ipc",
        child_ipc="child-ipc",
        parent_component_id="parent-14b",
        child_component_id="child-4b",
        engine_config=Path(
            "agent_playground/opencode-agent-team/configs/prestarted-qwen-14b-4b.json"
        ),
        pool_budget_bytes=36 * 1024**3,
        reserve_bytes=0,
        output=output,
    )
    calibration = value["phase_0_initialization_calibration"]
    initial = calibration["initialization"]
    directed = calibration["reserve_aware_directed_candidates"]
    assert directed["parentward"]["parent_budget_bytes"] - initial["parent_budget_bytes"] == 160 * 1024**2
    assert initial["child_budget_bytes"] - directed["parentward"]["child_budget_bytes"] == 144 * 1024**2
    assert directed["parentward"]["reserve_bytes"] == 64 * 1024**2
    for candidate in directed.values():
        assert (
            candidate["parent_budget_bytes"]
            + candidate["child_budget_bytes"]
            + candidate["reserve_bytes"]
            <= 36 * 1024**3
        )
