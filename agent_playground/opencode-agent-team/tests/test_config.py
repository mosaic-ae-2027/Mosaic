from opencode_agent_team.config import TeamConfig, build_opencode_config


def test_each_role_has_an_independent_model_and_subagents_are_read_only():
    team = TeamConfig(
        lead_model="lead",
        investigator_model="investigator",
        planner_model="planner",
        reviewer_model="reviewer",
    )
    config = build_opencode_config(team, "http://proxy:1234")

    assert set(config["provider"]["benchmark"]["models"]) == {"lead", "investigator", "planner", "reviewer"}
    assert config["agent"]["swe-lead"]["model"] == "benchmark/lead"
    assert config["agent"]["investigator"]["model"] == "benchmark/investigator"
    assert config["agent"]["patch-planner"]["model"] == "benchmark/planner"
    assert config["agent"]["reviewer"]["model"] == "benchmark/reviewer"
    assert config["agent"]["swe-lead"]["permission"]["task"]["reviewer"] == "allow"
    assert next(iter(config["agent"]["swe-lead"]["permission"]["task"])) == "*"
    assert config["agent"]["reviewer"]["permission"]["edit"] == "deny"
    assert config["agent"]["reviewer"]["permission"]["bash"]["*"] == "deny"
    assert (
        config["agent"]["reviewer"]["permission"]["bash"]
        ["cd /testbed && python3 -m pytest*"]
        == "allow"
    )
    assert config["agent"]["reviewer"]["options"]["opencode_role"] == "reviewer"


def test_api_secret_is_an_environment_reference():
    config = build_opencode_config(TeamConfig(), "http://proxy")
    assert config["provider"]["benchmark"]["options"]["apiKey"] == "{env:AGENT_TEAM_API_KEY}"
