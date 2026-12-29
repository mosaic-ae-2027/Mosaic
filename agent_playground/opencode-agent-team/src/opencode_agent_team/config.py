from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MAIN_MODEL = "deepseek-v4-pro"
DEFAULT_SUBAGENT_MODEL = "deepseek-v4-flash"
# Backward-compatible default used by the standalone smoke command.
DEFAULT_MODEL = DEFAULT_MAIN_MODEL
DEFAULT_BASE_URL = "https://api.example.com/maas/v1"
OPENCODE_VERSION = "1.18.5"


@dataclass(frozen=True)
class Role:
    name: str
    model: str
    prompt: str
    description: str
    steps: int
    can_edit: bool = False


@dataclass
class TeamConfig:
    provider_id: str = "benchmark"
    lead_model: str = DEFAULT_MAIN_MODEL
    investigator_model: str = DEFAULT_SUBAGENT_MODEL
    planner_model: str = DEFAULT_SUBAGENT_MODEL
    reviewer_model: str = DEFAULT_SUBAGENT_MODEL
    lead_steps: int = 100
    subagent_steps: int = 50
    extra_models: list[str] = field(default_factory=list)

    def roles(self) -> list[Role]:
        return [
            Role(
                "swe-lead",
                self.lead_model,
                (
                    "You are the lead SWE-bench engineer. Work only in the checked-out repository. "
                    "First delegate repository diagnosis to investigator and a repair plan to patch-planner. "
                    "Then implement the smallest correct fix yourself, run focused tests, delegate the final "
                    "diff to reviewer, address valid review findings, and finish. You alone may edit files. "
                    "Never modify tests to make them pass. Do not merely describe a patch: apply it."
                ),
                "Lead engineer: delegates analysis, owns edits and tests, and integrates review.",
                self.lead_steps,
                True,
            ),
            Role(
                "investigator",
                self.investigator_model,
                (
                    "Investigate the delegated SWE-bench issue. Read relevant code and tests, reproduce when "
                    "useful, identify the root cause, and report concrete file/symbol evidence. Do not edit."
                ),
                "Read-only investigator for root-cause analysis and repository evidence.",
                self.subagent_steps,
            ),
            Role(
                "patch-planner",
                self.planner_model,
                (
                    "Independently inspect the delegated issue and propose a minimal repair and focused test "
                    "plan. Call out compatibility risks and likely hidden-test expectations. Do not edit."
                ),
                "Read-only repair planner and hidden-test risk analyst.",
                self.subagent_steps,
            ),
            Role(
                "reviewer",
                self.reviewer_model,
                (
                    "Review the current git diff and relevant code for correctness, regressions, missing edge "
                    "cases, and test adequacy. Run focused read-only checks if useful. Return prioritized, "
                    "actionable findings; say explicitly when no blocking issue remains. Do not edit."
                ),
                "Read-only final patch reviewer.",
                self.subagent_steps,
            ),
        ]

    def model_ids(self) -> list[str]:
        return sorted({role.model for role in self.roles()} | set(self.extra_models))


def build_opencode_config(team: TeamConfig, proxy_base_url: str) -> dict[str, Any]:
    models = {
        model: {
            "name": model,
            "tool_call": True,
            "limit": {"context": 131072, "output": 16384},
        }
        for model in team.model_ids()
    }
    agents: dict[str, Any] = {}
    for role in team.roles():
        permission: dict[str, Any] = {
            "*": "allow",
            "question": "deny",
            "external_directory": "deny",
        }
        if not role.can_edit:
            read_only_bash_prefixes = (
                "git diff",
                "git status",
                "git log",
                "git show",
                "pytest",
                "python -m pytest",
                "python3 -m pytest",
            )
            bash_permission = {"*": "deny"}
            for prefix in read_only_bash_prefixes:
                bash_permission[f"{prefix}*"] = "allow"
                # OpenCode agents naturally qualify commands with the task's
                # working directory. Keep the same read-only allowlist after
                # that fixed directory prefix instead of rejecting the call
                # and inviting a tool-denial retry loop.
                bash_permission[f"cd /testbed && {prefix}*"] = "allow"
            permission |= {
                "edit": "deny",
                "task": "deny",
                "todowrite": "deny",
                "bash": bash_permission,
            }
        else:
            permission["task"] = {
                "*": "deny",
                "investigator": "allow",
                "patch-planner": "allow",
                "reviewer": "allow",
            }
        agents[role.name] = {
            "description": role.description,
            "mode": "primary" if role.can_edit else "subagent",
            "model": f"{team.provider_id}/{role.model}",
            "prompt": role.prompt,
            "steps": role.steps,
            "permission": permission,
            # @ai-sdk/openai-compatible forwards unknown provider options. The recording
            # proxy removes this marker before forwarding it to the real inference API.
            "options": {"opencode_role": role.name},
        }
    return {
        "$schema": "https://opencode.ai/config.json",
        "default_agent": "swe-lead",
        "share": "disabled",
        "autoupdate": False,
        "provider": {
            team.provider_id: {
                "name": "SWE-bench recording proxy",
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": proxy_base_url.rstrip("/") + "/v1",
                    "apiKey": "{env:AGENT_TEAM_API_KEY}",
                    "includeUsage": True,
                },
                "models": models,
            }
        },
        "agent": agents,
    }


def load_json_object(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value
