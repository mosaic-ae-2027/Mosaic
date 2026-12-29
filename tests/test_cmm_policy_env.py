import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
POLICY_ENV = REPO / "scripts" / "kvcached_cmm_policy_env.sh"
FIELDS = (
    "CMM_POLICY",
    "SGLANG_SCHEDULE_POLICY",
    "AME_SEMANTIC_RETENTION_ENABLE",
    "KVCACHED_PATCH_FEATURES",
    "KVCACHED_PATCH_FEATURES_EXTRA",
    "KVCACHED_SGLANG_ADMISSION_ENABLE",
    "KVCACHED_SGLANG_CMM_PREFILL_BUDGET",
    "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET",
    "KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT",
    "KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE",
    "KVCACHED_SGLANG_SCHEDULE_AGING",
    "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY",
    "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE",
)


def _policy(policy: str, **overrides: str) -> dict[str, str]:
    command = "source \"$POLICY_ENV\"; printf '%s\\0' " + " ".join(
        f'"${{{field}}}"' for field in FIELDS
    )
    env = {
        "PATH": os.environ["PATH"],
        "SCRIPT_DIR": str(REPO / "scripts"),
        "POLICY_ENV": str(POLICY_ENV),
        "CMM_POLICY": policy,
        **overrides,
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", command],
        env=env,
        check=True,
        capture_output=True,
    )
    values = result.stdout.decode().split("\0")[:-1]
    return dict(zip(FIELDS, values, strict=True))


def test_full_policy_keeps_the_existing_session_cmm_defaults():
    values = _policy("FULL")

    assert values == {
        "CMM_POLICY": "FULL",
        "SGLANG_SCHEDULE_POLICY": "session",
        "AME_SEMANTIC_RETENTION_ENABLE": "1",
        "KVCACHED_PATCH_FEATURES": "elastic_memory,shrink,session,observability",
        "KVCACHED_PATCH_FEATURES_EXTRA": "ame_budget_terminal,ame_state_stamp",
        "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
        "KVCACHED_SGLANG_CMM_PREFILL_BUDGET": "1",
        "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
        "KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT": "true",
        "KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE": "true",
        "KVCACHED_SGLANG_SCHEDULE_AGING": "true",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "true",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE": "true",
    }


def test_native_policy_retains_provider_features_without_local_cmm_policy():
    values = _policy(
        "NATIVE",
        KVCACHED_PATCH_FEATURES="session",
        KVCACHED_PATCH_FEATURES_EXTRA="ame_semantic_retention",
        KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT="true",
        KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE="true",
        KVCACHED_SGLANG_SCHEDULE_AGING="true",
        KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY="true",
        KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE="true",
    )

    assert values == {
        "CMM_POLICY": "NATIVE",
        "SGLANG_SCHEDULE_POLICY": "lpm",
        "AME_SEMANTIC_RETENTION_ENABLE": "0",
        "KVCACHED_PATCH_FEATURES": (
            "elastic_memory,shrink,session_ownership,observability"
        ),
        "KVCACHED_PATCH_FEATURES_EXTRA": "ame_budget_terminal,ame_state_stamp",
        "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
        "KVCACHED_SGLANG_CMM_PREFILL_BUDGET": "1",
        "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
        "KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT": "false",
        "KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE": "false",
        "KVCACHED_SGLANG_SCHEDULE_AGING": "false",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "false",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE": "false",
    }


def test_os_policy_keeps_only_cache_locality_aging_and_budget_adapter():
    values = _policy("OS")

    assert values == {
        "CMM_POLICY": "OS",
        "SGLANG_SCHEDULE_POLICY": "session",
        "AME_SEMANTIC_RETENTION_ENABLE": "0",
        "KVCACHED_PATCH_FEATURES": (
            "elastic_memory,shrink,session_scheduling,observability"
        ),
        "KVCACHED_PATCH_FEATURES_EXTRA": "ame_budget_terminal,ame_state_stamp",
        "KVCACHED_SGLANG_ADMISSION_ENABLE": "false",
        "KVCACHED_SGLANG_CMM_PREFILL_BUDGET": "1",
        "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
        "KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT": "false",
        "KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE": "false",
        "KVCACHED_SGLANG_SCHEDULE_AGING": "true",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "false",
        "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_FUTURE_RESERVE": "false",
    }
