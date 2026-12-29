from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from .backend import BackendLifecycle
from .config import DEFAULT_BASE_URL, DEFAULT_MODEL, TeamConfig, build_opencode_config
from .proxy import ProxySettings, RecordingProxy, TraceRecorder
from .replay import ReplayController
from .runner import locate_opencode


def main() -> int:
    parser = argparse.ArgumentParser(description="Real OpenCode/API multi-agent smoke test without Docker.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--api-key-env", default="API_KEY")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--opencode-bin")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False)
    key = os.getenv(args.api_key_env)
    if not key:
        raise SystemExit(f"missing {args.api_key_env}")
    opencode = locate_opencode(args.opencode_bin)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recorder = TraceRecorder(args.output_dir / "trace.json", "local-smoke")
    backend = BackendLifecycle("openai")
    settings = ProxySettings(args.base_url, key, backend, recorder, ReplayController(None), timeout=args.timeout)
    team = TeamConfig(
        lead_model=args.model,
        investigator_model=args.model,
        planner_model=args.model,
        reviewer_model=args.model,
        lead_steps=14,
        subagent_steps=5,
    )
    with tempfile.TemporaryDirectory(prefix="opencode-agent-team-smoke-") as directory:
        repo = Path(directory)
        (repo / "README.md").write_text("The arithmetic check says 2 + 2 = 5.\n")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=smoke",
                "-c",
                "user.email=smoke@example.invalid",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )
        with RecordingProxy(settings) as proxy:
            env = os.environ.copy()
            env["AGENT_TEAM_API_KEY"] = "proxy-local-key"
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(
                build_opencode_config(team, f"http://127.0.0.1:{proxy.port}"),
                ensure_ascii=False,
            )
            env["OPENCODE_DISABLE_AUTOUPDATE"] = "true"
            env["NO_PROXY"] = "127.0.0.1,localhost,host.docker.internal"
            env["no_proxy"] = env["NO_PROXY"]
            result = subprocess.run(
                [
                    str(opencode),
                    "run",
                    "--title=local-smoke",
                    "--format",
                    "json",
                    "--agent",
                    "swe-lead",
                    (
                        "Fix the arithmetic error in README.md. Follow the team workflow: delegate diagnosis "
                        "to investigator, planning to patch-planner, make the edit yourself, then delegate the "
                        "diff review to reviewer. Do not finish before all three delegates return."
                    ),
                ],
                cwd=repo,
                env=env,
                text=True,
                capture_output=True,
                timeout=args.timeout,
                check=False,
            )
        (args.output_dir / "opencode.stdout.jsonl").write_text(result.stdout)
        (args.output_dir / "opencode.stderr.log").write_text(result.stderr)
        final_text = (repo / "README.md").read_text()
    summary = recorder.finish()
    sessions = summary["per_opencode_session"]
    parent_links = sum(bool(item.get("parent_session_id")) for item in sessions.values())
    report = {
        "opencode_exit_code": result.returncode,
        "file_fixed": "2 + 2 = 4" in final_text,
        "session_count": len(sessions),
        "child_session_count": parent_links,
        "request_count": summary["request_count"],
        "models": sorted(summary["per_model"]),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))
    return 0 if result.returncode == 0 and report["file_fixed"] and parent_links >= 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
