"""Mock environment that replays recorded tool outputs with configurable sleep delay.

Designed for lightweight/Docker-free Artifact Evaluation (`--mock-tools`), preserving
the exact multi-turn prompt sequence without requiring Docker images or containers.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_RC_RE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>", re.DOTALL)
_OUT_RE = re.compile(r"<output>\n(.*)</output>\s*$", re.DOTALL)
_HEAD_RE = re.compile(r"<output_head>\n(.*?)\n</output_head>", re.DOTALL)
_ELIDED_RE = re.compile(r"<elided_chars>\s*(\d+)\s+characters elided\s*</elided_chars>", re.DOTALL)
_TAIL_RE = re.compile(r"<output_tail>\n(.*)\n</output_tail>\s*$", re.DOTALL)


def _extract_recorded_observations(traj_path: str | Path) -> list[dict[str, Any]]:
    """Extract ordered tool execution results from a recorded mini-swe-agent .traj.json."""
    data = json.loads(Path(traj_path).read_text(encoding="utf-8"))
    messages = data.get("messages") or []
    observations: list[dict[str, Any]] = []
    seen_assistant = False
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            seen_assistant = True
            continue
        if role == "user" and seen_assistant:
            content = str(msg.get("content") or "")
            m_rc = _RC_RE.search(content)
            rc = int(m_rc.group(1)) if m_rc else 0
            m_out = _OUT_RE.search(content)
            if m_out is not None:
                output = m_out.group(1)
            else:
                m_head = _HEAD_RE.search(content)
                m_elided = _ELIDED_RE.search(content)
                m_tail = _TAIL_RE.search(content)
                if m_head is not None and m_elided is not None and m_tail is not None:
                    elided_n = int(m_elided.group(1))
                    head = m_head.group(1)
                    tail = m_tail.group(1)
                    pad_len = max(0, 10000 + elided_n - len(head) - len(tail))
                    output = head + ("x" * pad_len) + tail
                else:
                    output = content
            observations.append({"output": output, "returncode": rc})
            seen_assistant = False
    return observations


_FALLBACK_TIMINGS_CACHE: dict[str, dict[str, Any]] | None = None


def _load_fallback_timings_map() -> dict[str, dict[str, Any]]:
    global _FALLBACK_TIMINGS_CACHE
    if _FALLBACK_TIMINGS_CACHE is not None:
        return _FALLBACK_TIMINGS_CACHE
    repo_root = Path(__file__).resolve().parents[5]
    fb_path = Path(
        os.getenv(
            "MSWEA_TOOL_TIMINGS_FILE",
            str(repo_root / "ae" / "calibration" / "mini_swe_tool_timings.json"),
        )
    )
    if fb_path.is_file():
        try:
            raw = json.loads(fb_path.read_text(encoding="utf-8"))
            inst = raw.get("instances") if isinstance(raw, dict) else None
            if isinstance(inst, dict):
                _FALLBACK_TIMINGS_CACHE = inst
                return _FALLBACK_TIMINGS_CACHE
        except Exception:
            pass
    _FALLBACK_TIMINGS_CACHE = {}
    return _FALLBACK_TIMINGS_CACHE


def _extract_recorded_timings(traj_path: str | Path) -> tuple[float, list[float]]:
    """Load recorded Docker env_prepare and per-step tool durations from sibling .timings.json (or bundled AE calibration fallback)."""
    p = Path(traj_path)
    name = p.name
    if name.endswith(".traj.json"):
        inst_id = name[: -len(".traj.json")]
        timings_path = p.with_name(inst_id + ".timings.json")
    else:
        inst_id = p.stem
        timings_path = p.with_suffix(".timings.json")
    if not timings_path.is_file():
        fb = _load_fallback_timings_map().get(inst_id)
        if isinstance(fb, dict):
            env_prep_s = max(0.0, float(fb.get("env_prepare_s") or 0.0))
            steps_s = [max(0.0, float(x)) for x in (fb.get("steps_s") or [])]
            return env_prep_s, steps_s
        return 0.0, []
    try:
        data = json.loads(timings_path.read_text(encoding="utf-8"))
    except Exception:
        return 0.0, []
    env_prep_s = 0.0
    ep = data.get("env_prepare")
    if isinstance(ep, dict) and ep.get("total_s") is not None:
        try:
            env_prep_s = max(0.0, float(ep["total_s"]))
        except (TypeError, ValueError):
            env_prep_s = 0.0
    step_delays: list[float] = []
    for st in data.get("steps") or []:
        tool = st.get("tool") if isinstance(st, dict) else None
        if isinstance(tool, dict) and tool.get("total_s") is not None:
            try:
                step_delays.append(max(0.0, float(tool["total_s"])))
            except (TypeError, ValueError):
                step_delays.append(0.0)
    return env_prep_s, step_delays


@dataclass
class ReplayMockEnvironmentConfig:
    traj_replay_path: str = ""
    cwd: str = "/testbed"
    tool_delay_s: float = -1.0
    use_recorded_timings: bool = True
    env: dict[str, str] = field(default_factory=dict)
    timeout: int = 60
    pull_timeout: int = 600


class ReplayMockEnvironment:
    """Drop-in replacement for DockerEnvironment using trace-recorded outputs + recorded tool durations."""

    def __init__(self, *, config_class: type = ReplayMockEnvironmentConfig, **kwargs):
        known = {k: v for k, v in kwargs.items() if k in ReplayMockEnvironmentConfig.__dataclass_fields__}
        self.config = config_class(**known)
        if self.config.tool_delay_s < 0:
            self.config.tool_delay_s = float(os.getenv("MSWEA_MOCK_TOOL_DELAY_S", "0.02"))
        use_rec_env = os.getenv("MSWEA_MOCK_USE_RECORDED_TIMINGS", "1").strip().lower()
        use_rec = self.config.use_recorded_timings and use_rec_env not in ("0", "false", "no", "off")
        self._observations: list[dict[str, Any]] = []
        self._step_tool_delays: list[float] = []
        if self.config.traj_replay_path and Path(self.config.traj_replay_path).is_file():
            self._observations = _extract_recorded_observations(self.config.traj_replay_path)
            if use_rec:
                env_prep_s, self._step_tool_delays = _extract_recorded_timings(self.config.traj_replay_path)
                if env_prep_s > 0:
                    time.sleep(env_prep_s)
        self._idx = 0

    def execute(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command:
            return {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0}
        if self._idx < len(self._step_tool_delays):
            delay_s = self._step_tool_delays[self._idx]
        else:
            delay_s = self.config.tool_delay_s
        if delay_s > 0:
            time.sleep(delay_s)
        if self._idx < len(self._observations):
            obs = self._observations[self._idx]
            self._idx += 1
            return {"output": obs["output"], "returncode": obs["returncode"]}
        self._idx += 1
        return {"output": "", "returncode": 0}

    def get_template_vars(self) -> dict[str, Any]:
        return {
            "cwd": self.config.cwd,
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        }

    def cleanup(self) -> None:
        return None
