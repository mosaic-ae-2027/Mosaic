"""Run real-container checks with MSWEA_TEST_DOCKER_IMAGE set to a cached image."""

import logging
import os
import subprocess
import time
import unittest
import uuid
from unittest.mock import patch

from minisweagent.agents.default import DefaultAgent, Submitted
from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig


class RuntimeSelectionTests(unittest.TestCase):
    def environment(self):
        env = DockerEnvironment.__new__(DockerEnvironment)
        env.container_id = None
        env.config = DockerEnvironmentConfig(image="unused")
        env.logger = logging.getLogger(__name__)
        return env

    def test_mizar_uses_file_capture(self):
        with patch.dict(os.environ, {"MSWEA_DOCKER_EXEC_FILE_CAPTURE": ""}), patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, "mizar\n")
        ):
            self.assertTrue(self.environment()._should_use_file_capture_exec())

    def test_runc_keeps_attached_exec(self):
        with patch.dict(os.environ, {"MSWEA_DOCKER_EXEC_FILE_CAPTURE": ""}), patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, "runc\n")
        ):
            self.assertFalse(self.environment()._should_use_file_capture_exec())

    def test_explicit_override_skips_inspection(self):
        for value, expected in (("true", True), ("false", False)):
            with self.subTest(value=value), patch.dict(
                os.environ, {"MSWEA_DOCKER_EXEC_FILE_CAPTURE": value}
            ), patch("subprocess.run") as run:
                self.assertEqual(self.environment()._should_use_file_capture_exec(), expected)
                run.assert_not_called()

    def test_regular_exec_preserves_output_and_status(self):
        env = self.environment()
        env.container_id = "test-container"
        env._use_file_capture_exec = False
        try:
            with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 7, "error\n")):
                self.assertEqual(env.execute("exit 7"), {"output": "error\n", "returncode": 7})
        finally:
            env.container_id = None


@unittest.skipUnless(os.getenv("MSWEA_TEST_DOCKER_IMAGE"), "requires an explicitly selected Docker image")
class RealFileCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"MSWEA_DOCKER_EXEC_FILE_CAPTURE": "1"}):
            cls.env = DockerEnvironment(
                image=os.environ["MSWEA_TEST_DOCKER_IMAGE"], cwd="/testbed",
                env={"PROBE_VALUE": "中文 $literal"}, throttle_sleep_max=0,
            )

    @classmethod
    def tearDownClass(cls):
        subprocess.run(["docker", "rm", "-f", cls.env.container_id], check=True, capture_output=True)
        cls.env.container_id = None

    def test_streams_status_cwd_environment_and_single_execution(self):
        result = self.env.execute("printf 'stdout\\n'; printf 'stderr\\n' >&2; exit 7")
        self.assertEqual(result, {"output": "stdout\nstderr\n", "returncode": 7})
        self.assertEqual(
            self.env.execute('printf "%s\\n" "$PWD" "$PROBE_VALUE"', cwd="/tmp")["output"],
            "/tmp\n中文 $literal\n",
        )
        path = f"/tmp/once-{uuid.uuid4().hex}"
        self.env.execute(f"printf x >> {path}")
        self.assertEqual(self.env.execute(f"cat {path}")["output"], "x")

    def test_silent_success_and_failure(self):
        self.assertEqual(self.env.execute("true"), {"output": "", "returncode": 0})
        self.assertEqual(self.env.execute("false"), {"output": "", "returncode": 1})

    def test_timeout_preserves_partial_output_and_stops_descendants(self):
        path = f"/tmp/late-{uuid.uuid4().hex}"
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            self.env.execute(f"printf 'partial\\n'; (sleep 3; touch {path}) & wait", timeout=1)
        self.assertIn(b"partial\n", caught.exception.output)
        self.assertLess(time.monotonic() - started, 4)
        time.sleep(3)
        self.assertEqual(self.env.execute(f"test ! -e {path}")["returncode"], 0)

    def test_real_submission_marker_reaches_agent(self):
        result = self.env.execute("printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\npatch-marker\\n'")
        with self.assertRaises(Submitted) as caught:
            DefaultAgent.__new__(DefaultAgent).has_finished(result)
        self.assertEqual(str(caught.exception), "patch-marker\n")


if __name__ == "__main__":
    unittest.main()
