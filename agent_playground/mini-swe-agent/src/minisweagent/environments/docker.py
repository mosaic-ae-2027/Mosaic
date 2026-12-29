import logging
import os
import random
import shlex
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass
class DockerEnvironmentConfig:
    image: str
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = field(default_factory=dict)
    """Environment variables to set in the container."""
    forward_env: list[str] = field(default_factory=list)
    """Environment variables to forward to the container.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 30
    """Timeout for executing commands in the container."""
    executable: str = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")
    """Path to the docker/container executable."""
    run_args: list[str] = field(default_factory=lambda: ["--rm"])
    """Additional arguments to pass to the docker/container executable.
    Default is ["--rm"], which removes the container after it exits.
    """
    container_timeout: str = "10h"
    """Max duration to keep container running. Uses the same format as the sleep command."""
    pull_timeout: int = 120
    """Timeout in seconds for pulling images."""
    local_image_dir: str = field(default_factory=lambda: os.getenv("SWEBENCH_IMAGE_DIR", ""))
    """Optional directory containing SWE-bench docker image tar files."""
    local_image_load_timeout: int = field(default_factory=lambda: _env_int("SWEBENCH_IMAGE_LOAD_TIMEOUT", 600))
    """Timeout in seconds for loading local docker image tar files."""

    throttle_sleep_max: float = 5.0
    """Max duration (seconds) for per-command throttling sleep inside the container.
    Set to 0 to disable throttling.
    """

    throttle_sleep_seed: int | None = 1234
    """Seed for throttling jitter.
    By default this is deterministic (1234). Set to None for non-deterministic jitter.
    """


class DockerEnvironment:
    def __init__(self, *, config_class: type = DockerEnvironmentConfig, logger: logging.Logger | None = None, **kwargs):
        """This class executes bash commands in a Docker container using direct docker commands.
        See `DockerEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.container_id: str | None = None
        self.config = config_class(**kwargs)
        self._rng = random.Random(self.config.throttle_sleep_seed)
        self._use_file_capture_exec = False
        self._start_container()

    def _image_exists_locally(self, image: str) -> bool:
        """Best-effort check whether a docker image exists locally."""
        try:
            completed = subprocess.run(
                [self.config.executable, "image", "inspect", image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return completed.returncode == 0
        except Exception:
            return False

    def _local_image_archive_candidates(self, image: str) -> list[Path]:
        """Return possible local tar paths for a SWE-bench docker image."""
        if not self.config.local_image_dir:
            return []

        image_dir = Path(self.config.local_image_dir).expanduser()
        image_name = image.split("/")[-1]
        image_name = image_name.removesuffix(":latest")

        candidates = [
            f"{image_name}.tar",
            f"{image_name.replace('_1776_', '__')}.tar",
            f"swebench_{image_name}_latest.tar",
            f"swebench_{image_name.replace('_1776_', '_')}_latest.tar",
        ]
        return [image_dir / candidate for candidate in candidates]

    def _loaded_image_tag_from_output(self, output: str) -> str:
        for line in output.splitlines():
            line = line.strip()
            for prefix in ("Loaded image:", "Loaded image ID:"):
                if line.startswith(prefix):
                    return line.removeprefix(prefix).strip()
        return ""

    def _load_image_from_local_archive(self, image: str) -> bool:
        """Try loading and tagging a missing SWE-bench image from local tar archives."""
        for archive in self._local_image_archive_candidates(image):
            if not archive.is_file():
                continue

            self.logger.info(f"Loading docker image for {image} from local archive {archive}")
            try:
                completed = subprocess.run(
                    [self.config.executable, "load", "-i", str(archive)],
                    capture_output=True,
                    text=True,
                    timeout=self.config.local_image_load_timeout,
                    check=True,
                )
            except subprocess.CalledProcessError as e:
                stdout = e.stdout.strip() if e.stdout else ""
                stderr = e.stderr.strip() if e.stderr else ""
                self.logger.warning(f"docker load failed for {archive} (exit {e.returncode})\nstdout: {stdout}\nstderr: {stderr}")
                continue

            load_output = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part and part.strip())
            loaded_tag = self._loaded_image_tag_from_output(load_output)
            if loaded_tag and loaded_tag != image:
                try:
                    subprocess.run(
                        [self.config.executable, "tag", loaded_tag, image],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=True,
                    )
                    self.logger.info(f"Tagged loaded docker image {loaded_tag} as {image}")
                except subprocess.CalledProcessError as e:
                    stdout = e.stdout.strip() if e.stdout else ""
                    stderr = e.stderr.strip() if e.stderr else ""
                    self.logger.warning(f"docker tag failed for {loaded_tag} -> {image} (exit {e.returncode})\nstdout: {stdout}\nstderr: {stderr}")

            if self._image_exists_locally(image):
                return True

            self.logger.warning(f"Loaded {archive}, but expected image tag is still missing: {image}")
        return False

    def get_template_vars(self) -> dict[str, Any]:
        return asdict(self.config)

    def _start_container(self):
        """Start the Docker container and return the container ID."""
        container_name = f"minisweagent-{uuid.uuid4().hex[:8]}"
        run_label = os.getenv("MSWEA_CONTAINER_RUN_LABEL", "").strip()
        image_exists = self._image_exists_locally(self.config.image)
        if not image_exists:
            image_exists = self._load_image_from_local_archive(self.config.image)

        # If the image already exists locally, tell docker to never pull.
        # This avoids unexpected network access and speeds up SWE-bench runs.
        #
        # Note: --pull flag is supported on recent docker versions. If it's not
        # supported (older docker/podman wrappers), we fall back to a run without it.
        pull_args: list[str] = []
        if image_exists:
            pull_args = ["--pull=never"]
        cmd = [
            self.config.executable,
            "run",
            "-d",
            "--name",
            container_name,
            "-w",
            self.config.cwd,
            *([f"--label=minisweagent.run_label={run_label}"] if run_label else []),
            *pull_args,
            *self.config.run_args,
            self.config.image,
            "sleep",
            self.config.container_timeout,
        ]
        self.logger.debug(f"Starting container with command: {shlex.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.pull_timeout,  # docker pull might take a while
                check=True,
            )
        except subprocess.CalledProcessError as e:
            stdout = e.stdout.strip() if e.stdout else ""
            stderr = e.stderr.strip() if e.stderr else ""

            # If docker doesn't understand --pull, retry without it.
            if pull_args and ("unknown flag" in stderr.lower() or "unknown flag" in stdout.lower()):
                retry_cmd = [c for c in cmd if c not in pull_args]
                self.logger.debug(f"Retrying container start without --pull flag: {shlex.join(retry_cmd)}")
                try:
                    result = subprocess.run(
                        retry_cmd,
                        capture_output=True,
                        text=True,
                        timeout=self.config.pull_timeout,
                        check=True,
                    )
                except subprocess.CalledProcessError as e2:
                    stdout2 = e2.stdout.strip() if e2.stdout else ""
                    stderr2 = e2.stderr.strip() if e2.stderr else ""
                    msg = f"docker run failed (exit {e2.returncode})\nstdout: {stdout2}\nstderr: {stderr2}"
                    raise RuntimeError(msg) from e2
            else:
                msg = f"docker run failed (exit {e.returncode})\nstdout: {stdout}\nstderr: {stderr}"
                raise RuntimeError(msg) from e
        self.logger.info(f"Started container {container_name} with ID {result.stdout.strip()}")
        self.container_id = result.stdout.strip()
        self._use_file_capture_exec = self._should_use_file_capture_exec()

    def _should_use_file_capture_exec(self) -> bool:
        """Detect runtimes whose docker exec attach path drops stdout/exit code."""
        override = os.getenv("MSWEA_DOCKER_EXEC_FILE_CAPTURE", "").strip().lower()
        if override in {"1", "true", "yes", "on"}:
            return True
        if override in {"0", "false", "no", "off"}:
            return False
        if not self.container_id:
            return False
        try:
            result = subprocess.run(
                [self.config.executable, "inspect", self.container_id, "--format", "{{.HostConfig.Runtime}}"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except Exception:
            return False
        runtime = result.stdout.strip().lower()
        if runtime == "mizar":
            self.logger.info("Detected mizar runtime; using docker cp based exec output capture.")
            return True
        return False

    def _docker_exec_base_cmd(self, cwd: str) -> list[str]:
        cmd = [self.config.executable, "exec", "-w", cwd]
        for key in self.config.forward_env:
            if (value := os.getenv(key)) is not None:
                cmd.extend(["-e", f"{key}={value}"])
        for key, value in self.config.env.items():
            cmd.extend(["-e", f"{key}={value}"])
        return cmd

    def _copy_from_container(self, container_path: str, host_path: str) -> bool:
        assert self.container_id, "Container not started"
        result = subprocess.run(
            [self.config.executable, "cp", f"{self.container_id}:{container_path}", host_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode == 0

    def _execute_with_file_capture(self, command: str, cwd: str, *, timeout: int) -> dict[str, Any]:
        """Run a command when docker exec cannot attach stdout/stderr reliably."""
        assert self.container_id, "Container not started"
        token = uuid.uuid4().hex
        remote_prefix = f"/tmp/minisweagent-exec-{token}"
        remote_script = f"{remote_prefix}.sh"
        remote_output = f"{remote_prefix}.out"
        remote_returncode = f"{remote_prefix}.rc"
        remote_done = f"{remote_prefix}.done"
        remote_pid = f"{remote_prefix}.pid"

        script = "\n".join(
            [
                "#!/usr/bin/env bash",
                "set +e",
                f"bash -lc {shlex.quote(command)} > {shlex.quote(remote_output)} 2>&1 &",
                "child=$!",
                f"printf '%s\\n' \"$child\" > {shlex.quote(remote_pid)}",
                "wait \"$child\"",
                "rc=$?",
                f"printf '%s\\n' \"$rc\" > {shlex.quote(remote_returncode)}",
                f"touch {shlex.quote(remote_done)}",
                "",
            ]
        )

        with tempfile.TemporaryDirectory(prefix="minisweagent-docker-exec-") as tmpdir:
            tmp_path = Path(tmpdir)
            host_script = tmp_path / "command.sh"
            host_output = tmp_path / "output.txt"
            host_returncode = tmp_path / "returncode.txt"
            host_done = tmp_path / "done"
            host_pid = tmp_path / "pid"
            host_script.write_text(script, encoding="utf-8")

            subprocess.run(
                [self.config.executable, "cp", str(host_script), f"{self.container_id}:{remote_script}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=True,
            )

            start_cmd = [*self._docker_exec_base_cmd(cwd), self.container_id, "bash", remote_script]
            subprocess.run(
                start_cmd,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self._copy_from_container(remote_done, str(host_done)):
                    break
                time.sleep(0.1)
            else:
                if self._copy_from_container(remote_pid, str(host_pid)):
                    pid = host_pid.read_text(encoding="utf-8", errors="replace").strip()
                    if pid.isdigit():
                        subprocess.run(
                            [
                                *self._docker_exec_base_cmd(cwd),
                                self.container_id,
                                "bash",
                                "-lc",
                                f"kill -TERM {shlex.quote(pid)} >/dev/null 2>&1 || true",
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                partial = b""
                if self._copy_from_container(remote_output, str(host_output)):
                    partial = host_output.read_bytes()
                raise subprocess.TimeoutExpired(command, timeout, output=partial)

            output = ""
            if self._copy_from_container(remote_output, str(host_output)):
                output = host_output.read_text(encoding="utf-8", errors="replace")

            returncode = 1
            if self._copy_from_container(remote_returncode, str(host_returncode)):
                try:
                    returncode = int(host_returncode.read_text(encoding="utf-8", errors="replace").strip())
                except ValueError:
                    returncode = 1

        cleanup_cmd = (
            f"rm -f {shlex.quote(remote_script)} {shlex.quote(remote_output)} "
            f"{shlex.quote(remote_returncode)} {shlex.quote(remote_done)} {shlex.quote(remote_pid)}"
        )
        subprocess.run(
            [*self._docker_exec_base_cmd(cwd), self.container_id, "bash", "-lc", cleanup_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return {"output": output, "returncode": returncode}

    def execute(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the Docker container and return the result as a dict."""
        cwd = cwd or self.config.cwd
        assert self.container_id, "Container not started"
        timeout = timeout or self.config.timeout

        # Run user command then throttle with a random sleep (fractional seconds) inside the container.
        """if self.config.throttle_sleep_max > 0:
            sleep_seconds = self._rng.random() * self.config.throttle_sleep_max
            command = f"{command}; sleep {sleep_seconds:.3f}"  """

        if self._use_file_capture_exec:
            return self._execute_with_file_capture(command, cwd, timeout=timeout)

        cmd = [*self._docker_exec_base_cmd(cwd), self.container_id, "bash", "-lc", command]
        result = subprocess.run(
            cmd,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {"output": result.stdout, "returncode": result.returncode}

    def cleanup(self):
        """Stop and remove the Docker container."""
        if getattr(self, "container_id", None) is not None:  # if init fails early, container_id might not be set
            cmd = f"(timeout 60 {self.config.executable} stop {self.container_id} || {self.config.executable} rm -f {self.container_id}) >/dev/null 2>&1 &"
            subprocess.Popen(cmd, shell=True)

    def __del__(self):
        """Cleanup container when object is destroyed."""
        self.cleanup()
