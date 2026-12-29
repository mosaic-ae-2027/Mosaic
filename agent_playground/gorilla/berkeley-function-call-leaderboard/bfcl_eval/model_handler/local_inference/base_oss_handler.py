import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

import requests
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.eval_config import LOCAL_SERVER_PORT
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.model_handler.utils import (
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    system_prompt_pre_processing_chat_model,
)
from bfcl_eval.utils import contain_multi_turn_interaction
from openai import OpenAI
from overrides import EnforceOverrides, final, override


class OSSHandler(BaseHandler, EnforceOverrides):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        dtype="bfloat16",
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_name_huggingface = model_name
        self.model_style = ModelStyle.OSSMODEL
        self.dtype = dtype
        self.backend = str(getattr(self, "backend", "vllm") or "vllm").lower()
        self.enable_thunderagent = bool(getattr(self, "enable_thunderagent", False))
        self._inference_session = threading.local()
        self._cache_flush_lock = threading.Lock()

        # Will be overridden in batch_inference method
        # Used to indicate where the tokenizer and config should be loaded from
        self.model_path_or_id = None

        # Read from env vars with fallbacks
        self.local_server_endpoint = os.getenv("LOCAL_SERVER_ENDPOINT", "localhost")
        explicit_local_server_port = getattr(self, "local_server_port", None)
        self.local_server_port = (
            str(explicit_local_server_port)
            if explicit_local_server_port is not None
            else str(os.getenv("LOCAL_SERVER_PORT", LOCAL_SERVER_PORT))
        )
        self.thunder_agent_port = str(os.getenv("THUNDER_AGENT_PORT", "8300") or "8300")

        if self.enable_thunderagent and self.backend not in ("vllm", "sglang"):
            raise ValueError(
                f"--enable-thunderagent only supports vllm and sglang backends, got {self.backend!r}."
            )

        # Support custom base_url and api_key for remote/local OpenAI-compatible deployments (e.g., vLLM)
        # Use REMOTE_OPENAI_* variables to avoid conflicts with main OPENAI_* variables
        self.engine_base_url = (
            f"http://{self.local_server_endpoint}:{self.local_server_port}/v1"
        )
        remote_openai_base_url = str(os.getenv("REMOTE_OPENAI_BASE_URL", "") or "").strip()
        if self.enable_thunderagent and remote_openai_base_url:
            raise ValueError(
                "--enable-thunderagent is only supported for local OSS generation and cannot be combined with REMOTE_OPENAI_BASE_URL."
            )
        self.thunderagent_base_url = (
            f"http://{self.local_server_endpoint}:{self.thunder_agent_port}/v1"
        )
        self.inference_base_url = (
            self.thunderagent_base_url
            if self.enable_thunderagent
            else (remote_openai_base_url or self.engine_base_url)
        )
        self.base_url = self.inference_base_url
        self.api_key = os.getenv("REMOTE_OPENAI_API_KEY", "EMPTY")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    @override
    def inference(
        self,
        test_entry: dict,
        include_input_log: bool,
        exclude_state_log: bool,
    ):
        return self._run_with_inference_session(
            test_entry,
            self._inference_impl,
            test_entry,
            include_input_log,
            exclude_state_log,
        )

    @override
    def _inference_impl(
        self,
        test_entry: dict,
        include_input_log: bool,
        exclude_state_log: bool,
    ):
        # TODO: Let oss model support FC methods as well, depends on their model type
        if contain_multi_turn_interaction(test_entry["id"]):
            return self.inference_multi_turn_prompting(
                test_entry, include_input_log, exclude_state_log
            )
        else:
            return self.inference_single_turn_prompting(test_entry, include_input_log)

    @staticmethod
    def _strip_v1_suffix(base_url: str) -> str:
        base_url = (base_url or "").rstrip("/")
        if base_url.endswith("/v1"):
            return base_url[: -len("/v1")]
        return base_url

    def _sglang_session_enabled(self) -> bool:
        return self.backend == "sglang" and not self.enable_thunderagent

    @staticmethod
    def _replace_url_path(base_url: str, path: str) -> str:
        parsed = urlsplit(base_url or "")
        normalized_path = path if path.startswith("/") else f"/{path}"
        return urlunsplit(
            (parsed.scheme, parsed.netloc, normalized_path, parsed.query, parsed.fragment)
        )

    def _get_current_program_id(self) -> str:
        return getattr(self._inference_session, "thunderagent_program_id", "")

    def _set_current_program_id(self, program_id: str) -> None:
        self._inference_session.thunderagent_program_id = str(program_id or "")

    @staticmethod
    def _make_program_id(test_entry: dict) -> str:
        return f"bfcl:{str(test_entry.get('id') or '').strip()}"

    def _get_thunderagent_release_url(self) -> str:
        return self._replace_url_path(self.thunderagent_base_url, "/programs/release")

    def _assert_thunderagent_ready(self) -> None:
        health_url = self._replace_url_path(self.thunderagent_base_url, "/health")
        try:
            response = requests.get(
                health_url,
                headers=self._build_session_headers(),
                timeout=30,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "ThunderAgent is enabled but not reachable via "
                f"health endpoint {health_url}: {exc}"
            ) from exc

    def _release_thunderagent_program(self, program_id: str) -> None:
        normalized_program_id = str(program_id or "").strip()
        if not normalized_program_id:
            return
        try:
            requests.post(
                self._get_thunderagent_release_url(),
                headers=self._build_session_headers(),
                json={"program_id": normalized_program_id},
                timeout=5,
            )
        except requests.RequestException:
            return

    def _get_cache_flush_url(self) -> str:
        override_keys: list[str] = ["BFCL_FLUSH_CACHE_URL"]
        if self.backend == "sglang":
            override_keys = ["SGLANG_FLUSH_CACHE_URL", *override_keys]
            endpoint_path = "/flush_cache"
        elif self.backend in ("vllm", "continuum"):
            override_keys = ["VLLM_RESET_PREFIX_CACHE_URL", *override_keys]
            endpoint_path = "/reset_prefix_cache"
        else:
            return ""

        for env_key in override_keys:
            env_value = str(os.getenv(env_key, "") or "").strip()
            if env_value:
                return env_value

        base_url = self.engine_base_url if self.enable_thunderagent else self.base_url
        return self._strip_v1_suffix(base_url) + endpoint_path

    def flush_backend_cache(self, context: str = "benchmark start") -> None:
        flush_url = self._get_cache_flush_url()
        if not flush_url:
            return

        try:
            with self._cache_flush_lock:
                response = requests.post(
                    flush_url,
                    headers=self._build_session_headers(),
                    timeout=30,
                )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to flush {self.backend} KV cache before {context} "
                f"via {flush_url}: {exc}"
            ) from exc

    def _get_current_backend_session_id(self) -> str:
        return getattr(self._inference_session, "backend_session_id", "")

    def _set_current_backend_session_id(self, session_id: str) -> None:
        self._inference_session.backend_session_id = str(session_id or "")

    def _reset_continuum_job_tracking(self) -> None:
        # Job-level continuum metadata must not leak across BFCL tasks when
        # ThreadPoolExecutor reuses worker threads.
        self._inference_session.continuum_last_func_call = None
        self._inference_session.continuum_this_func_call = None

    def _build_session_headers(self) -> dict[str, str]:
        api_key = str(self.api_key or "").strip()
        if not api_key or api_key == "EMPTY":
            return {}
        return {"Authorization": f"Bearer {api_key}"}

    @override
    def _open_inference_session(self, test_entry: dict):
        self._set_current_program_id("")
        self._reset_continuum_job_tracking()
        if self.enable_thunderagent:
            self._set_current_program_id(self._make_program_id(test_entry))
            return None

        if not self._sglang_session_enabled():
            return None

        create_url = self._strip_v1_suffix(self.engine_base_url) + "/open_session"
        response = requests.post(
            create_url,
            headers=self._build_session_headers(),
            json={"capacity_of_str_len": 1048576, "session_id": None},
            timeout=30,
        )
        response.raise_for_status()

        try:
            data = response.json()
        except ValueError:
            data = (response.text or "").strip()

        session_id = ""
        if isinstance(data, str):
            session_id = data.strip().strip('"')
        elif isinstance(data, dict):
            for key in ("session_id", "sessionId", "id"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    session_id = value.strip()
                    break

        if not session_id:
            raise RuntimeError(
                f"Failed to open sglang session for {test_entry['id']}: "
                f"missing session_id in response {response.text[:200]!r}"
            )

        self._set_current_backend_session_id(session_id)
        return session_id

    @override
    def _close_inference_session(self, test_entry: dict, session) -> None:
        if self.enable_thunderagent:
            self._release_thunderagent_program(self._get_current_program_id())
            self._set_current_program_id("")
            return None

        session_id = str(session or self._get_current_backend_session_id() or "").strip()
        self._set_current_backend_session_id("")
        if not session_id or not self._sglang_session_enabled():
            return None

        close_url = self._strip_v1_suffix(self.engine_base_url) + "/close_session"
        try:
            requests.post(
                close_url,
                headers=self._build_session_headers(),
                json={"session_id": session_id},
                timeout=30,
            )
        except requests.RequestException:
            return None

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        return default_decode_ast_prompting(result, language, has_tool_call_tag)

    @override
    def decode_execute(self, result, has_tool_call_tag):
        return default_decode_execute_prompting(result, has_tool_call_tag)

    @final
    def spin_up_local_server(
        self,
        num_gpus: int,
        gpu_memory_utilization: float,
        backend: str,
        skip_server_setup: bool,
        local_model_path: Optional[str],
        lora_modules: Optional[list[str]] = None,
        enable_lora: bool = False,
        max_lora_rank: Optional[int] = None,
        has_replay: bool = False,
    ):
        """
        Spin up a local server for the model.
        If the server is already running, skip the setup.
        """
        from transformers import AutoConfig, AutoTokenizer

        # Determine the model source
        if local_model_path is not None:
            # Validate the local_model_path
            if not os.path.isdir(local_model_path):
                raise ValueError(
                    f"local_model_path '{local_model_path}' does not exist or is not a directory."
                )

            required_files = ["config.json", "tokenizer_config.json"]
            for file_name in required_files:
                if not os.path.exists(os.path.join(local_model_path, file_name)):
                    raise ValueError(
                        f"Required file '{file_name}' not found in local_model_path '{local_model_path}'."
                    )

            self.model_path_or_id = local_model_path
            load_kwargs = {
                "pretrained_model_name_or_path": self.model_path_or_id,
                "local_files_only": True,
                "trust_remote_code": True,
            }
        else:
            self.model_path_or_id = self.model_name_huggingface
            load_kwargs = {
                "pretrained_model_name_or_path": self.model_path_or_id,
                "trust_remote_code": True,
            }

        # For remote OpenAI-compatible endpoints, use specified tokenizer path if provided
        is_remote_endpoint = bool(os.getenv("REMOTE_OPENAI_BASE_URL"))
        tokenizer_path = os.getenv("REMOTE_OPENAI_TOKENIZER_PATH", self.model_path_or_id)

        if is_remote_endpoint and os.getenv("REMOTE_OPENAI_TOKENIZER_PATH"):
            # Use specified tokenizer for remote endpoints
            tokenizer_kwargs = {
                "pretrained_model_name_or_path": tokenizer_path,
                "trust_remote_code": True,
            }
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs)
                config = AutoConfig.from_pretrained(**tokenizer_kwargs)
                print(f"Loaded tokenizer from REMOTE_OPENAI_TOKENIZER_PATH: {tokenizer_path}")
            except Exception as e:
                print(f"Failed to load tokenizer from {tokenizer_path}, falling back to model path: {e}")
                self.tokenizer = AutoTokenizer.from_pretrained(**load_kwargs)
                config = AutoConfig.from_pretrained(**load_kwargs)
        else:
            # Standard loading for local models or when no specific tokenizer path is provided
            self.tokenizer = AutoTokenizer.from_pretrained(**load_kwargs)
            config = AutoConfig.from_pretrained(**load_kwargs)

        if hasattr(config, "max_position_embeddings"):
            self.max_context_length = config.max_position_embeddings
        elif self.tokenizer.model_max_length is not None:
            self.max_context_length = self.tokenizer.model_max_length
        else:
            if not hasattr(self, "max_context_length"):
                raise ValueError(
                    "Model does not have a max_position_embeddings attribute or tokenizer.model_max_length attribute. Please set the max_context_length attribute in the corresponding model handler."
                )
        print(f"Max context length: {self.max_context_length}")

        self._server_process = process = None
        self._stdout_thread = stdout_thread = None
        self._stderr_thread = stderr_thread = None
        # Event to signal threads to stop; no need to see logs after server is ready
        # declare early so it always exists
        self._stop_event = threading.Event()
        try:
            if not skip_server_setup:
                if backend == "vllm":
                    process = subprocess.Popen(
                        [
                            "vllm",
                            "serve",
                            str(self.model_path_or_id),
                            "--port",
                            str(self.local_server_port),
                            "--dtype",
                            str(self.dtype),
                            "--tensor-parallel-size",
                            str(num_gpus),
                            "--gpu-memory-utilization",
                            str(gpu_memory_utilization),
                            "--trust-remote-code",
                        ]
                        + (["--enable-lora"] if enable_lora else [])
                        + (
                            ["--max-lora-rank", str(max_lora_rank)]
                            if max_lora_rank is not None
                            else []
                        )
                        + (
                            sum(
                                [["--lora-modules", lora_module] for lora_module in lora_modules],
                                [],
                            )
                            if lora_modules
                            else []
                        )
                        + (
                            # Replay requires constrained decoding; xgrammar handles added tokens
                            # (e.g. <think>) correctly and is more reliable than the 'auto'/'guidance' backend.
                            # Note: --guided-decoding-backend is deprecated and may not take effect;
                            # --structured-outputs-config is the correct flag.
                            ["--structured-outputs-config", '{"backend": "xgrammar"}']
                            if has_replay
                            else []
                        ),
                        stdout=subprocess.PIPE,  # Capture stdout
                        stderr=subprocess.PIPE,  # Capture stderr
                        text=True,  # To get the output as text instead of bytes
                    )
                elif backend == "sglang":

                    process = subprocess.Popen(
                        [
                            "python",
                            "-m",
                            "sglang.launch_server",
                            "--model-path",
                            str(self.model_path_or_id),
                            "--port",
                            str(self.local_server_port),
                            "--dtype",
                            str(self.dtype),
                            "--tp",
                            str(num_gpus),
                            "--mem-fraction-static",
                            str(gpu_memory_utilization),
                            "--trust-remote-code",
                        ],
                        stdout=subprocess.PIPE,  # Capture stdout
                        stderr=subprocess.PIPE,  # Capture stderr
                        text=True,  # To get the output as text instead of bytes
                    )
                else:
                    raise ValueError(f"Backend {backend} is not supported for auto server setup. Use --skip-server-setup.")

                def log_subprocess_output(pipe, stop_event):
                    # Read lines until the pipe is closed (EOF)
                    for line in iter(pipe.readline, ""):
                        if not stop_event.is_set():
                            print(line, end="")
                    print("server log tracking thread stopped successfully.")

                # Start threads to read and print stdout and stderr
                stdout_thread = threading.Thread(
                    target=log_subprocess_output, args=(process.stdout, self._stop_event)
                )
                stderr_thread = threading.Thread(
                    target=log_subprocess_output, args=(process.stderr, self._stop_event)
                )
                stdout_thread.setDaemon(True)
                stderr_thread.setDaemon(True)
                stdout_thread.start()
                stderr_thread.start()

            self._server_process = process
            self._stdout_thread = stdout_thread
            self._stderr_thread = stderr_thread

            # Wait for the server to be ready
            server_ready = False
            while not server_ready:
                # Check if the process has terminated unexpectedly
                if not skip_server_setup and process.poll() is not None:
                    # Output the captured logs
                    stdout, stderr = process.communicate()
                    print(stdout)
                    print(stderr)
                    raise Exception(
                        f"Subprocess terminated unexpectedly with code {process.returncode}"
                    )
                try:
                    # Make a simple request to check if the server is up
                    response = requests.get(f"{self.engine_base_url}/models")
                    if response.status_code == 200:
                        server_ready = True
                        print("server is ready!")
                except requests.exceptions.ConnectionError:
                    # If the connection is not ready, wait and try again
                    time.sleep(1)

            if self.enable_thunderagent:
                self._assert_thunderagent_ready()
            elif skip_server_setup:
                # Preserve existing behavior for direct pre-existing endpoints.
                response = requests.get(
                    f"{self.base_url}/models",
                    headers=self._build_session_headers(),
                    timeout=30,
                )
                response.raise_for_status()

            # Signal threads to stop reading output
            self._stop_event.set()

        except Exception as e:
            # Clean-up everything we already started, then re-raise
            if self._server_process and self._server_process.poll() is None:
                self._server_process.terminate()
            if self._stop_event:
                self._stop_event.set()
            if self._stdout_thread:
                self._stdout_thread.join(timeout=2)
            if self._stderr_thread:
                self._stderr_thread.join(timeout=2)
            raise e

    def shutdown_local_server(self):
        """Terminate the locally launched OSS model server if it is still running."""
        # Ensure the server process is terminated properly
        process = getattr(self, "_server_process", None)
        if process and process.poll() is None:
            process.terminate()
            try:
                # Wait for the process to terminate fully
                process.wait(timeout=15)
                print("Process terminated successfully.")
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()  # Wait again to ensure it's fully terminated
                print("Process killed.")

        # Tell the log-reader threads to stop and wait for them
        if getattr(self, "_stop_event", None):
            self._stop_event.set()
        if getattr(self, "_stdout_thread", None):
            self._stdout_thread.join(timeout=2)
        if getattr(self, "_stderr_thread", None):
            self._stderr_thread.join(timeout=2)

    #### Prompting methods ####

    def _format_prompt(self, messages, function):
        """
        Manually apply the chat template to construct the formatted prompt.
        This way, we can have full control over the final formatted prompt and is generally recommended for advanced use cases.
        """
        raise NotImplementedError(
            "OSS Models should implement their own prompt formatting."
        )

    @staticmethod
    def _regex_exact_match(text: str) -> str:
        s = str(text or "")
        special = set("\\.^$|?*+()[]{}")
        escaped = "".join(("\\" + ch) if ch in special else ch for ch in s)
        return "^" + escaped + "$"

    @staticmethod
    def _ebnf_escape(s: str) -> str:
        """GBNF string-literal escaping."""
        s = str(s or "")
        s = s.replace("\\", "\\\\")
        s = s.replace('"', '\\"')
        s = s.replace("\n", "\\n")
        s = s.replace("\r", "\\r")
        s = s.replace("\t", "\\t")
        return s

    @classmethod
    def _ebnf_exact_match(cls, text: str) -> str:
        return 'root ::= "' + cls._ebnf_escape(str(text or "")) + '"'

    @staticmethod
    def _extract_func_call_name(text: str) -> str | None:
        """Extract the primary action name from model output for continuum tracking."""
        import re
        # Qwen FC format: <tool_call>{"name": "func_name", ...}</tool_call>
        m = re.search(r'<tool_call>\s*\{[^}]*"name"\s*:\s*"([^"]+)"', text or "")
        if m:
            return m.group(1)
        if "<answer>" in (text or ""):
            return "answer"
        return None

    def _build_replay_extra_body(self, inference_data: dict) -> tuple[dict[str, Any], int | None]:
        expected_output = str(inference_data.get("replay_expected_output") or "")
        if not expected_output:
            return {}, None

        constraint = str(inference_data.get("replay_constraint") or "regex").strip().lower()
        is_vllm = self.backend in ("vllm", "continuum")
        # vLLM: prefer ebnf over regex to avoid escaping edge cases with <think> added tokens
        if is_vllm and constraint == "regex":
            constraint = "ebnf"

        replay_extra_body: dict[str, Any] = {"ignore_eos": True}

        if constraint == "ebnf":
            if self.backend == "vllm":
                # vLLM v0.16+: structured_outputs.grammar
                replay_extra_body["structured_outputs"] = {
                    "grammar": self._ebnf_exact_match(expected_output),
                }
            elif self.backend == "continuum":
                # vLLM v0.10.2 (continuum): guided_grammar
                replay_extra_body["guided_grammar"] = self._ebnf_exact_match(expected_output)
            else:
                replay_extra_body["ebnf"] = self._ebnf_exact_match(expected_output)
        elif constraint == "regex":
            if self.backend == "vllm":
                replay_extra_body["structured_outputs"] = {
                    "regex": self._regex_exact_match(expected_output),
                }
            elif self.backend == "continuum":
                replay_extra_body["guided_regex"] = self._regex_exact_match(expected_output)
            else:
                replay_extra_body["regex"] = self._regex_exact_match(expected_output)
        else:
            raise ValueError(f"Unsupported replay constraint: {constraint}")

        if is_vllm:
            # With the grammar-stop patch, vLLM stops automatically when grammar
            # is satisfied.  Use a generous max_tokens and let the patch handle
            # termination; avoids tokenizer count discrepancies.
            replay_max_tokens = max(len(expected_output) // 3 + 64,
                                    len(self.tokenizer.tokenize(expected_output)) + 64)
        else:
            replay_max_tokens = len(self.tokenizer.tokenize(expected_output)) + 8

        # continuum: pass job/func-call metadata via vllm_xargs
        if self.backend == "continuum":
            test_id = str(inference_data.get("replay_test_id") or "")
            this_func_call = self._extract_func_call_name(expected_output)
            last_fc = str(getattr(self._inference_session, "continuum_last_func_call", "") or "")
            xargs: dict[str, str | int | float] = {}
            if test_id:
                xargs["job_id"] = test_id
            if last_fc:
                xargs["last_func_call"] = last_fc
            if this_func_call:
                xargs["this_func_call"] = this_func_call
            # Store this_func_call for next step
            self._inference_session.continuum_this_func_call = this_func_call
            if xargs:
                replay_extra_body["vllm_xargs"] = xargs

        return replay_extra_body, replay_max_tokens

    def _maybe_truncate_vllm_replay_text(self, actual: str) -> str:
        """vLLM replay with ignore_eos: after grammar completion the model generates
        hidden special tokens that are filtered from content by skip_special_tokens.
        Truncate to expected length when the prefix matches."""
        if self.backend not in ("vllm", "continuum"):
            return actual
        expected = str(getattr(self._inference_session, "replay_expected_output", "") or "")
        if not expected:
            return actual
        exp_len = len(expected)
        if len(actual) >= exp_len and actual[:exp_len] == expected:
            return expected
        return actual

    @override
    def _query_prompting(self, inference_data: dict):
        # We use the OpenAI Completions API
        function: list[dict] = inference_data["function"]
        message: list[dict] = inference_data["message"]

        formatted_prompt: str = self._format_prompt(message, function)
        inference_data["inference_input_log"] = {"formatted_prompt": formatted_prompt}

        # Tokenize the formatted prompt to get token count
        input_token_count = len(self.tokenizer.tokenize(formatted_prompt))

        # Determine the number of tokens to request. Cap it at 4096 if the model has a larger limit.
        if self.max_context_length < input_token_count + 2:
            # If the prompt is already at the max length, just request 1000 token, we will get an error anyway
            leftover_tokens_count = 1000
        else:
            leftover_tokens_count = min(
                4096,
                self.max_context_length - input_token_count - 2,
            )

        extra_body = {}
        if hasattr(self, "stop_token_ids"):
            extra_body["stop_token_ids"] = self.stop_token_ids
        if hasattr(self, "skip_special_tokens"):
            extra_body["skip_special_tokens"] = self.skip_special_tokens
        program_id = self._get_current_program_id()
        if program_id:
            extra_body["program_id"] = program_id
        session_id = self._get_current_backend_session_id()
        if session_id:
            extra_body["session_id"] = session_id
        replay_extra_body, replay_max_tokens = self._build_replay_extra_body(
            inference_data
        )
        if replay_extra_body:
            extra_body.update(replay_extra_body)
        if replay_max_tokens is not None:
            leftover_tokens_count = max(leftover_tokens_count, replay_max_tokens)

        # Store for client-side vLLM truncation in _maybe_truncate_vllm_replay_text
        self._inference_session.replay_expected_output = str(
            inference_data.get("replay_expected_output") or ""
        )

        start_time = time.time()
        if len(extra_body) > 0:
            api_response = self.client.completions.create(
                model=self.model_path_or_id,
                temperature=self.temperature,
                prompt=formatted_prompt,
                max_tokens=leftover_tokens_count,
                extra_body=extra_body,
                timeout=72000,  # Avoid timeout errors
            )
        else:
            api_response = self.client.completions.create(
                model=self.model_path_or_id,
                temperature=self.temperature,
                prompt=formatted_prompt,
                max_tokens=leftover_tokens_count,
                timeout=72000,  # Avoid timeout errors
            )
        end_time = time.time()

        # Update continuum func_call tracking for next step
        if self.backend == "continuum":
            self._inference_session.continuum_last_func_call = getattr(
                self._inference_session, "continuum_this_func_call", None
            )

        return api_response, end_time - start_time

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        test_entry_id: str = test_entry["id"]

        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0], functions, test_entry_id
        )

        return {"message": [], "function": functions}

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        raw_text = self._maybe_truncate_vllm_replay_text(api_response.choices[0].text)
        return {
            "model_responses": raw_text,
            "raw_content": raw_text,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def add_first_turn_message_prompting(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    @override
    def _add_next_turn_user_message_prompting(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    @override
    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            {"role": "assistant", "content": model_response_data["model_responses"]}
        )
        return inference_data

    @override
    def _add_execution_results_prompting(
        self, inference_data: dict, execution_results: list[str], model_response_data: dict
    ) -> dict:
        for execution_result, decoded_model_response in zip(
            execution_results, model_response_data["model_responses_decoded"]
        ):
            inference_data["message"].append(
                {
                    "role": "tool",
                    "name": decoded_model_response,
                    "content": execution_result,
                }
            )

        return inference_data
