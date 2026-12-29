import json
import logging
import os
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any
import hashlib

from openai import OpenAI, BadRequestError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from minisweagent.models import GLOBAL_MODEL_STATS

logger = logging.getLogger("sglang_model")


def _usage_dict_from_response_obj(chunk: Any) -> dict[str, Any] | None:
    """Best-effort usage dict from a streaming chunk or completion object."""
    if chunk is None:
        return None
    u = getattr(chunk, "usage", None)
    if u is not None:
        return u.model_dump() if hasattr(u, "model_dump") else dict(u)
    if hasattr(chunk, "model_dump"):
        d = chunk.model_dump()
        u2 = d.get("usage")
        if isinstance(u2, dict):
            return u2
    return None


def _parse_usage_token_fields(usage: dict[str, Any] | None) -> tuple[int | None, int | None, int | None]:
    """Return (prompt/prefill tokens, cached tokens, completion tokens)."""
    if not usage:
        return None, None, None
    pt = usage.get("prompt_tokens")
    if pt is not None:
        try:
            pt = int(pt)
        except (TypeError, ValueError):
            pt = None
    ct = usage.get("completion_tokens")
    if ct is not None:
        try:
            ct = int(ct)
        except (TypeError, ValueError):
            ct = None
    cached: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        c = details.get("cached_tokens")
        if c is not None:
            try:
                cached = int(c)
            except (TypeError, ValueError):
                pass
    if cached is None:
        c = usage.get("cached_tokens")
        if c is not None:
            try:
                cached = int(c)
            except (TypeError, ValueError):
                pass
    return pt, cached, ct


def _coerce_non_negative_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _extract_request_timing(response_dump: dict[str, Any] | None) -> dict[str, float]:
    """Extract BFCL/kvcached-style request timing from response.sglext.timing."""
    if not isinstance(response_dump, dict):
        return {}
    sglext = response_dump.get("sglext")
    if not isinstance(sglext, dict):
        return {}
    timing = sglext.get("timing")
    if not isinstance(timing, dict):
        return {}

    out: dict[str, float] = {}
    for key in ("waiting_time", "prefill_time", "decode_time"):
        value = _coerce_non_negative_float(timing.get(key))
        if value is None:
            return {}
        out[key] = value
    return out


class ContextLengthExceededError(Exception):
    """Raised when the context length exceeds the model's maximum."""
    pass


class ReplayExhaustedError(Exception):
    """Raised when the model call count exceeds the number of replay steps."""


class ReplayMismatchError(Exception):
    """Raised when replay-constrained output does not exactly match expected raw output."""


def _short_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]


def _first_mismatch_index(a: str, b: str) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def _format_mismatch_details(*, call_idx: int, expected: str, actual: str, traj_path: str | None) -> str:
    mi = _first_mismatch_index(expected, actual)
    exp_h = _short_hash(expected)
    act_h = _short_hash(actual)
    # Show a small window around mismatch (or tail if mismatch is near the end).
    if mi is None:
        mi = 0
    lo = max(0, mi - 40)
    hi = min(max(len(expected), len(actual)), mi + 40)
    exp_slice = expected[lo:hi]
    act_slice = actual[lo:hi]
    return (
        f"Replay mismatch at call {call_idx}: output != expected.\n"
        f"traj={traj_path}\n"
        f"expected_len={len(expected)} actual_len={len(actual)}\n"
        f"expected_sha256[:16]={exp_h} actual_sha256[:16]={act_h}\n"
        f"first_mismatch_index={mi}\n"
        f"expected_slice_repr={exp_slice!r}\n"
        f"actual_slice_repr={act_slice!r}\n"
        f"expected_tail_repr={expected[-120:]!r}\n"
        f"actual_tail_repr={actual[-120:]!r}"
    )


def _replay_normalize_actual(*, expected: str, actual: str) -> str:
    """
    Replay safety-net normalization.

    Some backends may keep generating after the grammar is satisfied, or append
    implementation-specific markers (e.g. "<tool_call>"). If the expected output
    matches the prefix of the actual output, truncate to expected.
    """
    if actual == expected:
        return actual
    if actual and expected and actual.startswith(expected):
        return expected
    # Common marker observed in logs.
    if actual.endswith("<tool_call>") and actual[: -len("<tool_call>")] == expected:
        return expected
    return actual


def _ebnf_escape_literal(s: str) -> str:
    """
    Escape a string literal for an EBNF grammar of the form: root ::= "<literal>".

    Notes:
    - Keep UTF-8 (do not hex-escape) to avoid xgrammar unicode issues.
    - Escape JSON/grammar-breaking characters to keep the grammar string valid.
    """
    # Order matters: backslashes first.
    s = s.replace("\\", "\\\\")
    s = s.replace('"', '\\"')
    s = s.replace("\n", "\\n")
    s = s.replace("\r", "\\r")
    s = s.replace("\t", "\\t")
    return s


def _build_ebnf_exact_match(expected_raw: str) -> str:
    # Exact-match constraint: only allow the entire expected string as output.
    return f'root ::= "{_ebnf_escape_literal(expected_raw)}"'


@dataclass
class SglangModelConfig:
    model_name: str = "GLM-4.7-Flash"
    base_url: str = "http://0.0.0.0:8020/v1"
    # api_key: str = "dummy"  # SGLang doesn't require API key
    skip_cost_calc: bool = True  # Keep compatibility with common configs
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    stream: bool = True  # Enable streaming responses
    stream_include_usage: bool = True  # Include usage in streaming responses when supported
    timeout: float = 3600.0  # Request timeout in seconds (default: 3600s)
    max_completion_tokens: int = 2048  # Maximum tokens to generate per response
    drop_params: bool = True  # Drop non-OpenAI params unless explicitly allowed

    def __post_init__(self) -> None:
        # Allow scripts to override endpoint without editing yaml.
        if (base_url := os.getenv("MSWEA_SGLANG_BASE_URL", "").strip()):
            self.base_url = base_url
        if (api_key := self.model_kwargs.pop("api_key", None)):
            self.api_key = api_key
        if (timeout := self.model_kwargs.pop("timeout", None)) is not None:
            self.timeout = float(timeout)
        if (stream := self.model_kwargs.pop("stream", None)) is not None:
            self.stream = bool(stream)
        if (include_usage := self.model_kwargs.pop("stream_include_usage", None)) is not None:
            self.stream_include_usage = bool(include_usage)
        if (max_tokens := self.model_kwargs.pop("max_completion_tokens", None)) is not None:
            self.max_completion_tokens = int(max_tokens)


class SglangModel:
    """Model class for SGLang inference server.

    This class provides an interface to SGLang (https://github.com/sgl-project/sglang),
    a fast serving framework for large language models and vision language models.

    SGLang exposes an OpenAI-compatible API, so we use the OpenAI client to communicate with it.

    Args:
        config_class: Configuration class to use (default: SglangModelConfig)
        **kwargs: Additional arguments to pass to the config class

    Example:
        >>> model = SglangModel(base_url="http://localhost:30000/v1", model_name="meta-llama/Llama-3.1-70B-Instruct")
        >>> response = model.query([{"role": "user", "content": "Hello!"}])
    """

    def __init__(self, *, config_class: type = SglangModelConfig, **kwargs):
        self.config = config_class(**kwargs)
        self.cost = 0.0  # SGLang doesn't have cost, set to 0
        self.n_calls = 0
        self._tokenize_cache: dict[str, int | None] = {}
        self._tokenize_failed = False

        # Override port in base_url if port is specified
        base_url = self.config.base_url

        # Initialize OpenAI client pointing to SGLang server
        self.base_url = base_url
        self.client = OpenAI(
            base_url=base_url,
            api_key="dummy",
            timeout=self.config.timeout,
        )
        # One entry per `query` / `query_stream_timed` call (for sglang_request_curves / reporting).
        self.call_metrics: list[dict[str, Any]] = []

        # -------------------------
        # Skill-style replay (EBNF)
        # -------------------------
        # This is implemented at the backend boundary:
        # - Load expected raw assistant outputs from traj
        # - Convert each expected raw output to an exact-match EBNF constraint
        # - Call the real backend under that constraint
        # - Parse actual raw output normally and exact-compare vs expected
        self._traj_replay_enabled: bool = bool(self.config.model_kwargs.pop("traj_replay_enable", False))
        self._traj_replay_stop_on_mismatch: bool = bool(self.config.model_kwargs.pop("traj_replay_stop_on_mismatch", True))
        self._traj_replay_max_tokens_margin: int = int(self.config.model_kwargs.pop("traj_replay_max_tokens_margin", 64))
        self._traj_replay_path: str | None = self.config.model_kwargs.pop("traj_replay_path", None)
        # Deprecated replay-only tokenizer knobs; consume them if older configs still pass them.
        self.config.model_kwargs.pop("traj_replay_tokenizer_model", None)
        self.config.model_kwargs.pop("traj_replay_tokenizer_trust_remote_code", None)

        self._traj_replay_idx: int = 0
        self._traj_expected_assistant_contents: list[str] = []
        self._traj_expected_raw_contents: list[str] = []
        self._traj_expected_reasoning_contents: list[str] = []
        self._traj_expected_completion_tokens: list[int | None] = []
        if self._traj_replay_enabled:
            if not self._traj_replay_path:
                raise ValueError("traj_replay_enable=true but traj_replay_path is missing in model_kwargs")
            self._load_traj_replay(self._traj_replay_path)

    def _load_traj_replay(self, traj_path: str) -> None:
        path = Path(traj_path)
        if not path.exists():
            raise FileNotFoundError(f"Trajectory replay file not found: {traj_path}")

        data = json.loads(path.read_text(encoding="utf-8"))
        messages = data.get("messages", [])
        if not isinstance(messages, list):
            raise ValueError(f"Invalid traj format: 'messages' must be a list in {traj_path}")

        assistant_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
        if not assistant_msgs:
            raise ValueError(f"Invalid traj format: no assistant messages found in {traj_path}")

        expected_contents: list[str] = []
        expected_raw_contents: list[str] = []
        expected_reasoning_contents: list[str] = []
        expected_cts: list[int | None] = []
        for i, m in enumerate(assistant_msgs):
            content = m.get("content", "")
            if not isinstance(content, str):
                raise ValueError(f"Invalid traj format: messages[{i}].content must be a string in {traj_path}")
            expected_contents.append(content)

            response = (m.get("extra") or {}).get("response", {})
            response_msg: dict[str, Any] = {}
            choices = response.get("choices") if isinstance(response, dict) else None
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message")
                if isinstance(msg, dict):
                    response_msg = msg
            reasoning = response_msg.get("reasoning_content") if response_msg else None
            if not isinstance(reasoning, str):
                reasoning = ""
            expected_reasoning_contents.append(reasoning)
            expected_raw_contents.append(reasoning + content)

            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            completion_tokens: int | None = None
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                try:
                    completion_tokens = int(usage["completion_tokens"])
                except (TypeError, ValueError):
                    completion_tokens = None
            expected_cts.append(completion_tokens)

        self._traj_expected_assistant_contents = expected_contents
        self._traj_expected_raw_contents = expected_raw_contents
        self._traj_expected_reasoning_contents = expected_reasoning_contents
        self._traj_expected_completion_tokens = expected_cts

    def _get_replay_expected(self) -> tuple[str, str, str, int | None]:
        if self._traj_replay_idx >= len(self._traj_expected_assistant_contents):
            raise ReplayExhaustedError(
                f"Replay exhausted at call index {self._traj_replay_idx}; "
                f"expected only {len(self._traj_expected_assistant_contents)} assistant turns."
            )
        expected_visible = self._traj_expected_assistant_contents[self._traj_replay_idx]
        expected_raw = self._traj_expected_raw_contents[self._traj_replay_idx]
        expected_reasoning = self._traj_expected_reasoning_contents[self._traj_replay_idx]
        expected_ct = self._traj_expected_completion_tokens[self._traj_replay_idx]
        return expected_raw, expected_visible, expected_reasoning, expected_ct

    def _maybe_inject_replay_constraint(self, kwargs: dict[str, Any]) -> str | None:
        """If replay is enabled, inject EBNF constraint and max token budget."""
        if not self._traj_replay_enabled:
            return None

        expected_raw, _, _, expected_ct = self._get_replay_expected()
        ebnf = _build_ebnf_exact_match(expected_raw)

        # Preserve router/request metadata from config and runtime kwargs, but
        # override ebnf for strict replay.
        extra_body = dict(self.config.model_kwargs.get("extra_body") or {})
        extra_body.update(dict(kwargs.get("extra_body") or {}))
        extra_body["ebnf"] = ebnf
        extra_body.setdefault("ignore_eos", True)
        extra_body.setdefault("separate_reasoning", False)
        kwargs["extra_body"] = extra_body
        kwargs.setdefault("temperature", 0)
        kwargs.pop("stop", None)

        # Match Search-R1 replay: keep the normal cap, but grow generously for long expected outputs.
        est_tokens = max(
            int(self.config.max_completion_tokens),
            len(expected_raw),
            (len(expected_raw) // 3) + int(self._traj_replay_max_tokens_margin),
        )
        if expected_ct is not None:
            est_tokens = max(est_tokens, int(expected_ct) + int(self._traj_replay_max_tokens_margin))
        # Respect user-provided max-token spelling to avoid sending both aliases.
        max_tokens_key = "max_tokens" if "max_tokens" in kwargs and "max_completion_tokens" not in kwargs else "max_completion_tokens"
        existing = kwargs.get(max_tokens_key)
        try:
            existing_int = int(existing) if existing is not None else None
        except (TypeError, ValueError):
            existing_int = None
        if existing_int is None:
            kwargs[max_tokens_key] = est_tokens
        else:
            kwargs[max_tokens_key] = max(existing_int, est_tokens)

        return expected_raw

    def _split_replay_actual(self, response_dump: dict[str, Any], fallback_content: str) -> tuple[str, str, str]:
        """Return (raw, visible_content, reasoning_content) from an OpenAI-style response dump."""
        msg: dict[str, Any] = {}
        choices = response_dump.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            maybe_msg = choices[0].get("message")
            if isinstance(maybe_msg, dict):
                msg = maybe_msg
        content = msg.get("content")
        reasoning = msg.get("reasoning_content")
        visible = content if isinstance(content, str) else fallback_content
        reasoning_text = reasoning if isinstance(reasoning, str) else ""
        return reasoning_text + visible, visible, reasoning_text

    def _apply_replay_step(
        self,
        expected_raw: str | None,
        actual_raw: str,
        *,
        actual_visible: str | None = None,
        response_dump: dict[str, Any] | None = None,
    ) -> str:
        """Advance replay index and enforce or normalize assistant text when replay is active."""
        if expected_raw is None:
            return actual_visible if actual_visible is not None else actual_raw
        call_idx = self._traj_replay_idx
        self._traj_replay_idx += 1
        expected_visible = self._traj_expected_assistant_contents[call_idx]
        expected_reasoning = self._traj_expected_reasoning_contents[call_idx]
        raw_norm = _replay_normalize_actual(expected=expected_raw, actual=actual_raw)
        if raw_norm != expected_raw:
            msg = _format_mismatch_details(
                call_idx=call_idx,
                expected=expected_raw,
                actual=actual_raw,
                traj_path=self._traj_replay_path,
            )
            if self._traj_replay_stop_on_mismatch:
                raise ReplayMismatchError(msg)
            logger.warning(msg)
            return actual_visible if actual_visible is not None else actual_raw

        if response_dump is not None:
            choices = response_dump.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message")
                if isinstance(msg, dict):
                    msg["content"] = expected_visible
                    if expected_reasoning:
                        msg["reasoning_content"] = expected_reasoning
        return expected_visible

    def _append_call_metrics(
        self,
        usage: dict[str, Any] | None,
        *,
        prefill_time_sec: float | None,
        decode_s: float | None,
        wait_s: float | None = None,
    ) -> None:
        pt, cached, ct = _parse_usage_token_fields(usage)
        self.call_metrics.append(
            {
                "prefill_tokens": pt,
                "cached_tokens": cached,
                "completion_tokens": ct,
                "prefill_time_sec": prefill_time_sec,
                "decode_s": decode_s,
                "wait_s": wait_s,
            }
        )

    def _filter_openai_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Filter parameters to only include those compatible with OpenAI API."""
        if not self.config.drop_params:
            return params
        # List of valid parameters for OpenAI chat completions API
        # Based on: https://platform.openai.com/docs/api-reference/chat/create
        valid_params = {
            "temperature",
            "top_p",
            "n",
            "stream",
            "stop",
            "max_tokens",
            "max_completion_tokens",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "user",
            "seed",
            "tools",
            "tool_choice",
            "response_format",
            "logprobs",
            "top_logprobs",
            "stream_options",
            # SGLang structured outputs constraints (EBNF/regex/json_schema, etc.)
            "extra_body",
        }
        filtered = {k: v for k, v in params.items() if k in valid_params}
        if filtered != params:
            dropped = set(params.keys()) - set(filtered.keys())
            logger.debug(f"Dropped incompatible parameters for OpenAI API: {dropped}")
        return filtered

    @retry(
        stop=stop_after_attempt(int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10"))),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        retry=retry_if_not_exception_type(
            (
                KeyboardInterrupt,
                ContextLengthExceededError,
            )
        ),
    )
    def _query(self, messages: list[dict[str, str]], **kwargs):
        """Internal query method with retry logic."""
        try:
            # Merge config model_kwargs and runtime kwargs, then filter for OpenAI compatibility
            all_params = self.config.model_kwargs | kwargs

            # Add stream parameter from config if not explicitly provided
            if "stream" not in all_params:
                all_params["stream"] = self.config.stream
            if all_params.get("stream") and self.config.stream_include_usage and "stream_options" not in all_params:
                all_params["stream_options"] = {"include_usage": True}

            # Add max_completion_tokens from config if not explicitly provided
            if "max_completion_tokens" not in all_params and "max_tokens" not in all_params:
                all_params["max_completion_tokens"] = self.config.max_completion_tokens

            filtered_params = self._filter_openai_params(all_params)

            return self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                **filtered_params
            )
        except BadRequestError as e:
            # Check if this is a context length exceeded error
            error_message = str(e)
            if "maximum context length" in error_message.lower() or "context length" in error_message.lower():
                logger.error(f"Context length exceeded: {error_message}")
                raise ContextLengthExceededError(error_message) from e
            logger.error(f"Bad request error querying SGLang server: {e}")
            raise
        except Exception as e:
            logger.error(f"Error querying SGLang server: {e}")
            raise

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        """Query the SGLang model with a list of messages.

        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            **kwargs: Additional arguments to pass to the completion API

        Returns:
            Dictionary with 'content' and 'extra' keys
        """
        expected_raw = self._maybe_inject_replay_constraint(kwargs)
        if expected_raw is not None:
            kwargs["stream"] = False
        response = self._query(messages, **kwargs)

        # Track calls but no cost for SGLang
        self.n_calls += 1
        cost = 0.0  # No cost for SGLang
        self.cost += cost
        GLOBAL_MODEL_STATS.add(cost)

        # Check if streaming is enabled
        use_stream = kwargs.get("stream", self.config.stream)

        if use_stream:
            # Handle streaming response
            content_chunks = []
            full_response = None
            usage_dict: dict[str, Any] | None = None

            for chunk in response:
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, 'content') and delta.content:
                        content_chunks.append(delta.content)
                    elif hasattr(delta, "reasoning_content") and delta.reasoning_content:
                        # Some backends stream text in reasoning_content (content may be empty).
                        content_chunks.append(delta.reasoning_content)
                # Keep the last chunk for metadata
                full_response = chunk
                u = _usage_dict_from_response_obj(chunk)
                if u:
                    usage_dict = u

            content = "".join(content_chunks)
            content = self._apply_replay_step(expected_raw, content)
            response_dump = full_response.model_dump() if full_response else {}

            server_timing = _extract_request_timing(response_dump)
            self._append_call_metrics(
                usage_dict,
                prefill_time_sec=server_timing.get("prefill_time"),
                decode_s=server_timing.get("decode_time"),
                wait_s=server_timing.get("waiting_time"),
            )

            return {
                "content": content,
                "extra": {
                    "response": response_dump,
                    "streamed": True,
                },
            }
        else:
            response_dump = response.model_dump()
            ud = response_dump.get("usage")
            msg = response.choices[0].message
            content = getattr(msg, "content", None) or ""
            if not content:
                content = getattr(msg, "reasoning_content", None) or ""
            actual_raw, actual_visible, _ = self._split_replay_actual(response_dump, content)
            content = self._apply_replay_step(
                expected_raw,
                actual_raw,
                actual_visible=actual_visible,
                response_dump=response_dump,
            )
            server_timing = _extract_request_timing(response_dump)
            self._append_call_metrics(
                ud if isinstance(ud, dict) else None,
                prefill_time_sec=server_timing.get("prefill_time"),
                decode_s=server_timing.get("decode_time"),
                wait_s=server_timing.get("waiting_time"),
            )
            return {
                "content": content,
                "extra": {
                    "response": response_dump,
                    "streamed": False,
                },
            }

    def query_stream_timed(self, messages: list[dict[str, str]], **kwargs) -> tuple[dict, dict[str, float]]:
        """Query with timing metadata.

        Replay requests are forced to non-streaming so kvcached/SGLang can
        attach response.sglext.timing via its non-streaming response patch.
        Non-replay requests keep the previous streaming default.

        Returns:
            (response_dict, timing_dict)
        """
        kwargs = dict(kwargs)
        expected_raw = self._maybe_inject_replay_constraint(kwargs)
        if expected_raw is not None:
            kwargs["stream"] = False
        else:
            kwargs.setdefault("stream", True)

        start_time = time.time()
        use_stream = bool(kwargs.get("stream"))
        response = self._query(messages, **kwargs)

        # Track calls but no cost for SGLang
        self.n_calls += 1
        cost = 0.0
        self.cost += cost
        GLOBAL_MODEL_STATS.add(cost)

        if use_stream:
            content_chunks: list[str] = []
            full_response = None
            first_token_ts: float | None = None
            for chunk in response:
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, "content") and delta.content:
                        if first_token_ts is None:
                            first_token_ts = time.time()
                        content_chunks.append(delta.content)
                    elif hasattr(delta, "reasoning_content") and delta.reasoning_content:
                        if first_token_ts is None:
                            first_token_ts = time.time()
                        # Some backends stream text in reasoning_content (content may be empty).
                        content_chunks.append(delta.reasoning_content)
                full_response = chunk

            last_token_ts = time.time()
            if first_token_ts is None:
                first_token_ts = last_token_ts

            content = "".join(content_chunks)
            response_dump = full_response.model_dump() if full_response else {}
            prefill_time_sec = max(0.0, first_token_ts - start_time)
            decode_s = max(0.0, last_token_ts - first_token_ts)
            usage_dict = _usage_dict_from_response_obj(full_response)
            server_timing = _extract_request_timing(response_dump)
        else:
            response_dump = response.model_dump() if hasattr(response, "model_dump") else {}
            try:
                msg = response.choices[0].message
                content = getattr(msg, "content", None) or ""
                if not content:
                    content = getattr(msg, "reasoning_content", None) or ""
            except Exception:
                content = ""
            usage_dict = response_dump.get("usage") if isinstance(response_dump, dict) else None
            end = time.time()
            first_token_ts = last_token_ts = end
            prefill_time_sec = max(0.0, first_token_ts - start_time)
            decode_s = max(0.0, last_token_ts - first_token_ts)
            server_timing = _extract_request_timing(response_dump)

        wait_s = None
        if server_timing:
            wait_s = server_timing.get("waiting_time")
            prefill_time_sec = server_timing.get("prefill_time", prefill_time_sec)
            decode_s = server_timing.get("decode_time", decode_s)

        if not use_stream:
            actual_raw, actual_visible, _ = self._split_replay_actual(response_dump, content)
            content = self._apply_replay_step(
                expected_raw,
                actual_raw,
                actual_visible=actual_visible,
                response_dump=response_dump,
            )
        else:
            content = self._apply_replay_step(expected_raw, content)

        self._append_call_metrics(usage_dict, prefill_time_sec=prefill_time_sec, decode_s=decode_s, wait_s=wait_s)

        return (
            {
                "content": content,
                "extra": {
                    "response": response_dump,
                    "streamed": use_stream,
                },
            },
            {
                "first_token_ts": first_token_ts,
                "last_token_ts": last_token_ts,
                "prefill_s": prefill_time_sec,
                "decode_s": decode_s,
                "wait_s": wait_s,
            },
        )

    def get_template_vars(self) -> dict[str, Any]:
        """Get template variables for this model instance."""
        return asdict(self.config) | {"n_model_calls": self.n_calls, "model_cost": self.cost}
