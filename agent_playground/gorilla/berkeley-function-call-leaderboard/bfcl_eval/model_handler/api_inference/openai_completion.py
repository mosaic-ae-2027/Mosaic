import json
import os
import time
from typing import Any

from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.model_handler.utils import (
    convert_to_function_call,
    convert_to_tool,
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    format_execution_results_prompting,
    retry_with_backoff,
    system_prompt_pre_processing_chat_model,
)
from openai import OpenAI, RateLimitError


class OpenAICompletionsHandler(BaseHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.OPENAI_COMPLETIONS
        self.client = OpenAI(**self._build_client_kwargs())

    def _build_client_kwargs(self):
        """Collect OpenAI client keyword arguments from environment variables, but only
        include them if they are actually present so that we keep the call minimal
        and rely on the OpenAI SDK's own defaults when possible."""

        kwargs = {}

        if api_key := os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = api_key

        if base_url := os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = base_url

        if headers_env := os.getenv("OPENAI_DEFAULT_HEADERS"):
            kwargs["default_headers"] = json.loads(headers_env)

        return kwargs

    @staticmethod
    def _get_message_field(message: Any, field_name: str, default=None):
        if isinstance(message, dict):
            return message.get(field_name, default)

        value = getattr(message, field_name, None)
        if value is not None:
            return value

        model_extra = getattr(message, "model_extra", None)
        if isinstance(model_extra, dict) and field_name in model_extra:
            return model_extra[field_name]

        return default

    def _extract_reasoning_content_from_message(self, message: Any) -> str:
        reasoning_content = self._get_message_field(message, "reasoning_content", "")

        if reasoning_content:
            return str(reasoning_content)

        reasoning_details = self._get_message_field(message, "reasoning_details", None)
        if not reasoning_details:
            return ""

        if isinstance(reasoning_details, str):
            return reasoning_details

        if isinstance(reasoning_details, list):
            fragments = []
            for item in reasoning_details:
                if isinstance(item, str):
                    fragments.append(item)
                    continue

                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        fragments.append(str(text))
                        continue

                    summary = item.get("summary")
                    if isinstance(summary, list):
                        fragments.extend(
                            str(summary_item.get("text", ""))
                            for summary_item in summary
                            if isinstance(summary_item, dict)
                            and summary_item.get("text")
                        )

            return "\n".join(fragment for fragment in fragments if fragment)

        return ""

    @staticmethod
    def _stringify_message_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False)

    @staticmethod
    def _normalize_tool_arguments(arguments: Any):
        if not isinstance(arguments, str):
            return arguments

        try:
            return json.loads(arguments)
        except Exception:
            return arguments

    def _build_raw_content_from_message(self, message: Any) -> str:
        content = self._stringify_message_content(
            self._get_message_field(message, "content", "")
        )
        reasoning_content = self._extract_reasoning_content_from_message(message)
        tool_calls = self._get_message_field(message, "tool_calls", []) or []

        parts: list[str] = []
        content_has_think = "<think>" in content and "</think>" in content
        if reasoning_content and not content_has_think:
            parts.append(f"<think>\n{reasoning_content}\n</think>")
        if content:
            parts.append(content)

        for tool_call in tool_calls:
            function = self._get_message_field(tool_call, "function", {}) or {}
            name = self._get_message_field(function, "name", "")
            arguments = self._normalize_tool_arguments(
                self._get_message_field(function, "arguments", {})
            )
            if not name:
                continue

            parts.append(
                "<tool_call>\n"
                + json.dumps(
                    {"name": name, "arguments": arguments},
                    ensure_ascii=False,
                )
                + "\n</tool_call>"
            )

        return "\n\n".join(part for part in parts if part).strip()

    def _add_reasoning_and_raw_content_from_message(
        self, api_response: Any, response_data: dict
    ) -> None:
        message = self._extract_message_from_response(api_response)
        if message is None:
            return

        reasoning_content = self._extract_reasoning_content_from_message(message)
        if reasoning_content:
            response_data["reasoning_content"] = reasoning_content

        raw_content = self._build_raw_content_from_message(message)
        if raw_content:
            response_data["raw_content"] = raw_content

    @staticmethod
    def _extract_usage_token(usage: Any, field_name: str) -> int:
        if usage is None:
            return 0
        if isinstance(usage, dict):
            return int(usage.get(field_name, 0) or 0)
        return int(getattr(usage, field_name, 0) or 0)

    @staticmethod
    def _extract_first_choice(api_response: Any):
        choices = getattr(api_response, "choices", None)
        if choices is None and isinstance(api_response, dict):
            choices = api_response.get("choices")
        if not choices:
            return None
        return choices[0]

    def _extract_message_from_response(self, api_response: Any):
        first_choice = self._extract_first_choice(api_response)
        if first_choice is None:
            return None
        if isinstance(first_choice, dict):
            return first_choice.get("message")
        return getattr(first_choice, "message", None)

    def decode_ast(self, result, language, has_tool_call_tag):
        if self.is_fc_model:
            decoded_output = []
            for invoked_function in result:
                name = list(invoked_function.keys())[0]
                params = json.loads(invoked_function[name])
                decoded_output.append({name: params})
            return decoded_output
        else:
            return default_decode_ast_prompting(result, language, has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag):
        if self.is_fc_model:
            if result is None:
                return []
            if isinstance(result, str):
                return []
            return convert_to_function_call(result)
        else:
            return default_decode_execute_prompting(result)

    @retry_with_backoff(error_type=RateLimitError)
    def generate_with_backoff(self, **kwargs):
        start_time = time.time()
        api_response = self.client.chat.completions.create(**kwargs)
        end_time = time.time()

        return api_response, end_time - start_time

    #### FC methods ####

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}

        kwargs = {
            "messages": message,
            "model": self.model_name,
            "temperature": self.temperature,
            "store": False,
        }

        if len(tools) > 0:
            kwargs["tools"] = tools

        return self.generate_with_backoff(**kwargs)

    def _pre_query_processing_FC(self, inference_data: dict, test_entry: dict) -> dict:
        inference_data["message"] = []
        return inference_data

    def _compile_tools(self, inference_data: dict, test_entry: dict) -> dict:
        functions: list = test_entry["function"]

        tools = convert_to_tool(functions, GORILLA_TO_OPENAPI, self.model_style)

        inference_data["tools"] = tools

        return inference_data

    def _parse_query_response_FC(self, api_response: Any) -> dict:
        message = self._extract_message_from_response(api_response)
        tool_calls = self._get_message_field(message, "tool_calls", []) or []

        if tool_calls:
            model_responses = []
            tool_call_ids = []
            for func_call in tool_calls:
                function = self._get_message_field(func_call, "function", {}) or {}
                function_name = self._get_message_field(function, "name", "")
                function_arguments = self._get_message_field(function, "arguments", "")
                if not function_name:
                    continue
                model_responses.append({function_name: function_arguments})
                tool_call_id = self._get_message_field(func_call, "id", "")
                if tool_call_id:
                    tool_call_ids.append(tool_call_id)
        else:
            model_responses = self._stringify_message_content(
                self._get_message_field(message, "content", "")
            )
            tool_call_ids = []

        model_responses_message_for_chat_history = (
            message
            if message is not None
            else {
                "role": "assistant",
                "content": model_responses if isinstance(model_responses, str) else "",
            }
        )
        usage = getattr(api_response, "usage", None)

        return {
            "model_responses": model_responses,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "tool_call_ids": tool_call_ids,
            "input_token": self._extract_usage_token(usage, "prompt_tokens"),
            "output_token": self._extract_usage_token(usage, "completion_tokens"),
        }

    def add_first_turn_message_FC(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_FC(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_FC(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_FC(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        # Add the execution results to the current round result, one at a time
        for execution_result, tool_call_id in zip(
            execution_results, model_response_data["tool_call_ids"]
        ):
            tool_message = {
                "role": "tool",
                "content": execution_result,
                "tool_call_id": tool_call_id,
            }
            inference_data["message"].append(tool_message)

        return inference_data

    def _add_reasoning_content_if_available_FC(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        # Original assistant message object (contains `reasoning_content` on DeepSeek).
        message = self._extract_message_from_response(api_response)
        if message is None:
            return

        # Preserve tool_call information but strip the unsupported `reasoning_content` field before inserting into chat history.
        tool_calls = self._get_message_field(message, "tool_calls", []) or []
        if tool_calls:
            assistant_message = {
                "role": "assistant",
                "content": self._get_message_field(message, "content", None),
                "tool_calls": [
                    {
                        "id": self._get_message_field(tool_call, "id", ""),
                        "type": self._get_message_field(tool_call, "type", "function"),
                        "function": {
                            "name": self._get_message_field(
                                self._get_message_field(tool_call, "function", {}) or {},
                                "name",
                                "",
                            ),
                            "arguments": self._get_message_field(
                                self._get_message_field(tool_call, "function", {}) or {},
                                "arguments",
                                "",
                            ),
                        },
                    }
                    for tool_call in tool_calls
                ],
            }
            response_data["model_responses_message_for_chat_history"] = assistant_message

        # If no tool_calls, we still need to strip reasoning_content.
        elif self._extract_reasoning_content_from_message(message):
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": self._get_message_field(message, "content", ""),
            }

        # Capture the reasoning trace so it can be logged to the local result file.
        reasoning_content = self._extract_reasoning_content_from_message(message)
        if reasoning_content:
            response_data["reasoning_content"] = reasoning_content

    #### Prompting methods ####

    def _query_prompting(self, inference_data: dict):
        inference_data["inference_input_log"] = {"message": repr(inference_data["message"])}

        return self.generate_with_backoff(
            messages=inference_data["message"],
            model=self.model_name,
            temperature=self.temperature,
            store=False,
        )

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        test_entry_id: str = test_entry["id"]

        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0], functions, test_entry_id
        )

        return {"message": []}

    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        message = self._extract_message_from_response(api_response)
        usage = getattr(api_response, "usage", None)
        return {
            "model_responses": self._stringify_message_content(
                self._get_message_field(message, "content", "")
            ),
            "model_responses_message_for_chat_history": (
                message
                if message is not None
                else {"role": "assistant", "content": ""}
            ),
            "input_token": self._extract_usage_token(usage, "prompt_tokens"),
            "output_token": self._extract_usage_token(usage, "completion_tokens"),
        }

    def add_first_turn_message_prompting(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_prompting(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_prompting(
        self, inference_data: dict, execution_results: list[str], model_response_data: dict
    ) -> dict:
        formatted_results_message = format_execution_results_prompting(
            inference_data, execution_results, model_response_data
        )
        inference_data["message"].append(
            {"role": "user", "content": formatted_results_message}
        )

        return inference_data

    def _add_reasoning_content_if_available_prompting(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        message = self._extract_message_from_response(api_response)
        if message is None:
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": str(response_data.get("model_responses", "")),
            }
            return
        reasoning_content = self._extract_reasoning_content_from_message(message)
        if reasoning_content:
            response_data["reasoning_content"] = reasoning_content
            # Reasoning content should not be included in the chat history
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": str(response_data["model_responses"]),
            }
