import json
import re
from typing import Any

from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import convert_to_function_call
from overrides import override


class LlamaHandler(OSSHandler):
    """
    This the handler for the Llama models in function calling mode.
    According to the Llama model card, function calling should be handled differently
    than what is suggested by the standard Hugging Face chat template.
    For more details, see:
    https://www.llama.com/docs/model-cards-and-prompt-formats/llama4_omni/#-zero-shot-function-calling---system-message-
    This applies to all Llama 3 and Llama 4 series models, except for Llama 3.1.

    In addition, because Llama uses the same system prompt as the default BFCL system
    prompt that's normally provided to the model in "prompt mode", the constructed
    formatted prompt string remains same in both modes.
    As a result, we will not have separate "prompt mode" for Llama models to avoid confusion.
    """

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
        self.model_name_huggingface = model_name.replace("-FC", "")

    @override
    def _format_prompt(self, messages, function):
        is_llama4 = "Llama-4" in self.model_name

        if is_llama4:
            header_start, header_end, eot = "<|header_start|>", "<|header_end|>", "<|eot|>"
        else:
            header_start, header_end, eot = "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"

        formatted_prompt = "<|begin_of_text|>"

        for message in messages:
            role = message["role"]
            content = message.get("content") or ""

            if role in ("user", "system", "ipython"):
                formatted_prompt += f"{header_start}{role}{header_end}\n\n{content.strip()}{eot}"

            elif role == "assistant":
                reasoning_content = message.get("reasoning_content", "")
                if not reasoning_content and "</think>" in content:
                    parts = content.split("</think>")
                    reasoning_content = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = parts[-1].lstrip("\n")

                assistant_body = ""
                if reasoning_content:
                    assistant_body += f"<think>\n{reasoning_content.strip()}\n</think>\n\n"

                tool_calls = message.get("tool_calls", [])
                if tool_calls:
                    for tc in tool_calls:
                        fn = tc.get("function", tc)
                        arguments = fn.get("arguments", {})
                        if not isinstance(arguments, str):
                            arguments = json.dumps(arguments)
                        assistant_body += f'<tool_call>\n{{"name": "{fn["name"]}", "arguments": {arguments}}}\n</tool_call>'
                else:
                    assistant_body += content.strip()

                formatted_prompt += f"{header_start}assistant{header_end}\n\n{assistant_body}{eot}"

        formatted_prompt += f"{header_start}assistant{header_end}\n\n"
        return formatted_prompt

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        model_response = self._maybe_truncate_vllm_replay_text(api_response.choices[0].text)
        extracted_tool_calls = self._extract_tool_calls(model_response)

        reasoning_content = ""
        cleaned_response = model_response
        if "</think>" in model_response:
            parts = model_response.split("</think>")
            reasoning_content = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
            cleaned_response = parts[-1].lstrip("\n")

        if extracted_tool_calls:
            model_responses_message_for_chat_history = {
                "role": "assistant",
                "content": "",
                "tool_calls": extracted_tool_calls,
                "reasoning_content": reasoning_content,
            }
        else:
            model_responses_message_for_chat_history = {
                "role": "assistant",
                "content": cleaned_response,
                "reasoning_content": reasoning_content,
            }

        return {
            "model_responses": cleaned_response,
            "reasoning_content": reasoning_content,
            "raw_content": model_response,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        tool_calls = self._extract_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(item, dict) for item in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        return [
            {call["name"]: {k: v for k, v in call["arguments"].items()}}
            for call in tool_calls
        ]

    @override
    def decode_execute(self, result, has_tool_call_tag):
        tool_calls = self._extract_tool_calls(result)
        if not isinstance(tool_calls, list) or any(not isinstance(item, dict) for item in tool_calls):
            raise ValueError(f"Model did not return a list of function calls: {result}")
        decoded_result = [{item["name"]: item["arguments"]} for item in tool_calls]
        return convert_to_function_call(decoded_result)

    @override
    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    @override
    def _add_execution_results_prompting(
        self, inference_data: dict, execution_results: list[str], model_response_data: dict
    ) -> dict:
        for execution_result in execution_results:
            inference_data["message"].append(
                {
                    "role": "ipython",
                    "content": execution_result,
                }
            )
        return inference_data

    @staticmethod
    def _extract_tool_calls(input_string):
        # Strip <think>...</think> before searching for tool calls
        stripped = re.sub(r"<think>.*?</think>", "", input_string, flags=re.DOTALL)
        pattern = r"<tool_call>\n(.*?)\n</tool_call>"
        matches = re.findall(pattern, stripped, re.DOTALL)
        result = []
        for match in matches:
            try:
                result.append(json.loads(match))
            except Exception:
                pass
        return result
