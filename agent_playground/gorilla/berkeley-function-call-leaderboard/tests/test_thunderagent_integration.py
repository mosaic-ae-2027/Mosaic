import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from overrides import override


class _DummyTokenizer:
    @staticmethod
    def tokenize(text):
        return list(str(text or ""))


class _DummyOSSHandler(OSSHandler):
    @override
    def _format_prompt(self, messages, function):
        return "formatted prompt"


class OSSHandlerThunderAgentTest(unittest.TestCase):
    def _make_handler(self, **kwargs):
        openai_patch = patch(
            "bfcl_eval.model_handler.local_inference.base_oss_handler.OpenAI"
        )
        mocked_openai = openai_patch.start()
        self.addCleanup(openai_patch.stop)
        mocked_openai.return_value = SimpleNamespace(
            completions=SimpleNamespace(create=MagicMock())
        )

        handler = _DummyOSSHandler(
            model_name="dummy-model",
            temperature=0.1,
            registry_name="dummy-model",
            is_fc_model=False,
            **kwargs,
        )
        handler.tokenizer = _DummyTokenizer()
        handler.max_context_length = 4096
        handler.model_path_or_id = "dummy-model"
        return handler

    @patch.dict(
        os.environ,
        {
            "LOCAL_SERVER_ENDPOINT": "localhost",
            "LOCAL_SERVER_PORT": "8000",
            "THUNDER_AGENT_PORT": "9000",
        },
        clear=False,
    )
    def test_enable_thunderagent_uses_router_for_inference_but_engine_for_flush(self):
        handler = self._make_handler(backend="sglang", enable_thunderagent=True)

        self.assertEqual(handler.engine_base_url, "http://localhost:8000/v1")
        self.assertEqual(handler.inference_base_url, "http://localhost:9000/v1")
        self.assertEqual(handler.base_url, "http://localhost:9000/v1")
        self.assertEqual(
            handler._get_cache_flush_url(), "http://localhost:8000/flush_cache"
        )
        self.assertFalse(handler._sglang_session_enabled())

    @patch.dict(
        os.environ,
        {
            "LOCAL_SERVER_ENDPOINT": "localhost",
            "LOCAL_SERVER_PORT": "8000",
            "THUNDER_AGENT_PORT": "9000",
            "REMOTE_OPENAI_BASE_URL": "https://remote.example/v1",
        },
        clear=False,
    )
    def test_enable_thunderagent_rejects_remote_openai_base_url(self):
        with self.assertRaisesRegex(
            ValueError, "cannot be combined with REMOTE_OPENAI_BASE_URL"
        ):
            self._make_handler(backend="vllm", enable_thunderagent=True)

    @patch.dict(
        os.environ,
        {
            "LOCAL_SERVER_ENDPOINT": "localhost",
            "LOCAL_SERVER_PORT": "8000",
            "THUNDER_AGENT_PORT": "9000",
        },
        clear=False,
    )
    @patch("bfcl_eval.model_handler.local_inference.base_oss_handler.requests.post")
    def test_close_inference_session_releases_program_in_thunderagent_mode(
        self, mock_post
    ):
        handler = self._make_handler(backend="sglang", enable_thunderagent=True)
        test_entry = {"id": "multi_turn_base_1"}

        session = handler._open_inference_session(test_entry)
        handler._close_inference_session(test_entry, session)

        self.assertIsNone(session)
        mock_post.assert_called_once_with(
            "http://localhost:9000/programs/release",
            headers={},
            json={"program_id": "bfcl:multi_turn_base_1"},
            timeout=5,
        )
        self.assertEqual(handler._get_current_program_id(), "")

    @patch.dict(
        os.environ,
        {
            "LOCAL_SERVER_ENDPOINT": "localhost",
            "LOCAL_SERVER_PORT": "8000",
            "THUNDER_AGENT_PORT": "9000",
        },
        clear=False,
    )
    def test_query_prompting_merges_program_id_with_replay_extra_body(self):
        handler = self._make_handler(backend="sglang", enable_thunderagent=True)
        captured = {}

        def _fake_create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(text="<tool_call>{}</tool_call>")],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
            )

        handler.client = SimpleNamespace(
            completions=SimpleNamespace(create=_fake_create)
        )
        handler._open_inference_session({"id": "multi_turn_base_2"})

        handler._query_prompting(
            {
                "message": [{"role": "user", "content": "hello"}],
                "function": [],
                "replay_expected_output": "<tool_call>{}</tool_call>",
                "replay_constraint": "regex",
                "replay_test_id": "multi_turn_base_2",
            }
        )

        extra_body = captured["extra_body"]
        self.assertEqual(extra_body["program_id"], "bfcl:multi_turn_base_2")
        self.assertEqual(extra_body["regex"], "^<tool_call>\\{\\}</tool_call>$")
        self.assertTrue(extra_body["ignore_eos"])
        self.assertNotIn("session_id", extra_body)


if __name__ == "__main__":
    unittest.main()
