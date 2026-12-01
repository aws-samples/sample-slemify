"""The thinking field of every Bedrock Converse call follows the model id:
Claude Sonnet 5.5 takes "between_tools" and rejects "disabled", Claude Sonnet 5
takes "disabled" and rejects "between_tools". The price table charges both at
the same list price. No test calls AWS."""
import importlib
import os
import unittest
from unittest import mock

from tests import _path
import bedrock_region
from agent import classify, config, gate

run_eval = _path.load_script("eval/run_eval.py", "run_eval_for_thinking")
make_recall_set = _path.load_script("eval/make_recall_set.py", "make_recall_set_for_thinking")

SONNET_5 = "global.anthropic.claude-sonnet-5"
SONNET_5_5 = "global.anthropic.claude-sonnet-5-5"
DISABLED = {"thinking": {"type": "disabled"}}
BETWEEN_TOOLS = {"thinking": {"type": "between_tools"}}
REPLY = {"output": {"message": {"content": [{"text": "action"}]}},
         "usage": {"inputTokens": 1, "outputTokens": 1}}


class ThinkingOffTest(unittest.TestCase):
    def test_sonnet_5_5_gets_between_tools(self):
        self.assertEqual(bedrock_region.thinking_off(SONNET_5_5), BETWEEN_TOOLS)
        self.assertEqual(bedrock_region.thinking_off("anthropic.claude-sonnet-5-5"), BETWEEN_TOOLS)
        arn = "arn:aws:bedrock:us-west-2:111122223333:inference-profile/us.anthropic.claude-sonnet-5-5"
        self.assertEqual(bedrock_region.thinking_off(arn), BETWEEN_TOOLS)

    def test_sonnet_5_gets_disabled(self):
        self.assertEqual(bedrock_region.thinking_off(SONNET_5), DISABLED)
        self.assertEqual(bedrock_region.thinking_off("anthropic.claude-sonnet-5"), DISABLED)

    def test_each_call_returns_a_new_dict(self):
        first = bedrock_region.thinking_off(SONNET_5_5)
        first["thinking"]["type"] = "changed"
        self.assertEqual(bedrock_region.thinking_off(SONNET_5_5), BETWEEN_TOOLS)

    def test_config_exposes_the_helper(self):
        self.assertIs(config.thinking_off, bedrock_region.thinking_off)


class ExtraFieldsFollowModelTest(unittest.TestCase):
    def reload_config(self, model):
        env = {"LLM_MODEL": model} if model else {}
        with mock.patch.dict(os.environ, env):
            if not model:
                os.environ.pop("LLM_MODEL", None)
            importlib.reload(config)
        return config.BEDROCK_EXTRA_FIELDS

    def tearDown(self):
        # Restore the module for the other tests, from the unpatched environment.
        importlib.reload(config)

    def test_extra_fields_follow_llm_model(self):
        self.assertEqual(self.reload_config(SONNET_5_5), BETWEEN_TOOLS)
        self.assertEqual(self.reload_config(SONNET_5), DISABLED)

    def test_the_default_model_is_sonnet_5_5(self):
        self.assertEqual(self.reload_config(None), BETWEEN_TOOLS)
        self.assertEqual(config.LLM_MODEL, SONNET_5_5)
        self.assertEqual(config.GATE_MODEL, SONNET_5_5)


class CallSiteTest(unittest.TestCase):
    def converse_kwargs(self, model, call):
        client = mock.Mock()
        client.converse.return_value = REPLY
        with mock.patch.object(config, "bedrock", client), \
                mock.patch.object(config, "LLM_MODEL", model), \
                mock.patch.object(config, "GATE_MODEL", model), \
                mock.patch.object(config, "BEDROCK_EXTRA_FIELDS", bedrock_region.thinking_off(model)), \
                mock.patch.object(config, "TRIAGE", "llm"):
            call()
        return client.converse.call_args.kwargs

    def test_triage_sends_the_field_for_its_model(self):
        for model, want in ((SONNET_5_5, BETWEEN_TOOLS), (SONNET_5, DISABLED)):
            kw = self.converse_kwargs(model, lambda: classify._classify_llm("scale my pods"))
            self.assertEqual(kw["additionalModelRequestFields"], want)
            self.assertEqual(kw["inferenceConfig"], {"maxTokens": 32})

    def test_intent_sends_the_field_for_its_model(self):
        for model, want in ((SONNET_5_5, BETWEEN_TOOLS), (SONNET_5, DISABLED)):
            kw = self.converse_kwargs(model, lambda: classify.classify_intent("check my cluster"))
            self.assertEqual(kw["additionalModelRequestFields"], want)
            self.assertEqual(kw["inferenceConfig"], {"maxTokens": 5})

    def test_gate_follows_the_gate_model_not_the_llm_model(self):
        client = mock.Mock()
        client.converse.return_value = {"output": {"message": {"content": [{"text": '{"verdict": "pass"}'}]}},
                                        "usage": {"inputTokens": 1, "outputTokens": 1}}
        with mock.patch.object(config, "bedrock", client), \
                mock.patch.object(config, "LLM_MODEL", SONNET_5), \
                mock.patch.object(config, "BEDROCK_EXTRA_FIELDS", DISABLED), \
                mock.patch.object(config, "GATE_MODEL", SONNET_5_5):
            gate.llm_gate("q", "draft", "ctx")
        kw = client.converse.call_args.kwargs
        self.assertEqual(kw["modelId"], SONNET_5_5)
        self.assertEqual(kw["additionalModelRequestFields"], BETWEEN_TOOLS)
        self.assertEqual(kw["inferenceConfig"], {"maxTokens": 200})

    def test_judge_sends_the_field_for_its_model(self):
        for model, want in ((SONNET_5_5, BETWEEN_TOOLS), (SONNET_5, DISABLED)):
            client = mock.Mock()
            client.converse.return_value = {"output": {"message": {"content": [{"text": '{"verdict": "pass"}'}]}}}
            with mock.patch.object(run_eval, "_bedrock", client), \
                    mock.patch.object(run_eval, "JUDGE_MODEL", model), \
                    mock.patch.object(run_eval, "fetch_reference", return_value="ref"):
                run_eval.judge({"query": "q", "must_include": []}, "answer")
            kw = client.converse.call_args.kwargs
            self.assertEqual(kw["modelId"], model)
            self.assertEqual(kw["additionalModelRequestFields"], want)
            self.assertEqual(kw["inferenceConfig"], {"maxTokens": 800})

    def test_recall_set_sends_the_field_for_its_model(self):
        chunk = {"source": "karpenter", "section": "s", "text": "text"}
        for model, want in ((SONNET_5_5, BETWEEN_TOOLS), (SONNET_5, DISABLED)):
            client = mock.Mock()
            client.converse.return_value = {"output": {"message": {"content": [{"text": "a question"}]}}}
            make_recall_set.ask(client, model, chunk)
            kw = client.converse.call_args.kwargs
            self.assertEqual(kw["additionalModelRequestFields"], want)
            self.assertEqual(kw["inferenceConfig"], {"maxTokens": 120})


class PriceTableTest(unittest.TestCase):
    def test_both_sonnet_ids_list_at_two_and_ten_dollars(self):
        for model in (SONNET_5, SONNET_5_5, "us.anthropic.claude-sonnet-5-5"):
            self.assertEqual(config.price_per_million(model), (2.00, 10.00), model)

    def test_a_call_is_charged_at_the_list_price(self):
        p_in, p_out = config.price_per_million(SONNET_5_5)
        self.assertAlmostEqual(1_000_000 * p_in / 1e6 + 1_000_000 * p_out / 1e6, 12.00)


if __name__ == "__main__":
    unittest.main()
