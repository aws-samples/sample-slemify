"""The thinking field of the pipeline's Bedrock calls follows the model id:
Claude Sonnet 5.5 takes "between_tools" and rejects "disabled", Claude Sonnet 5
takes "disabled" and rejects "between_tools". "claude-sonnet-5" is a substring
of "claude-sonnet-5-5", so the pair-generation guard needs the helper to tell
them apart. No test calls AWS. Run from this directory:
python3 -m unittest test_thinking_off -v
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
import bedrock_region  # noqa: E402
import main  # noqa: E402
import report  # noqa: E402

SONNET_5 = "global.anthropic.claude-sonnet-5"
SONNET_5_5 = "global.anthropic.claude-sonnet-5-5"
DISABLED = {"thinking": {"type": "disabled"}}
BETWEEN_TOOLS = {"thinking": {"type": "between_tools"}}
REPLY = {"output": {"message": {"content": [{"text": "answer"}]}}}


class ThinkingOffTest(unittest.TestCase):
    def test_sonnet_5_5_gets_between_tools(self):
        self.assertEqual(bedrock_region.thinking_off(SONNET_5_5), BETWEEN_TOOLS)
        self.assertEqual(bedrock_region.thinking_off("anthropic.claude-sonnet-5-5"), BETWEEN_TOOLS)

    def test_sonnet_5_gets_disabled(self):
        self.assertEqual(bedrock_region.thinking_off(SONNET_5), DISABLED)
        self.assertEqual(bedrock_region.thinking_off("anthropic.claude-sonnet-5"), DISABLED)

    def test_each_call_returns_a_new_dict(self):
        first = bedrock_region.thinking_off(SONNET_5_5)
        first["thinking"]["type"] = "changed"
        self.assertEqual(bedrock_region.thinking_off(SONNET_5_5), BETWEEN_TOOLS)


class PairGenerationGuardTest(unittest.TestCase):
    def sent(self, model):
        client = mock.Mock()
        client.converse.return_value = REPLY
        backend = main.BedrockBackend(model)
        backend._client = client
        self.assertEqual(backend.generate("prompt"), "answer")
        return client.converse.call_args.kwargs

    def test_sonnet_5_5_sends_between_tools(self):
        kw = self.sent(SONNET_5_5)
        self.assertEqual(kw["additionalModelRequestFields"], BETWEEN_TOOLS)
        self.assertEqual(kw["inferenceConfig"], {"maxTokens": 8192})

    def test_sonnet_5_sends_disabled(self):
        self.assertEqual(self.sent(SONNET_5)["additionalModelRequestFields"], DISABLED)

    def test_other_models_send_no_thinking_field(self):
        self.assertNotIn("additionalModelRequestFields", self.sent("amazon.nova-pro-v1:0"))

    def test_the_default_pairs_model_is_sonnet_5_5(self):
        self.assertEqual(main.DEFAULT_PAIRS_MODEL, SONNET_5_5)


class ReportCallTest(unittest.TestCase):
    def test_report_call_sends_the_field_for_its_model(self):
        for model, want in ((SONNET_5_5, BETWEEN_TOOLS), (SONNET_5, DISABLED)):
            client = mock.Mock()
            client.converse.return_value = REPLY
            with mock.patch.object(report, "bedrock", return_value=client), \
                    mock.patch.object(report, "BEDROCK_MODEL", model), \
                    mock.patch.object(report, "BEDROCK_MIN_INTERVAL_S", 0):
                report.bedrock_text("prompt")
            kw = client.converse.call_args.kwargs
            self.assertEqual(kw["modelId"], model)
            self.assertEqual(kw["additionalModelRequestFields"], want)


if __name__ == "__main__":
    unittest.main()
