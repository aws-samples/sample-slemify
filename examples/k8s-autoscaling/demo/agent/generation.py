"""Answer generation: stream tokens from the analyst SLM (default, on CPU) or
the Bedrock LLM (escalation / fallback). Both take the assembled RAG context.
"""
import asyncio
import json
import time

import httpx
from botocore.exceptions import ClientError

from . import config
from . import metrics
from . import prompts


async def stream_slm(text: str, context: str = ""):
    """Stream tokens from the analyst SLM (OpenAI-compatible /v1/chat/completions)."""
    body = {
        "model": "model",
        "messages": [{"role": "user", "content": prompts.analyst_prompt(text, context)}],
        "max_tokens": 1024,
        "temperature": 0.1,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", f"{config.ANALYST_URL}/v1/chat/completions", json=body) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    content = json.loads(data)["choices"][0].get("delta", {}).get("content", "")
                    if content:
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


async def propose_fix(prompt: str, json_schema: dict) -> dict | None:
    """Ask the analyst SLM (CPU) for a schema-constrained remediation proposal.
    Passed as response_format.json_schema, llama.cpp's server compiles this into
    a GBNF grammar and masks the sampler, so the model CANNOT emit a field name
    or JSON shape outside json_schema, regardless of what it 'wants' to say.
    Returns the parsed dict, or None if the call/parse failed (caller treats
    that as no_fix, never as a license to guess)."""
    body = {
        "model": "model",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "fix_proposal", "schema": json_schema}},
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(f"{config.ANALYST_URL}/v1/chat/completions", json=body)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return json.loads(content)
    except Exception:
        return None


async def stream_llm(text: str, context: str = ""):
    """Stream tokens from the Bedrock LLM (Converse API)."""
    async for tok in _converse_stream(prompts.llm_prompt(text, context), "analyst"):
        yield tok


async def stream_calibrated(text: str, context: str = "", reason: str = ""):
    """Stream a calibrated, abstention-aware answer when the gate could not
    confirm the draft (the top-of-ladder LLM answer included). Asserts only what
    the evidence supports and flags what it could not verify."""
    async for tok in _converse_stream(prompts.calibration_prompt(text, context, reason), "calibrate"):
        yield tok


# Bedrock returns AccessDeniedException with this text while an account's
# Marketplace entitlement for an Anthropic model is still settling (seen for
# 10 to 15 minutes in freshly vended accounts). It clears on its own, so it is
# retried like a throttle rather than surfaced as a dead stream.
_MARKETPLACE_TEXT = "aws-marketplace"
_TRANSIENT_CODES = {"ThrottlingException", "ServiceUnavailableException",
                    "InternalServerException", "ModelNotReadyException"}


def _converse_stream_open(user_content: str):
    """Open the stream, retrying transient errors with backoff (blocking; run in a thread)."""
    for attempt in range(6):
        try:
            return config.bedrock.converse_stream(
                modelId=config.LLM_MODEL,
                messages=[{"role": "user", "content": [{"text": user_content}]}],
                # This is the substantive answer (escalation and calibrated
                # abstention), the one call that benefits from Sonnet 5 and 5.5's
                # adaptive thinking: with it disabled, analytical answers get
                # the consolidation-policy semantics wrong and call valid
                # configs risky. Leave thinking on and give it room; the stream
                # handler below ignores reasoning deltas, so only the answer
                # text reaches the client. temperature/topP stay unset (Sonnet 5
                # and 5.5 reject them).
                inferenceConfig={"maxTokens": 8192},
            )
        except ClientError as e:
            err = e.response.get("Error", {})
            code = err.get("Code", "")
            transient = code in _TRANSIENT_CODES or (
                code == "AccessDeniedException" and _MARKETPLACE_TEXT in err.get("Message", ""))
            if not transient or attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))


async def _converse_stream(user_content: str, purpose: str):
    resp = await asyncio.to_thread(_converse_stream_open, user_content)
    stream_iter = iter(resp["stream"])
    while True:
        event = await asyncio.to_thread(next, stream_iter, None)
        if event is None:
            break
        delta = event.get("contentBlockDelta", {}).get("delta", {})
        if "text" in delta:
            yield delta["text"]
        # The stream ends with a metadata event carrying token usage.
        if "metadata" in event:
            metrics.charge(config.LLM_MODEL, purpose,
                           *metrics.usage_from_converse(event["metadata"]))
