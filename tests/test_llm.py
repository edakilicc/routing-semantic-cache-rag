import copy

import pytest

from src.config import load_config
from src.cost import call_cost
from src.llm import LLMClient


def client_for(provider: str) -> LLMClient:
    """Build a client without an API key (only request translation is tested)."""
    c = object.__new__(LLMClient)
    c.cfg = copy.deepcopy(load_config())
    c.cfg["provider"] = provider
    c.provider = provider
    c.pcfg = c.cfg["providers"][provider]
    c.settings = dict(c.cfg["generation"])
    return c


def test_groq_request_uses_top_level_reasoning_effort():
    kw = client_for("groq")._request_kwargs()
    assert kw["reasoning_effort"] == "low" and kw["temperature"] == 0
    assert "extra_body" not in kw


def test_openrouter_request_pins_upstream_and_nests_reasoning():
    kw = client_for("openrouter")._request_kwargs()
    assert "reasoning_effort" not in kw and kw["temperature"] == 0
    assert kw["extra_body"]["reasoning"] == {"effort": "low"}
    assert kw["extra_body"]["provider"] == {"only": ["groq"], "allow_fallbacks": False}


def test_settings_are_not_mutated_by_translation():
    c = client_for("openrouter")
    c._request_kwargs()
    assert c.settings["reasoning_effort"] == "low"


OR_MESSAGES = {  # real OpenRouter error messages seen on 15.12.2026
    "Upstream error from Groq: Tool call validation failed: tool call validation failed: "
    "attempted to call tool 'commentary' which was not in request.tools": "tool_name_invalid",
    "Upstream error from Groq: Failed to parse tool call arguments as JSON": "tool_args_invalid_json",
    ("Upstream error from Groq: Tool call validation failed: tool call validation failed: "
     "parameters for tool search did not match schema: errors: [missing properties: 'query']"):
        "tool_args_schema_mismatch",
}


def test_classify_generation_error():
    from src.llm import classify_generation_error
    for msg, expected in OR_MESSAGES.items():
        assert classify_generation_error(msg) == expected
    assert classify_generation_error("Tool choice is required, but model did not call a tool") \
        == "tool_required_not_called"
    assert classify_generation_error("Parsing failed. The model generated output that could "
                                     "not be parsed.") == "output_parse_failed"
    assert classify_generation_error("Invalid value for 'temperature'") is None


def raising_client(provider: str, body: dict) -> LLMClient:
    """Client whose API call raises a real openai.BadRequestError with the given body."""
    import httpx2
    import openai

    c = client_for(provider)
    c.cfg["api"]["max_retries"] = 0
    req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx2.Response(400, request=req, json={"error": body})

    class _Completions:
        def create(self, **kw):
            raise openai.BadRequestError(body.get("message", "bad"), response=resp, body=body)

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    c.client = _Client()
    import random
    c._rng = random.Random(0)
    return c


def test_openrouter_upstream_generation_failure_is_returned_not_raised():
    msg = next(iter(OR_MESSAGES))
    body = {"message": msg, "code": 400, "metadata": {"provider_name": "Groq"}}
    r = raising_client("openrouter", body).chat("openai/gpt-oss-120b", [])
    assert r.error_code == "upstream_400" and r.error_type == "tool_name_invalid"
    assert r.failed_generation is None and r.input_tokens == 0


def test_groq_direct_failure_keeps_failed_generation():
    body = {"message": "Tool call validation failed: attempted to call tool 'commentary' "
                       "which was not in request.tools", "code": "tool_use_failed",
            "failed_generation": '{"name": "commentary", "arguments": {"answer": "1"}}'}
    r = raising_client("groq", body).chat("openai/gpt-oss-120b", [])
    assert r.error_code == "tool_use_failed" and r.error_type == "tool_name_invalid"
    assert r.failed_generation.startswith('{"name"')


def test_unknown_400_is_still_raised():
    import openai
    body = {"message": "Upstream error from Groq: invalid value for max_tokens", "code": 400}
    with pytest.raises(openai.BadRequestError):
        raising_client("openrouter", body).chat("openai/gpt-oss-120b", [])


def test_cost_uses_groq_list_prices_for_every_provider():
    cfg = copy.deepcopy(load_config())
    assert call_cost("openai/gpt-oss-120b", 80, 25, 7, config=cfg) == pytest.approx(4.415e-05)
    cfg["provider"] = "openrouter"
    assert call_cost("openai/gpt-oss-120b", 80, 25, 7, config=cfg) == pytest.approx(4.415e-05)


def test_cost_with_cached_input_tokens():
    cfg = copy.deepcopy(load_config())
    # 120b: 1000 input of which 600 cached, 100 output
    expected = (400 * 0.33 + 600 * 0.17 + 100 * 0.71) / 1e6
    assert call_cost("openai/gpt-oss-120b", 1000, 100, 0, 600, config=cfg) == pytest.approx(expected)
    with pytest.raises(ValueError, match="cached_input_tokens"):
        call_cost("openai/gpt-oss-120b", 10, 1, 0, 11, config=cfg)
