"""Groq chat client with fixed generation settings, retry on rate limits, and JSONL logging.

Every call returns an LLMResult and, if log_path is given, appends one JSONL record.
`latency_ms` covers only the successful attempt; time spent waiting for retries and in
failed attempts is logged separately (`retry_wait_ms`, `failed_attempt_ms`).
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass, field

import openai
from dotenv import load_dotenv
from openai import OpenAI

from src.config import ROOT, load_config
from src.logging_utils import append_jsonl, utc_now

# Groq 400s where the model produced output that did not fit the tool-call format.
# These are returned (not raised) so the agent can handle them; see src/agent.py.
# Groq direct: error code in GENERATION_FAILURES, model output in `failed_generation`.
# OpenRouter: code 400 with message "Upstream error from Groq: <Groq message>" and NO
# failed_generation; only messages matching a known generation-failure pattern below
# are treated as such (any other 400 is raised, so request/config bugs stay visible).
GENERATION_FAILURES = {"tool_use_failed", "output_parse_failed"}
OPENROUTER_UPSTREAM_CODE = "upstream_400"

# provider-independent error types, matched against the error message (first match wins)
ERROR_TYPES = (
    ("tool_name_invalid", ("which was not in request.tools",)),
    ("tool_args_invalid_json", ("failed to parse tool call arguments",)),
    # e.g. search called with {"id", "cursor"} instead of {"query"} (20b, pilot v2);
    # corrected with the generic message (REJECT_REASONS has no entry: prompt unchanged)
    ("tool_args_schema_mismatch", ("did not match schema",)),
    ("tool_required_not_called", ("tool choice is required, but model did not call a tool",)),
    ("tool_not_allowed_called", ("tool choice is none, but model called a tool",)),
    ("output_parse_failed", ("parsing failed", "could not be parsed")),
)


def classify_generation_error(message: str) -> str | None:
    m = (message or "").lower()
    for name, patterns in ERROR_TYPES:
        if any(p in m for p in patterns):
            return name
    return None

RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


@dataclass
class LLMResult:
    model_requested: str
    model_returned: str | None
    system_fingerprint: str | None
    content: str
    reasoning: str                 # gpt-oss reasoning text (Groq `reasoning` field)
    tool_calls: list[dict]         # [{"id", "name", "arguments"}] (arguments = raw JSON str)
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    latency_ms: float
    attempts: int
    retry_wait_ms: float
    failed_attempt_ms: float
    errors: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    provider_timing: dict = field(default_factory=dict)  # Groq queue/prompt/completion time (s)
    # Set when Groq rejected the generation (HTTP 400 tool_use_failed / output_parse_failed).
    # The model's raw output is in failed_generation; Groq reports no usage, so token
    # counts are 0 here (the agent then estimates input tokens, see src/tokens.py).
    error_code: str | None = None
    failed_generation: str | None = None
    provider: str | None = None        # our configured provider (groq / openrouter)
    upstream: str | None = None        # OpenRouter: provider that actually served the call
    billed_cost_usd: float | None = None  # OpenRouter usage.cost, if reported
    cached_input_tokens: int = 0       # usage.prompt_tokens_details.cached_tokens
    error_type: str | None = None      # provider-independent type, see ERROR_TYPES
    error_message: str | None = None


class LLMClient:
    """OpenAI-compatible client for the provider selected in config.yaml (`provider`).

    `settings` are the canonical generation settings (logged as-is). They are translated
    to the provider's request format in `_request_kwargs` (e.g. OpenRouter takes
    reasoning effort as {"reasoning": {"effort": ...}}) and the provider's extra_body
    (e.g. OpenRouter upstream pinning) is added to every request.
    """

    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        self.provider = self.cfg["provider"]
        self.pcfg = self.cfg["providers"][self.provider]
        load_dotenv(ROOT / ".env")
        key = os.getenv(self.pcfg["key_env"], "").strip()
        if not key:
            raise RuntimeError(f"{self.pcfg['key_env']} is empty or missing in .env")
        # max_retries=0: retries are handled here so that wait time can be measured.
        self.client = OpenAI(
            api_key=key,
            base_url=self.pcfg["base_url"],
            timeout=self.cfg["api"]["timeout_s"],
            max_retries=0,
        )
        self.settings = dict(self.cfg["generation"])
        self._rng = random.Random(self.cfg["seed"])

    def _candidate(self, model: str | None) -> dict | None:
        """E1 pilot candidate (PLAN.md 6.3): pinned endpoint, reasoning sent or not."""
        return (self.cfg.get("e1_candidates") or {}).get(model) if model else None

    def effective_settings(self, model: str | None = None) -> dict:
        """The generation settings actually sent for this model (logged per job)."""
        s = dict(self.settings)
        c = self._candidate(model)
        if c is not None and not c.get("reasoning", True):
            s.pop("reasoning_effort", None)
        return s

    def _request_kwargs(self, model: str | None = None) -> dict:
        kw = self.effective_settings(model)
        extra = dict(self.pcfg.get("extra_body") or {})
        c = self._candidate(model)
        if c is not None:
            if self.provider != "openrouter":
                raise RuntimeError("E1 candidates are served through OpenRouter only")
            tag = c["endpoint_tag"]
            extra["provider"] = {"order": [tag], "only": [tag], "allow_fallbacks": False}
        if self.pcfg.get("reasoning_param") == "reasoning_object" and "reasoning_effort" in kw:
            extra["reasoning"] = {"effort": kw.pop("reasoning_effort")}
        if extra:
            kw["extra_body"] = extra
        return kw

    def _retry_delay(self, err: Exception, attempt: int) -> float:
        api = self.cfg["api"]
        resp = getattr(err, "response", None)
        if resp is not None:
            ra = resp.headers.get("retry-after")
            if ra:
                try:
                    return min(float(ra), api["backoff_max_s"])
                except ValueError:
                    pass
        delay = api["backoff_base_s"] * (2 ** (attempt - 1))
        return min(delay, api["backoff_max_s"]) * (1 + 0.1 * self._rng.random())

    def chat(
        self,
        model: str,
        messages: list[dict],
        log_path=None,
        log_extra: dict | None = None,
        **call_kwargs,
    ) -> LLMResult:
        """call_kwargs (e.g. tools, tool_choice) are passed to the API in addition to the
        fixed generation settings; they cannot override those settings."""
        clash = set(call_kwargs) & set(self.settings)
        if clash:
            raise ValueError(f"generation settings are fixed; cannot override {clash}")
        max_retries = self.cfg["api"]["max_retries"]
        retry_wait = failed_ms = 0.0
        errors: list[str] = []
        attempt = 0
        while True:
            attempt += 1
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=model, messages=messages, **self._request_kwargs(model), **call_kwargs
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                break
            except openai.BadRequestError as e:
                body = e.body if isinstance(e.body, dict) else {}
                message = str(body.get("message") or e)
                etype = classify_generation_error(message)
                if body.get("code") in GENERATION_FAILURES:          # Groq direct
                    code, etype = body["code"], etype or body["code"]
                elif (self.provider == "openrouter" and etype is not None
                      and message.startswith("Upstream error from")):
                    code = OPENROUTER_UPSTREAM_CODE
                else:
                    raise
                result = LLMResult(
                    model_requested=model, model_returned=None, system_fingerprint=None,
                    content="", reasoning="", tool_calls=[], finish_reason=None,
                    input_tokens=0, output_tokens=0, reasoning_tokens=0,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    attempts=attempt, retry_wait_ms=round(retry_wait, 1),
                    failed_attempt_ms=round(failed_ms, 1), errors=errors,
                    settings=self.effective_settings(model), error_code=code,
                    failed_generation=body.get("failed_generation"),
                    provider=self.provider, error_type=etype, error_message=message[:500],
                )
                self._log(log_path, log_extra, model, messages, result, errors,
                          attempt, retry_wait, failed_ms)
                return result
            except RETRYABLE as e:
                failed_ms += (time.perf_counter() - t0) * 1000
                errors.append(f"{type(e).__name__}: {getattr(e, 'status_code', '')}")
                if attempt > max_retries:
                    self._log(log_path, log_extra, model, messages, None, errors,
                              attempt, retry_wait, failed_ms)
                    raise
                delay = self._retry_delay(e, attempt)
                time.sleep(delay)
                retry_wait += delay * 1000

        usage = resp.usage
        details = getattr(usage, "completion_tokens_details", None)
        msg = resp.choices[0].message
        extra_usage = usage.model_dump()
        timing = {k: extra_usage.get(k) for k in
                  ("queue_time", "prompt_time", "completion_time", "total_time")
                  if extra_usage.get(k) is not None}
        result = LLMResult(
            model_requested=model,
            model_returned=resp.model,
            system_fingerprint=getattr(resp, "system_fingerprint", None),
            content=msg.content or "",
            reasoning=getattr(msg, "reasoning", None) or "",
            tool_calls=[{"id": t.id, "name": t.function.name, "arguments": t.function.arguments}
                        for t in (msg.tool_calls or [])],
            finish_reason=resp.choices[0].finish_reason,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            reasoning_tokens=(getattr(details, "reasoning_tokens", None) or 0),
            latency_ms=round(latency_ms, 1),
            attempts=attempt,
            retry_wait_ms=round(retry_wait, 1),
            failed_attempt_ms=round(failed_ms, 1),
            errors=errors,
            settings=self.effective_settings(model),
            provider_timing=timing,
            provider=self.provider,
            upstream=(resp.model_extra or {}).get("provider"),
            billed_cost_usd=extra_usage.get("cost"),
            cached_input_tokens=int(((extra_usage.get("prompt_tokens_details") or {})
                                     .get("cached_tokens")) or 0),
        )
        self._log(log_path, log_extra, model, messages, result, errors,
                  attempt, retry_wait, failed_ms)
        return result

    def _log(self, log_path, extra, model, messages, result, errors,
             attempts, retry_wait, failed_ms):
        if log_path is None:
            return
        record = {"ts": utc_now(), **(extra or {}), "messages": messages}
        if result is not None:
            record.update(asdict(result))
        else:
            record.update({
                "model_requested": model, "settings": self.effective_settings(model),
                "error": "failed after retries", "errors": errors,
                "attempts": attempts, "retry_wait_ms": round(retry_wait, 1),
                "failed_attempt_ms": round(failed_ms, 1),
            })
        append_jsonl(log_path, record)


# Backwards-compatible name (the client is no longer Groq-specific).
GroqClient = LLMClient
