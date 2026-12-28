"""Token estimates for LLM calls whose usage the API did not report (Groq 400s).

Estimate of a rejected call's input tokens, within one agent run:
  last successful call's actual input_tokens + estimated tokens of the messages added
  since that call.
If no earlier call succeeded, all messages and the tool definitions are counted.
Tokenizer: tiktoken o200k_harmony (the gpt-oss tokenizer). Chat-template overhead is
approximated by MSG_OVERHEAD tokens per message.
"""
from __future__ import annotations

import json
from functools import lru_cache

import tiktoken

ENCODING = "o200k_harmony"
MSG_OVERHEAD = 8  # calibrated on chat-log calls (router_train questions), 15.12.2026


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding(ENCODING)


def count_text(text: str | None) -> int:
    return len(_enc().encode(text or "", disallowed_special=()))


def message_tokens(msg: dict) -> int:
    n = MSG_OVERHEAD + count_text(msg.get("content")) + count_text(msg.get("reasoning"))
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function", tc)
        n += count_text(f.get("name")) + count_text(f.get("arguments"))
    return n


def estimate_input_tokens(messages: list[dict], tools: list[dict],
                          prev_input_tokens: int | None, prev_n_messages: int) -> int:
    """messages: the full message list sent in the rejected call.
    prev_input_tokens / prev_n_messages: actual input tokens and message count of the
    last successful call in the same run (None if there was none)."""
    if prev_input_tokens is None:
        return sum(message_tokens(m) for m in messages) + count_text(json.dumps(tools))
    return prev_input_tokens + sum(message_tokens(m) for m in messages[prev_n_messages:])
