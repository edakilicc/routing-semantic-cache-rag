"""ReAct RAG agent with native tool calling (one model for all steps).

  agent = ReActAgent(GroqClient(), HybridRetriever.for_dataset("hotpotqa"))
  out = agent.run("question text", model="openai/gpt-oss-120b", qid="...")

At each step the model reasons (API `reasoning` field, logged as the thought) and calls
one tool: search(query) or finish(answer, supporting_doc_ids). When the search budget
is used up, or on the last allowed LLM call, only `finish` is offered, so every run
ends with an answer unless the API fails.

Returns a dict with answer, supporting_doc_ids, per-step trace and totals; with
log_path, the whole trajectory is appended as one JSONL record. Every LLM call is one
entry in `steps` (reasoning, tool call, tokens, latency, retries, provider timing).

Step-level routing (optional, PLAN.md extra experiment): run(..., schedule="P1"|"P2")
picks the model per LLM call (step_model): P1 = calls that may search use the small model,
the answer-only call uses the strong model (a small-model answer given early is not
accepted: it is not added to the history and the next call is answer-only); P2 = the first
call uses the strong model, later calls the small one. Each step logs its model; cost is
summed per step. Without a schedule nothing changes (one model for all steps).

latency_ms = sum of successful LLM call latencies + retrieval time. Rate-limit waits
and failed attempts are reported separately (retry_wait_ms, failed_attempt_ms).
"""
from __future__ import annotations

import json
import re
import time
import uuid

from src.config import load_config
from src.cost import call_cost
from src.llm import GroqClient
from src.logging_utils import append_jsonl, utc_now
from src.prompts import (
    FINISH_TOOL, OBS_ANSWER_AS_TOOL, OBS_BAD_CALL, OBS_NO_BROWSE, OBS_IGNORED, OBS_JSON_REPLY, OBS_LIMIT, OBS_LIMIT_JSON,
    OBS_NO_RESULTS, OBS_REJECTED, OBS_REPEATED, OBS_SEARCH, OBS_TEXT_REPLY, PROMPT_VERSION,
    QUESTION_TEMPLATE, REJECT_INSTRUCTION, REJECT_REASONS, SEARCH_TOOL, SYSTEM_PROMPT,
    SYSTEM_PROMPT_JSON,
)

FORMATS = ("finish_tool", "json_text")
from src.retrieval import HybridRetriever, tokenize
from src.tokens import ENCODING, estimate_input_tokens

_DOC_ID = re.compile(r"d[0-9a-f]{12}")
_ANSWER_LINE = re.compile(r"^\s*\**\s*ANSWER\s*\**\s*:\s*(.*?)\s*$", re.I | re.M)
_SUPPORT_LINE = re.compile(r"^\s*\**\s*SUPPORT\s*\**\s*:(.*)$", re.I | re.M)
_ATTEMPTED_TOOL = re.compile(r"attempted to call tool '([^']*)'")


def parse_tool_call(call: dict | None) -> dict:
    """Turn the first tool call of a turn into {type: search|finish|invalid, ...}."""
    if call is None:
        return {"type": "invalid", "reason": "no tool call"}
    try:
        args = json.loads(call["arguments"] or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        return {"type": "invalid", "reason": "arguments are not a JSON object"}
    if call["name"] == "search":
        q = str(args.get("query", "")).strip()
        return {"type": "search", "query": q} if q else {"type": "invalid", "reason": "empty query"}
    if call["name"] == "finish":
        raw = args.get("supporting_doc_ids") or []
        if isinstance(raw, str):
            raw = [raw]
        ids = [m for x in raw for m in _DOC_ID.findall(str(x))]
        return {"type": "finish", "answer": str(args.get("answer", "")).strip(),
                "supporting_doc_ids": list(dict.fromkeys(ids))}
    return {"type": "invalid", "reason": f"unknown tool {call['name']!r}"}


def recover_tool_call(failed_generation: str | None, call_no: int) -> dict | None:
    """Recover a tool call from output Groq rejected (e.g. a valid finish call emitted
    under the wrong tool name 'commentary'). The tool is inferred from the argument
    names only: `answer` -> finish, `query` -> search. Plain text returns None."""
    try:
        obj = json.loads(failed_generation or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    args = obj.get("arguments", obj)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    name = "finish" if "answer" in args else "search" if "query" in args else None
    if name is None:
        return None
    return {"id": f"recovered_{call_no}", "name": name, "arguments": json.dumps(args)}


BROWSE_TOOLS = {"open", "find", "click", "browse"}


def is_browse_tool(name: str | None) -> bool:
    """gpt-oss browsing tools from its training (browser.search/open/find)."""
    if not name:
        return False
    n = name.lower()
    return n.startswith("browser") or n.split(".")[-1] in BROWSE_TOOLS


def rejected_tool_name(error_message: str | None) -> str | None:
    """Name of the non-existent tool the model tried to call (from the provider's 400 text)."""
    m = _ATTEMPTED_TOOL.search(error_message or "")
    return m.group(1) if m else None


def parse_text_answer(text: str | None) -> dict | None:
    """Format B: read the final answer from a text reply.

    Current form: two lines, "ANSWER: ..." and "SUPPORT: doc_id, doc_id". The older JSON
    form {"answer": ..., "supporting_doc_ids": [...]} is still accepted as a fallback.
    """
    if not text:
        return None
    m = _ANSWER_LINE.search(text)
    if m:
        ans = m.group(1).strip().strip("*").strip()
        if len(ans) >= 2 and ans[0] == ans[-1] and ans[0] in "\"'":
            ans = ans[1:-1].strip()
        sup = _SUPPORT_LINE.search(text)
        ids = _DOC_ID.findall(sup.group(1)) if sup else []
        return {"type": "finish", "answer": ans, "supporting_doc_ids": list(dict.fromkeys(ids))}
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "answer" not in obj:
        return None
    raw = obj.get("supporting_doc_ids") or []
    if isinstance(raw, str):
        raw = [raw]
    ids = [m for x in raw for m in _DOC_ID.findall(str(x))]
    return {"type": "finish", "answer": str(obj["answer"]).strip(),
            "supporting_doc_ids": list(dict.fromkeys(ids))}


def query_jaccard(a: str, b: str) -> float:
    """Token Jaccard overlap of two queries (stopwords removed); high = reformulation."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return round(len(ta & tb) / len(ta | tb), 3) if ta | tb else 0.0


def format_results(results: list[dict], max_chars: int) -> str:
    blocks = []
    for r in results:
        text = r["text"] if len(r["text"]) <= max_chars else r["text"][:max_chars] + " ..."
        blocks.append(f"[{r['doc_id']}] {r['title']}\n{text}")
    return "\n\n".join(blocks)


SCHEDULES = ("P1", "P2")
# P1 only (bug fix 16.12.2026, PLAN.md step-routing entry): after a discarded small-model
# answer the strong model is told to answer now. Not part of PROMPT_VERSION (frozen agent
# paths unchanged); its own version is logged as schedule_prompt_version.
P1_FINAL_NOW = ("Give your final answer now. Do not call a tool. Reply with only these two "
                "lines:\nANSWER: <answer>\nSUPPORT: <doc_id>, <doc_id>")
SCHEDULE_PROMPT_VERSION = __import__("hashlib").sha1(P1_FINAL_NOW.encode()).hexdigest()[:10]


def step_model(schedule: str, call_no: int, final_only: bool, small: str, strong: str) -> str:
    if schedule == "P1":
        return strong if final_only else small
    if schedule == "P2":
        return strong if call_no == 1 else small
    raise ValueError(f"unknown schedule {schedule!r}")


class ReActAgent:
    def __init__(self, client: GroqClient, retriever: HybridRetriever,
                 config: dict | None = None, retrieval_mode: str = "hybrid"):
        self.cfg = config or load_config()
        self.a = self.cfg["agent"]
        self.client = client
        self.retriever = retriever
        self.retrieval_mode = retrieval_mode

    def run(self, question: str, model: str, qid: str | None = None,
            log_path=None, log_extra: dict | None = None, schedule: str | None = None) -> dict:
        a = self.a
        max_s = a["max_searches"]
        fmt = a.get("output_format", "finish_tool")
        if fmt not in FORMATS:
            raise ValueError(f"unknown agent.output_format {fmt!r}")
        json_text = fmt == "json_text"
        if schedule is not None and not json_text:
            raise ValueError("step-level schedules are implemented for the json_text format only")
        system = SYSTEM_PROMPT_JSON if json_text else SYSTEM_PROMPT
        obs_limit = OBS_LIMIT_JSON if json_text else OBS_LIMIT
        messages = [
            {"role": "system", "content": system.format(max_searches=max_s)},
            {"role": "user", "content": QUESTION_TEMPLATE.format(question=question)},
        ]
        steps, seen_docs, queries = [], {}, []
        answer, support_raw, error = None, [], None
        force_finish = False
        prev_input, prev_n_msgs = None, 0   # last successful call, for token estimates
        t_wall = time.perf_counter()
        small, strong = self.cfg["models"]["small"], self.cfg["models"]["strong"]

        for call_no in range(1, a["max_llm_calls"] + 1):
            final_only = len(queries) >= max_s or call_no == a["max_llm_calls"] or force_finish
            if json_text:  # B: search tool only; "none" forces a text (final) answer
                tools, tool_choice = [SEARCH_TOOL], ("none" if final_only else "auto")
            else:          # A: finish is a tool; only finish when the budget is used up
                tools = [FINISH_TOOL] if final_only else [SEARCH_TOOL, FINISH_TOOL]
                tool_choice = "required"
            n_msgs_sent = len(messages)
            call_model = (step_model(schedule, call_no, final_only, small, strong)
                          if schedule else model)
            try:
                r = self.client.chat(call_model, messages, tools=tools,
                                     tool_choice=tool_choice, parallel_tool_calls=False)
            except Exception as e:  # retries exhausted or non-retryable API error
                error = f"llm_error: {type(e).__name__}: {e}"
                break
            input_estimated = False
            if r.error_code:  # Groq reported no usage: estimate input tokens (output unknown)
                r.input_tokens = estimate_input_tokens(messages, tools, prev_input, prev_n_msgs)
                input_estimated = True
            else:
                prev_input, prev_n_msgs = r.input_tokens, n_msgs_sent
            tool_calls, recovered, text_answer = r.tool_calls, None, None
            if r.error_code:
                rc = recover_tool_call(r.failed_generation, call_no)
                if rc is not None:
                    tool_calls, recovered = [rc], r.error_code
                elif json_text:
                    text_answer = parse_text_answer(r.failed_generation)
                    if text_answer is not None:
                        recovered = r.error_code
            elif json_text and not tool_calls:
                text_answer = parse_text_answer(r.content)
            first = tool_calls[0] if tool_calls else None
            if text_answer is not None:
                parsed = text_answer
            elif first is None and json_text and not r.error_code:
                parsed = {"type": "invalid", "reason": "final answer is not valid JSON"}
            else:
                parsed = parse_tool_call(first)
            step = {
                "step": call_no, "model": call_model, "type": parsed["type"], "tools_offered": [t["function"]["name"] for t in tools],
                "tool_choice": tool_choice,
                "thought": r.reasoning, "content": r.content, "tool_calls": tool_calls,
                "error_code": r.error_code, "failed_generation": r.failed_generation,
                "error_type": r.error_type, "error_message": r.error_message,
                "unrecoverable": bool(r.error_code) and r.failed_generation is None,
                "recovered_from": recovered,
                "input_tokens_estimated": input_estimated,
                "input_tokens_estimate_method": (
                    f"tiktoken {ENCODING}, " + ("prev call + delta" if prev_input is not None
                                                else "all messages + tools")
                ) if input_estimated else None,
                "output_tokens_unknown": input_estimated,
                "finish_reason": r.finish_reason,
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                "reasoning_tokens": r.reasoning_tokens,
                "reasoning_gt_output": bool((r.reasoning_tokens or 0) > (r.output_tokens or 0)),
                "cached_input_tokens": r.cached_input_tokens, "llm_latency_ms": r.latency_ms,
                "attempts": r.attempts, "retry_wait_ms": r.retry_wait_ms,
                "failed_attempt_ms": r.failed_attempt_ms, "errors": r.errors,
                "provider_timing": r.provider_timing, "model_returned": r.model_returned,
                "provider": r.provider, "upstream": r.upstream,
                "billed_cost_usd": r.billed_cost_usd,
                "system_fingerprint": r.system_fingerprint, "retrieval_ms": 0.0,
            }
            steps.append(step)

            if first is None and r.error_code and r.failed_generation is None:
                # rejected and the model output is not visible (OpenRouter): say what went
                # wrong and retry; this uses a spare call, the last call is finish-only
                step["error"] = r.error_type or r.error_code
                bad_tool = rejected_tool_name(r.error_message)
                step["rejected_tool_name"] = bad_tool
                if r.error_type == "tool_name_invalid" and is_browse_tool(bad_tool):
                    # browsing habit (open/find): explain, keep the search budget open
                    messages.append({"role": "user", "content": OBS_NO_BROWSE.format(
                        tool=bad_tool, instruction=REJECT_INSTRUCTION[fmt])})
                    step["correction"] = "no_browse"
                    continue
                if (json_text and r.error_type == "tool_name_invalid"
                        and bad_tool is not None and bad_tool != SEARCH_TOOL["function"]["name"]):
                    # B: only `search` exists, so a call to another, answer-like tool (e.g.
                    # "json") is the model trying to give its final answer -> answer-only next
                    messages.append({"role": "user", "content": OBS_ANSWER_AS_TOOL})
                    force_finish = True
                    step["forced_answer_only"] = True
                    step["correction"] = "answer_only"
                    continue
                reason = REJECT_REASONS.get(r.error_type, "the output format was invalid")
                messages.append({"role": "user", "content": OBS_REJECTED.format(
                    reason=reason, instruction=REJECT_INSTRUCTION[fmt])})
                step["correction"] = r.error_type or "generic"
                continue
            if first is None:  # no usable tool call
                text = r.failed_generation if r.error_code else r.content
                if (parsed["type"] == "finish" and schedule == "P1" and call_model != strong):
                    # P1: the answer must come from the strong model -> not accepted, not
                    # added to the history; the next call is answer-only (strong model)
                    step["answer_discarded"] = True
                    step["correction"] = "p1_final_now"
                    messages.append({"role": "user", "content": P1_FINAL_NOW})
                    force_finish = True
                    continue
                if parsed["type"] == "finish":  # format B: final answer given as JSON text
                    messages.append({"role": "assistant", "content": text})
                    answer, support_raw = parsed["answer"], parsed["supporting_doc_ids"]
                    break
                if json_text:  # B: unparsable text -> ask for the JSON answer, no more search
                    step["error"] = r.error_code or parsed["reason"]
                    obs = OBS_JSON_REPLY
                    force_finish = True
                elif r.error_code:  # A: text reply rejected by Groq -> only finish next
                    step["error"] = r.error_code
                    obs = OBS_TEXT_REPLY
                    force_finish = True
                else:
                    step["error"] = parsed["reason"]
                    obs = OBS_BAD_CALL.format(reason=parsed["reason"])
                messages.append({"role": "assistant", "content": text or "(no output)"})
                messages.append({"role": "user", "content": obs})
                continue
            assistant = {"role": "assistant", "content": r.content or None, "tool_calls": [
                {"id": t["id"], "type": "function",
                 "function": {"name": t["name"], "arguments": t["arguments"]}}
                for t in tool_calls]}
            if r.reasoning:  # gpt-oss: pass the reasoning of earlier tool calls back
                assistant["reasoning"] = r.reasoning
            messages.append(assistant)

            if parsed["type"] == "finish":
                answer, support_raw = parsed["answer"], parsed["supporting_doc_ids"]
                break
            if parsed["type"] == "invalid":
                step["error"] = parsed["reason"]
                obs = OBS_BAD_CALL.format(reason=parsed["reason"])
            elif len(queries) >= max_s:
                step["error"] = "search_limit"
                obs = obs_limit.format(max_searches=max_s)
            else:
                q = parsed["query"]
                step["query"] = q
                repeated = q.lower() in (x.lower() for x in queries)
                queries.append(q)
                if repeated:
                    step["error"] = "repeated_query"
                    obs = OBS_REPEATED
                else:
                    t0 = time.perf_counter()
                    results = self.retriever.search(q, k=a["k"], mode=self.retrieval_mode)
                    step["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    step["retrieved_ids"] = [x["doc_id"] for x in results]
                    step["scores"] = [x["score"] for x in results]
                    step["dense_sims"] = [x["dense_sim"] for x in results]
                    step["n_new_docs"] = sum(1 for x in results if x["doc_id"] not in seen_docs)
                    if len(queries) > 1:  # reformulation analysis: overlap with previous query
                        step["query_jaccard_prev"] = query_jaccard(q, queries[-2])
                    for x in results:
                        seen_docs.setdefault(x["doc_id"], x["title"])
                    obs = (OBS_SEARCH.format(n=len(queries), max_searches=max_s,
                                             results=format_results(results, a["obs_max_chars"]))
                           if results else OBS_NO_RESULTS)
                if len(queries) >= max_s:
                    obs += "\n\n" + obs_limit.format(max_searches=max_s)
            messages.append({"role": "tool", "tool_call_id": first["id"], "content": obs})
            for extra in tool_calls[1:]:
                messages.append({"role": "tool", "tool_call_id": extra["id"], "content": OBS_IGNORED})
        else:
            error = "no_final_answer"

        supporting = [d for d in support_raw if d in seen_docs]
        tot = lambda key: sum(s[key] for s in steps)  # noqa: E731
        result = {
            "ts": utc_now(), "run_id": (log_extra or {}).get("run_id") or uuid.uuid4().hex[:8],
            "qid": qid, "question": question, "model": model,
            "retrieval_mode": self.retrieval_mode, "output_format": fmt,
            "prompt_version": PROMPT_VERSION,
            "settings": (self.client.effective_settings(model) if hasattr(self.client, "effective_settings")
                         else dict(self.client.settings)),
            "agent_config": {k: a[k] for k in ("max_searches", "k", "max_llm_calls", "obs_max_chars")},
            "answer": answer, "supporting_doc_ids": supporting,
            "supporting_doc_ids_raw": support_raw,
            "n_llm_calls": len(steps), "n_searches": len(queries), "queries": queries,
            "input_tokens": tot("input_tokens"), "output_tokens": tot("output_tokens"),
            "n_rejected_calls": sum(1 for s in steps if s["error_code"]),
            "n_recovered_calls": sum(1 for s in steps if s["recovered_from"]),
            "n_unrecoverable_calls": sum(1 for s in steps if s["unrecoverable"]),
            "input_tokens_estimated": sum(s["input_tokens"] for s in steps
                                          if s["input_tokens_estimated"]),
            "reasoning_tokens": tot("reasoning_tokens"),
            "n_reasoning_gt_output_calls": sum(1 for s in steps if s.get("reasoning_gt_output")),
            "llm_latency_ms": round(tot("llm_latency_ms"), 1),
            "retrieval_ms": round(tot("retrieval_ms"), 2),
            "latency_ms": round(tot("llm_latency_ms") + tot("retrieval_ms"), 1),
            "retry_wait_ms": round(tot("retry_wait_ms"), 1),
            "failed_attempt_ms": round(tot("failed_attempt_ms"), 1),
            "wall_ms": round((time.perf_counter() - t_wall) * 1000, 1),
            "provider": getattr(self.client, "provider", None),
            "cached_input_tokens": tot("cached_input_tokens"),
            # main metric: tokens x Groq list prices (cached input at the cached price)
            "cost_usd": sum(call_cost(s["model"], s["input_tokens"], s["output_tokens"],
                                      s["reasoning_tokens"], s["cached_input_tokens"],
                                      config=self.cfg) for s in steps),
            # check only: cost reported by the provider (OpenRouter), successful calls
            "billed_cost_usd": (sum(s["billed_cost_usd"] for s in steps
                                    if s["billed_cost_usd"] is not None)
                                if any(s["billed_cost_usd"] is not None for s in steps) else None),
            "n_calls_billed_unknown": sum(1 for s in steps if s["billed_cost_usd"] is None),
            "model_schedule": schedule,
            "schedule_prompt_version": SCHEDULE_PROMPT_VERSION if schedule else None,
            "calls_by_model": {m: sum(1 for s in steps if s["model"] == m)
                               for m in sorted({s["model"] for s in steps})},
            "error": error, "steps": steps, "messages": messages,
            "seen_docs": seen_docs,
        }
        if log_extra:
            result.update({k: v for k, v in log_extra.items() if k not in result})
        if log_path is not None:
            append_jsonl(log_path, result)
        return result
