import json

from src.agent import ReActAgent, parse_tool_call
from src.llm import LLMResult


def call(name, **args):
    return {"id": f"c_{name}", "name": name, "arguments": json.dumps(args)}


def test_parse_search_and_finish():
    assert parse_tool_call(call("search", query=" Tokarev ")) == {"type": "search", "query": "Tokarev"}
    p = parse_tool_call(call("finish", answer="1755",
                             supporting_doc_ids=["df2ed830d3548", "[d98af629c3062]", "df2ed830d3548"]))
    assert p == {"type": "finish", "answer": "1755",
                 "supporting_doc_ids": ["df2ed830d3548", "d98af629c3062"]}


def test_parse_invalid():
    assert parse_tool_call(None)["type"] == "invalid"
    assert parse_tool_call({"id": "x", "name": "search", "arguments": "{bad"})["type"] == "invalid"
    assert parse_tool_call(call("search", query=""))["type"] == "invalid"
    assert parse_tool_call(call("browse", url="x"))["type"] == "invalid"


class FakeClient:
    settings = {"temperature": 0}

    def __init__(self, turns):
        self.turns = list(turns)
        self.offered = []
        self.choices = []

    def chat(self, model, messages, **kw):
        self.offered.append([t["function"]["name"] for t in kw["tools"]])
        self.choices.append(kw["tool_choice"])
        tc = self.turns.pop(0)
        if isinstance(tc, tuple):  # ("fail", code, failed_generation[, error_type[, msg]]): 400
            return LLMResult(model, None, None, "", "", [], None, 0, 0, 0, 10.0, 1, 0.0, 0.0,
                             error_code=tc[1], failed_generation=tc[2],
                             error_type=tc[3] if len(tc) > 3 else None,
                             error_message=tc[4] if len(tc) > 4 else None)
        if isinstance(tc, str):  # plain text reply (format B final answer)
            return LLMResult(model, model, None, tc, "thinking", [], "stop",
                             100, 20, 5, 10.0, 1, 0.0, 0.0)
        return LLMResult(model, model, None, "", "thinking", [tc] if tc else [], "tool_calls",
                         100, 20, 5, 10.0, 1, 0.0, 0.0)


class FakeRetriever:
    def search(self, query, k=3, mode="hybrid"):
        return [{"doc_id": "d000000000001", "title": "T", "text": "text", "score": 0.5,
                 "dense_sim": 0.7}]


def run(turns, **cfg_over):
    import copy

    from src.config import load_config
    cfg = copy.deepcopy(load_config())
    cfg["provider"] = "groq"
    cfg["agent"] = {"max_searches": 2, "k": 3, "max_llm_calls": 4, "obs_max_chars": 100,
                    "output_format": "finish_tool", **cfg_over}
    client = FakeClient(turns)
    out = ReActAgent(client, FakeRetriever(), cfg).run("Q?", model="openai/gpt-oss-20b")
    return out, client


def test_search_then_finish_filters_unseen_ids():
    out, _ = run([call("search", query="x"),
                  call("finish", answer="yes", supporting_doc_ids=["d000000000001", "d00000000000f"])])
    assert out["answer"] == "yes" and out["n_searches"] == 1 and out["n_llm_calls"] == 2
    assert out["supporting_doc_ids"] == ["d000000000001"]
    assert out["supporting_doc_ids_raw"] == ["d000000000001", "d00000000000f"]
    assert out["input_tokens"] == 200 and out["error"] is None
    assert out["steps"][0]["thought"] == "thinking"


def test_only_finish_offered_after_search_budget():
    out, client = run([call("search", query="x"), call("search", query="y"),
                       call("finish", answer="a", supporting_doc_ids=[])])
    assert client.offered == [["search", "finish"], ["search", "finish"], ["finish"]]
    assert out["answer"] == "a" and out["n_searches"] == 2


def test_last_call_offers_only_finish_and_invalid_turns_count():
    out, client = run([None, call("search", query="x"), None,
                       call("finish", answer="b", supporting_doc_ids=[])])
    assert client.offered[-1] == ["finish"]
    assert out["n_llm_calls"] == 4 and out["answer"] == "b"
    assert [s.get("error") for s in out["steps"]] == ["no tool call", None, "no tool call", None]


def test_recover_finish_emitted_under_wrong_tool_name():
    fg = json.dumps({"name": "commentary",
                     "arguments": {"answer": "1755", "supporting_doc_ids": ["d000000000001"]}})
    out, _ = run([call("search", query="x"), ("fail", "tool_use_failed", fg)])
    assert out["answer"] == "1755" and out["supporting_doc_ids"] == ["d000000000001"]
    s = out["steps"][1]
    assert s["recovered_from"] == "tool_use_failed" and out["error"] is None
    assert s["input_tokens_estimated"] is True and s["output_tokens_unknown"] is True
    # estimate = previous call's 100 tokens + the 2 messages added after it
    assert s["input_tokens"] > 100 and "prev call + delta" in s["input_tokens_estimate_method"]
    assert out["input_tokens"] == 100 + s["input_tokens"]
    assert out["input_tokens_estimated"] == s["input_tokens"]
    assert out["n_rejected_calls"] == 1 and out["n_recovered_calls"] == 1
    assert out["cost_usd"] > 0


def test_text_reply_forces_finish_next():
    out, client = run([call("search", query="x"),
                       ("fail", "output_parse_failed", "Answer year 1755."),
                       call("finish", answer="1755", supporting_doc_ids=[])], max_searches=3)
    assert client.offered == [["search", "finish"], ["search", "finish"], ["finish"]]
    assert out["steps"][1]["error"] == "output_parse_failed"
    assert out["answer"] == "1755" and out["n_llm_calls"] == 3


def test_recover_tool_call_rules():
    from src.agent import recover_tool_call
    assert recover_tool_call("Answer year 1755.", 1) is None
    assert recover_tool_call('{"name": "x", "arguments": {"query": "q"}}', 2)["name"] == "search"
    assert recover_tool_call('{"name": "x", "arguments": {"foo": 1}}', 3) is None


def test_format_b_json_text_answer():
    out, client = run([call("search", query="x"),
                       'Here: {"answer": "Greyia", "supporting_doc_ids": ["d000000000001"]}'],
                      output_format="json_text")
    assert client.offered == [["search"], ["search"]] and client.choices == ["auto", "auto"]
    assert out["answer"] == "Greyia" and out["supporting_doc_ids"] == ["d000000000001"]
    assert out["output_format"] == "json_text" and out["error"] is None


def test_format_b_bad_json_then_forced_text_answer():
    out, client = run([call("search", query="x"), "The answer is Greyia.",
                       '{"answer": "Greyia", "supporting_doc_ids": []}'],
                      output_format="json_text")
    assert client.choices == ["auto", "auto", "none"]
    assert out["steps"][1]["error"] == "final answer is not valid JSON"
    assert out["answer"] == "Greyia" and out["n_llm_calls"] == 3


def test_format_b_budget_used_forces_text_and_recovers_rejected_json():
    out, client = run([call("search", query="x"), call("search", query="y"),
                       ("fail", "output_parse_failed", '{"answer": "no", "supporting_doc_ids": []}')],
                      output_format="json_text")
    assert client.choices == ["auto", "auto", "none"]
    assert out["answer"] == "no" and out["steps"][2]["recovered_from"] == "output_parse_failed"


def test_openrouter_unrecoverable_rejection_retries_with_correction():
    out, client = run([call("search", query="x"),
                       ("fail", "upstream_400", None, "tool_name_invalid"),
                       call("finish", answer="1755", supporting_doc_ids=["d000000000001"])],
                      max_searches=3)
    s = out["steps"][1]
    assert s["unrecoverable"] is True and s["error"] == "tool_name_invalid"
    assert s["input_tokens_estimated"] is True and s["input_tokens"] > 100
    # not forced to finish: the retry still offers search
    assert client.offered[2] == ["search", "finish"]
    assert out["answer"] == "1755" and out["error"] is None
    assert out["n_unrecoverable_calls"] == 1 and out["n_rejected_calls"] == 1
    assert out["n_recovered_calls"] == 0


def test_openrouter_rejections_until_budget_leave_question_unanswered():
    out, client = run([("fail", "upstream_400", None, "tool_args_invalid_json")] * 4)
    assert out["answer"] is None and out["error"] == "no_final_answer"
    assert out["n_unrecoverable_calls"] == 4 and client.offered[-1] == ["finish"]


def test_openrouter_rejection_message_is_format_specific():
    out, _ = run([("fail", "upstream_400", None, "tool_args_invalid_json"),
                  '{"answer": "x", "supporting_doc_ids": []}'], output_format="json_text")
    correction = [m for m in out["messages"] if m["role"] == "user"][1]["content"]
    assert "not valid JSON" in correction and "ANSWER: and SUPPORT:" in correction
    assert out["answer"] == "x"


def test_parse_text_answer():
    from src.agent import parse_text_answer
    assert parse_text_answer('{"answer": "1755", "supporting_doc_ids": "df2ed830d3548"}') == {
        "type": "finish", "answer": "1755", "supporting_doc_ids": ["df2ed830d3548"]}
    assert parse_text_answer("no json here") is None
    assert parse_text_answer('{"foo": 1}') is None


def test_repeated_query_is_not_retrieved_again():
    out, _ = run([call("search", query="x"), call("search", query="X"),
                  call("finish", answer="c", supporting_doc_ids=[])], max_searches=3)
    assert out["steps"][1]["error"] == "repeated_query"
    assert "retrieved_ids" not in out["steps"][1]


def test_parse_text_answer_lines():
    from src.agent import parse_text_answer
    assert parse_text_answer("ANSWER: Taylor Swift\nSUPPORT: d000000000001, d00000000000f") == {
        "type": "finish", "answer": "Taylor Swift",
        "supporting_doc_ids": ["d000000000001", "d00000000000f"]}
    r = parse_text_answer('Some thought.\n**ANSWER:** "1755"\n**SUPPORT:** [d000000000001]')
    assert r["answer"] == "1755" and r["supporting_doc_ids"] == ["d000000000001"]
    assert parse_text_answer("answer: no")["supporting_doc_ids"] == []


def test_format_b_answer_lines_end_the_question():
    out, client = run([call("search", query="x"), "ANSWER: Greyia\nSUPPORT: d000000000001"],
                      output_format="json_text")
    assert out["answer"] == "Greyia" and out["supporting_doc_ids"] == ["d000000000001"]
    assert client.choices == ["auto", "auto"]


def test_format_b_answer_sent_to_nonexistent_tool_forces_answer_only():
    msg = ("Upstream error from Groq: tool call validation failed: attempted to call tool "
           "'json' which was not in request.tools")
    out, client = run([call("search", query="x"),
                       ("fail", "upstream_400", None, "tool_name_invalid", msg),
                       "ANSWER: Greyia\nSUPPORT: d000000000001"],
                      output_format="json_text", max_searches=3)
    assert client.choices == ["auto", "auto", "none"]
    s = out["steps"][1]
    assert s["rejected_tool_name"] == "json" and s["forced_answer_only"] is True
    assert out["messages"][-2]["content"].startswith("Your last reply called a tool that does not exist")
    assert out["answer"] == "Greyia"


def test_format_b_other_rejection_keeps_search_open():
    out, client = run([("fail", "upstream_400", None, "tool_args_invalid_json", "Failed to parse"),
                       "ANSWER: x"], output_format="json_text")
    assert client.choices == ["auto", "auto"]
    assert out["steps"][0]["rejected_tool_name"] is None


def test_format_a_invalid_tool_name_not_forced():
    msg = "attempted to call tool 'json' which was not in request.tools"
    out, client = run([("fail", "upstream_400", None, "tool_name_invalid", msg),
                       call("finish", answer="a", supporting_doc_ids=[])])
    assert client.offered[1] == ["search", "finish"]


# --- rag-v2: rejection corrections (main run, first 50 jobs: 'open' -> forced answer-only
# -> question unanswered). Mock 400s carry the provider's error text.
def _tool_err(name):
    return ("fail", "upstream_400", None, "tool_name_invalid",
            "Upstream error from Groq: Tool call validation failed: tool call validation "
            f"failed: attempted to call tool '{name}' which was not in request.tools")


_SCHEMA_ERR = ("fail", "upstream_400", None, "tool_args_schema_mismatch",
               "Upstream error from Groq: Tool call validation failed: tool call validation "
               "failed: parameters for tool search did not match schema: errors: [missing "
               "properties: 'query', additionalProperties 'cursor', 'id' not allowed]")


def _user_msgs(out):
    return [m["content"] for m in out["messages"] if m["role"] == "user"]


import pytest as _pytest


@_pytest.mark.parametrize("tool", ["open", "find", "browser.open"])
def test_browse_tool_gets_no_browse_message_and_keeps_search(tool):
    out, client = run([_tool_err(tool), call("search", query="x"), call("search", query="y"),
                       "ANSWER: Greyia\nSUPPORT: d000000000001"], output_format="json_text")
    # not forced: search is still offered after the rejection, both searches run
    assert client.choices == ["auto", "auto", "auto", "none"]
    assert out["n_searches"] == 2 and out["answer"] == "Greyia"
    s = out["steps"][0]
    assert s["rejected_tool_name"] == tool and s["correction"] == "no_browse"
    assert not s.get("forced_answer_only")
    msg = _user_msgs(out)[1]
    assert msg.startswith(f"There is no '{tool}' tool: the search results already show the full text")
    assert "Either call search(query) or reply with only the two lines ANSWER: and SUPPORT:." in msg


def test_browse_tool_format_a_offers_search_and_finish():
    out, client = run([_tool_err("open"), call("search", query="x"),
                       call("finish", answer="a", supporting_doc_ids=[])])
    assert client.offered[1] == ["search", "finish"] and client.choices[1] == "required"
    msg = _user_msgs(out)[1]
    assert "There is no 'open' tool" in msg and "finish(answer, supporting_doc_ids)" in msg
    assert out["answer"] == "a" and out["n_searches"] == 1


def test_search_with_id_cursor_gets_schema_message_and_keeps_search():
    out, client = run([_SCHEMA_ERR, call("search", query="x"), call("search", query="y"),
                       "ANSWER: x"], output_format="json_text")
    assert client.choices == ["auto", "auto", "auto", "none"]
    assert out["n_searches"] == 2 and out["answer"] == "x"
    assert out["steps"][0]["correction"] == "tool_args_schema_mismatch"
    msg = _user_msgs(out)[1]
    assert 'search takes only a query, as in search(query="...")' in msg
    assert "there is no open tool" in msg


@_pytest.mark.parametrize("tool", ["json", "JSON"])
def test_json_tool_forces_answer_only(tool):
    out, client = run([call("search", query="x"), _tool_err(tool),
                       "ANSWER: Greyia\nSUPPORT: d000000000001"],
                      output_format="json_text", max_searches=3)
    assert client.choices == ["auto", "auto", "none"]
    s = out["steps"][1]
    assert s["forced_answer_only"] is True and s["correction"] == "answer_only"
    assert _user_msgs(out)[-1].startswith("Your last reply called a tool that does not exist")


def test_answer_only_mode_never_opened_by_browse_or_schema_errors():
    out, client = run([_tool_err("open"), _SCHEMA_ERR, _tool_err("find"),
                       "ANSWER: z"], output_format="json_text", max_llm_calls=4)
    # only the last call (budget) is answer-only, none of the corrections forced it
    assert client.choices == ["auto", "auto", "auto", "none"]
    assert not any(s.get("forced_answer_only") for s in out["steps"])
    assert out["answer"] == "z"


def test_is_browse_tool():
    from src.agent import is_browse_tool
    assert all(is_browse_tool(t) for t in ["open", "find", "browser.open", "browser.search", "Open"])
    assert not any(is_browse_tool(t) for t in ["json", "JSON", "answer", "search", None, ""])
