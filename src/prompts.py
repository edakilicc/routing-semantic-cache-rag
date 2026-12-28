"""Agent prompts and tool definitions. Any change here changes PROMPT_VERSION, which is
written to every log. (frozen at rag-v1)

The agent is ReAct with native tool calling: at each step the model reasons (logged
from the API's `reasoning` field) and calls exactly one tool, `search` or `finish`;
the search result is returned as the Observation.
"""
import hashlib
import json

SYSTEM_PROMPT = """You answer multi-hop questions about Wikipedia. You cannot see any paragraphs until you call the search tool.

At every step, think briefly about what you know and what is still missing, then call exactly one tool:
- search(query): returns the top paragraphs as [doc_id] Title, followed by the text.
- finish(answer, supporting_doc_ids): gives your final answer.

How to search:
- Search for one thing at a time, usually one entity. For multi-hop questions, first find the bridge entity, then search for it.
- If the results are not relevant, reformulate the query (different words, the full name, or the entity alone).
- You have at most {max_searches} searches.

Rules for the final answer:
- Give the shortest possible answer: an entity name, a date, a number, or yes/no. No explanation and no full sentence.
- Do not add units, descriptions, or a person's full name; use the shortest form that answers the question.
- Always write the answer in English.
- For yes/no questions answer exactly "yes" or "no".
- supporting_doc_ids lists the doc_ids (only from search results) of the paragraphs that contain the facts you used.
- If you cannot find the answer, give your best guess anyway."""

# Output format B (agent.output_format = json_text; the name is kept for log continuity):
# only the search tool; the final answer is plain text in two lines, ANSWER: / SUPPORT:.
# The word "JSON" is avoided on purpose: gpt-oss-120b tried to send the final answer to a
# non-existent tool named "json" (pilot 2.4, 31 of 32 rejections).
SYSTEM_PROMPT_JSON = """You answer multi-hop questions about Wikipedia. You cannot see any paragraphs until you call the search tool.

At every step, think briefly about what you know and what is still missing. Then either call the search tool, or give your final answer.
- search(query): returns the top paragraphs as [doc_id] Title, followed by the text.

How to search:
- Search for one thing at a time, usually one entity. For multi-hop questions, first find the bridge entity, then search for it.
- If the results are not relevant, reformulate the query (different words, the full name, or the entity alone).
- You have at most {max_searches} searches.

Final answer: do not call a tool. Write plain text with exactly these two lines and nothing else:
ANSWER: <answer>
SUPPORT: <doc_id>, <doc_id>

Rules for the final answer:
- Give the shortest possible answer: an entity name, a date, a number, or yes/no. No explanation and no full sentence.
- Do not add units, descriptions, or a person's full name; use the shortest form that answers the question.
- Always write the answer in English.
- For yes/no questions answer exactly "yes" or "no".
- supporting_doc_ids lists the doc_ids (only from search results) of the paragraphs that contain the facts you used.
- If you cannot find the answer, give your best guess anyway."""

QUESTION_TEMPLATE = "Question: {question}"

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the Wikipedia paragraph collection. Returns the top matching paragraphs.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The search query."}},
            "required": ["query"],
        },
    },
}
FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Give the final answer to the question.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string",
                           "description": "Shortest possible answer in English (entity, date, number, yes/no)."},
                "supporting_doc_ids": {"type": "array", "items": {"type": "string"},
                                       "description": "doc_ids of the paragraphs used."},
            },
            "required": ["answer", "supporting_doc_ids"],
        },
    },
}

OBS_SEARCH = "Search {n} of {max_searches}:\n{results}"
OBS_NO_RESULTS = "No paragraphs found. Try a different query."
OBS_REPEATED = "You already searched for this exact query. Use a different query."
OBS_LIMIT = "You have used all {max_searches} searches. Call finish now."
OBS_BAD_CALL = "Invalid tool call ({reason}). Call search(query) or finish(answer, supporting_doc_ids)."
OBS_IGNORED = "Ignored: call only one tool per step."
OBS_TEXT_REPLY = ("You replied with text instead of a tool call. Call the finish tool with "
                  "your answer and supporting_doc_ids.")
# format B
OBS_LIMIT_JSON = ("You have used all {max_searches} searches. Give your final answer now as "
                  "plain text in the two lines ANSWER: and SUPPORT:.")
OBS_JSON_REPLY = ("Your reply was not a valid final answer. Do not call a tool. Reply with only "
                  "these two lines:\nANSWER: <answer>\nSUPPORT: <doc_id>, <doc_id>")
# B: the model tried to give its final answer through a tool that does not exist
OBS_ANSWER_AS_TOOL = ("Your last reply called a tool that does not exist. Do not call a tool for "
                      "the final answer. Reply with only these two lines:\n"
                      "ANSWER: <answer>\nSUPPORT: <doc_id>, <doc_id>")

# The model called a browsing tool from its training (gpt-oss: open/find) that does not
# exist here (main run, rag-v1: 'open' -> forced answer-only -> unanswered). Search stays open.
OBS_NO_BROWSE = ("There is no '{tool}' tool: the search results already show the full text "
                 "of each paragraph. {instruction}")

# Rejected call whose output we cannot see (OpenRouter passes no failed_generation).
OBS_REJECTED = "Your last reply could not be processed: {reason}. Try again. {instruction}"
REJECT_REASONS = {
    "tool_name_invalid": "you called a tool that does not exist",
    "tool_args_invalid_json": "the tool arguments were not valid JSON",
    "tool_args_schema_mismatch": ("search takes only a query, as in search(query=\"...\"); "
                                  "there is no open tool and the results already show the "
                                  "full text"),
    "tool_required_not_called": "you must call a tool",
    "tool_not_allowed_called": "no tool call is allowed now",
    "output_parse_failed": "the output format was invalid",
}
REJECT_INSTRUCTION = {
    "finish_tool": "Call search(query) or finish(answer, supporting_doc_ids).",
    "json_text": "Either call search(query) or reply with only the two lines ANSWER: and SUPPORT:.",
}

PROMPT_VERSION = hashlib.sha1(
    "\n".join([SYSTEM_PROMPT, SYSTEM_PROMPT_JSON, QUESTION_TEMPLATE,
               json.dumps([SEARCH_TOOL, FINISH_TOOL]), OBS_SEARCH, OBS_NO_RESULTS,
               OBS_REPEATED, OBS_LIMIT, OBS_BAD_CALL, OBS_IGNORED, OBS_TEXT_REPLY,
               OBS_LIMIT_JSON, OBS_JSON_REPLY, OBS_ANSWER_AS_TOOL, OBS_NO_BROWSE, OBS_REJECTED,
               json.dumps(REJECT_REASONS, sort_keys=True),
               json.dumps(REJECT_INSTRUCTION, sort_keys=True)]).encode("utf-8")
).hexdigest()[:10]
