import copy

import pytest

from src.agent import ReActAgent, step_model
from src.config import load_config
from tests.test_agent import FakeClient, FakeRetriever, call

SMALL, STRONG = "openai/gpt-oss-20b", "openai/gpt-oss-120b"


class RecClient(FakeClient):
    def __init__(self, turns):
        super().__init__(turns)
        self.models = []

    def chat(self, model, messages, **kw):
        self.models.append(model)
        self.n_msgs = getattr(self, "n_msgs", []) + [len(messages)]
        return super().chat(model, messages, **kw)


def run_sched(turns, schedule, fmt="json_text", **over):
    cfg = copy.deepcopy(load_config())
    cfg["provider"] = "groq"
    cfg["agent"] = {"max_searches": 2, "k": 3, "max_llm_calls": 4, "obs_max_chars": 100,
                    "output_format": fmt, **over}
    client = RecClient(turns)
    model = f"schedule:{schedule}" if schedule else SMALL
    out = ReActAgent(client, FakeRetriever(), cfg).run("Q?", model=model, schedule=schedule)
    return out, client


def test_step_model_rules():
    assert step_model("P1", 1, False, SMALL, STRONG) == SMALL
    assert step_model("P1", 3, True, SMALL, STRONG) == STRONG
    assert step_model("P2", 1, False, SMALL, STRONG) == STRONG
    assert step_model("P2", 2, True, SMALL, STRONG) == SMALL
    with pytest.raises(ValueError):
        step_model("P3", 1, False, SMALL, STRONG)


def test_p1_searches_small_final_strong():
    out, c = run_sched([call("search", query="x"), call("search", query="y"),
                        "ANSWER: z\nSUPPORT: d000000000001"], "P1")
    assert c.models == [SMALL, SMALL, STRONG]
    assert out["answer"] == "z" and out["model"] == "schedule:P1"
    assert out["model_schedule"] == "P1" and out["calls_by_model"] == {SMALL: 2, STRONG: 1}
    assert [s["model"] for s in out["steps"]] == [SMALL, SMALL, STRONG]


def test_p1_early_small_answer_is_discarded_and_strong_answers():
    out, c = run_sched([call("search", query="x"), "ANSWER: small\nSUPPORT:",
                        "ANSWER: strong\nSUPPORT: d000000000001"], "P1")
    assert c.models == [SMALL, SMALL, STRONG]
    assert out["answer"] == "strong" and out["steps"][1]["answer_discarded"]
    assert c.choices[2] == "none"                       # answer-only call
    # discarded answer not in history; one "final answer now" instruction instead
    assert c.n_msgs[2] == c.n_msgs[1] + 1
    from src.agent import P1_FINAL_NOW
    assert out["messages"][c.n_msgs[2] - 1] == {"role": "user", "content": P1_FINAL_NOW}
    assert out["steps"][1]["correction"] == "p1_final_now"
    assert out["n_llm_calls"] == 3 and out["error"] is None


def test_p2_first_strong_then_small():
    out, c = run_sched([call("search", query="x"), call("search", query="y"),
                        "ANSWER: z\nSUPPORT:"], "P2")
    assert c.models == [STRONG, SMALL, SMALL] and out["answer"] == "z"


def test_cost_is_summed_per_step_model():
    from src.cost import call_cost
    cfg = load_config()
    out, _ = run_sched([call("search", query="x"), "ANSWER: z\nSUPPORT:"], "P2")
    exp = call_cost(STRONG, 100, 20, 5, 0, cfg) + call_cost(SMALL, 100, 20, 5, 0, cfg)
    assert out["cost_usd"] == pytest.approx(exp)


def test_no_schedule_unchanged_and_format_a_refused():
    out, c = run_sched([call("search", query="x"), "ANSWER: z\nSUPPORT:"], None)
    assert c.models == [SMALL, SMALL] and out["model_schedule"] is None
    assert out["calls_by_model"] == {SMALL: 2}
    with pytest.raises(ValueError):
        run_sched([call("search", query="x")], "P1", fmt="finish_tool")
