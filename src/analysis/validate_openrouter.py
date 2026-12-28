"""Validate OpenRouter (pinned to Groq) before switching providers. Does NOT change config.

  python -m src.analysis.validate_openrouter

1. connection: one call per model via OpenRouter; upstream provider from the response
2. error behaviour: run the agent (format A) on router_train questions via OpenRouter and
   record the raw error body of any rejected call (is failed_generation passed through?)
3. latency: 5 identical short calls, interleaved, Groq direct vs OpenRouter (gpt-oss-120b),
   after one warm-up call per provider (excluded)
4. cost: OpenRouter usage.cost vs src/cost.py (Groq list prices) per call

Stops before spending more than BUDGET_USD. Uses only router_train questions.
Writes logs/openrouter_validation.jsonl and results/openrouter_validation.json.
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import time

import urllib.request

import openai
from dotenv import load_dotenv

from src.agent import ReActAgent
from src.config import ROOT, load_config
from src.cost import call_cost
from src.data import load_dataset
from src.llm import LLMClient
from src.logging_utils import append_jsonl, utc_now
from src.retrieval import HybridRetriever

BUDGET_USD = 0.05
LOG = ROOT / "logs" / "openrouter_validation.jsonl"
SHORT = [{"role": "user", "content": "Reply with exactly one word: ok"}]
spent = {"usd": 0.0}


class BudgetExceeded(Exception):
    pass


def get_json(url: str, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def or_key_usage() -> float | None:
    """Total USD used by the OpenRouter key so far (GET /api/v1/key)."""
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    data = get_json("https://openrouter.ai/api/v1/key", {"Authorization": f"Bearer {key}"})
    return data["data"].get("usage")


def live_groq_endpoint_prices(model: str) -> dict | None:
    """USD per 1M tokens of the Groq endpoint on OpenRouter (public endpoints API)."""
    data = get_json(f"https://openrouter.ai/api/v1/models/{model}/endpoints")
    for ep in data["data"]["endpoints"]:
        if ep.get("provider_name", "").lower() == "groq":
            p = ep["pricing"]
            return {"input": float(p["prompt"]) * 1e6, "output": float(p["completion"]) * 1e6}
    return None


def make_client(provider: str) -> LLMClient:
    cfg = copy.deepcopy(load_config())
    cfg["provider"] = provider
    cfg["api"]["max_retries"] = 3
    c = LLMClient(cfg)
    orig = c.client.chat.completions.create

    def spy(**kw):  # record raw error bodies and enforce the budget
        if spent["usd"] > BUDGET_USD * 0.9:
            raise BudgetExceeded(f"spent {spent['usd']:.4f} USD")
        try:
            return orig(**kw)
        except openai.APIStatusError as e:
            append_jsonl(LOG, {"ts": utc_now(), "kind": "raw_error", "provider": provider,
                               "model": kw["model"], "status": e.status_code, "body": e.body})
            raise
    c.client.chat.completions.create = spy
    return c


def account(provider: str, model: str, r) -> dict:
    """Cost of one successful call; adds to the budget."""
    computed = call_cost(model, r.input_tokens, r.output_tokens, r.reasoning_tokens,
                         config={**load_config(), "provider": "groq"})
    billed = r.billed_cost_usd
    spent["usd"] += billed if billed is not None else computed
    return {"computed_usd_groq_prices": computed, "billed_usd": billed}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["connection", "errors", "latency", "cost"],
                    choices=["connection", "errors", "latency", "cost"])
    args = ap.parse_args()
    steps = set(args.steps)
    cfg = load_config()
    out = {"ts": utc_now(), "steps": sorted(steps)}
    usage_before = or_key_usage()
    out["live_groq_prices_on_openrouter"] = {
        m: live_groq_endpoint_prices(m) for m in cfg["models"].values()}
    print("live Groq-endpoint prices on OpenRouter ($/1M):", out["live_groq_prices_on_openrouter"])
    orc = make_client("openrouter")
    try:
        grc = make_client("groq")
    except RuntimeError as e:  # no Groq key: the latency comparison is skipped
        grc = None
        print("Groq direct client unavailable:", e)

    # 1. connection
    conn = []
    for model in (cfg["models"].values() if "connection" in steps else []):
        r = orc.chat(model, SHORT)
        rec = {"model": model, "upstream": r.upstream, "model_returned": r.model_returned,
               "content": r.content, "latency_ms": r.latency_ms,
               "tokens": [r.input_tokens, r.output_tokens, r.reasoning_tokens],
               **account("openrouter", model, r)}
        append_jsonl(LOG, {"ts": utc_now(), "kind": "connection", **rec})
        conn.append(rec)
        print("connection:", rec)
    out["connection"] = conn

    # 2. error behaviour (format A agent on router_train questions)
    qs, _ = load_dataset("hotpotqa")
    train = sorted((q for q in qs if q.split == "router_train"), key=lambda q: q.qid)
    tokarev = [q for q in train if "Tokarev" in q.question]
    agent_cfg = copy.deepcopy(cfg)
    agent_cfg["provider"] = "openrouter"
    agent_cfg["agent"]["output_format"] = "finish_tool"
    # in-memory only (config.yaml untouched): live prices of the Groq endpoint on OpenRouter
    agent_cfg["prices"]["openrouter"].update(out["live_groq_prices_on_openrouter"])
    agent = ReActAgent(orc, HybridRetriever.for_dataset("hotpotqa"), agent_cfg)
    errs = []
    try:
        for q in ((tokarev + train)[:4] if "errors" in steps else []):
            for model in cfg["models"].values():
                res = agent.run(q.question, model=model, qid=q.qid)
                for s in res["steps"]:
                    if not s["error_code"]:
                        spent["usd"] += s["billed_cost_usd"] or 0.0
                append_jsonl(LOG, {"ts": utc_now(), "kind": "agent_run", **res})
                rejected = [s for s in res["steps"] if s["error_code"]]
                errs.append({"qid": q.qid, "model": model, "answer": res["answer"],
                             "error": res["error"], "n_rejected": len(rejected),
                             "rejected": [{"code": s["error_code"],
                                           "failed_generation": s["failed_generation"],
                                           "recovered_from": s["recovered_from"]}
                                          for s in rejected]})
                print(f"agent {model.split('/')[-1]} {q.qid}: answer={res['answer']!r} "
                      f"error={res['error']} rejected={len(rejected)}")
            if any(e["n_rejected"] or e["error"] for e in errs):
                break
    except BudgetExceeded as e:
        print("STOP:", e)
    out["error_behaviour"] = errs

    # 3. latency: Groq direct vs OpenRouter, gpt-oss-120b, interleaved
    model = cfg["models"]["strong"]
    lat = {"groq": [], "openrouter": []}
    try:
        if "latency" not in steps:
            raise RuntimeError("latency step not selected")
        if grc is None:
            raise RuntimeError("GROQ_API_KEY missing: latency comparison skipped")
        for c in (grc, orc):  # warm-up, excluded
            r = c.chat(model, SHORT)
            account(c.provider, model, r)
        for _ in range(5):
            for name, c in (("groq", grc), ("openrouter", orc)):
                r = c.chat(model, SHORT)
                cost = account(name, model, r)
                lat[name].append(r.latency_ms)
                append_jsonl(LOG, {"ts": utc_now(), "kind": "latency", "provider": name,
                                   "model": model, "latency_ms": r.latency_ms,
                                   "upstream": r.upstream, "provider_timing": r.provider_timing,
                                   "tokens": [r.input_tokens, r.output_tokens, r.reasoning_tokens],
                                   **cost})
                time.sleep(1)
    except (BudgetExceeded, openai.RateLimitError, RuntimeError) as e:
        print("latency test stopped:", type(e).__name__, e)
    out["latency_ms"] = lat
    if lat["groq"] and lat["openrouter"]:
        out["latency_summary"] = {
            "groq_mean": statistics.mean(lat["groq"]), "openrouter_mean": statistics.mean(lat["openrouter"]),
            "groq_median": statistics.median(lat["groq"]),
            "openrouter_median": statistics.median(lat["openrouter"]),
        }
        print("latency:", out["latency_summary"])

    # 4. cost: billed vs computed for every successful OpenRouter call in this run
    rows = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("ts", "") < out["ts"]:
            continue
        if rec.get("kind") in ("connection", "latency") and rec.get("billed_usd") is not None:
            rows.append((rec["computed_usd_groq_prices"], rec["billed_usd"]))
        if rec.get("kind") == "agent_run":
            for s in rec["steps"]:
                if s["billed_cost_usd"] is not None and not s["error_code"]:
                    comp = call_cost(rec["model"], s["input_tokens"], s["output_tokens"],
                                     s["reasoning_tokens"], config={**cfg, "provider": "groq"})
                    rows.append((comp, s["billed_cost_usd"]))
    out["cost_pairs"] = rows
    if rows:
        tc, tb = sum(r[0] for r in rows), sum(r[1] for r in rows)
        out["cost_summary"] = {"n_calls": len(rows), "computed_total": tc, "billed_total": tb,
                               "diff_pct": (tb - tc) / tc * 100 if tc else None,
                               "per_call_diff_pct": [round((b - c) / c * 100, 2) for c, b in rows if c]}
        print("cost:", out["cost_summary"])
    out["openrouter_key_usage_before"] = usage_before
    out["openrouter_key_usage_after"] = or_key_usage()
    out["spent_tracked_usd"] = spent["usd"]
    print(f"OpenRouter key usage: {usage_before} -> {out['openrouter_key_usage_after']}; "
          f"tracked spend {spent['usd']:.5f} USD")
    name = ("openrouter_validation.json" if len(steps) == 4
            else f"openrouter_validation_{'_'.join(sorted(steps))}.json")
    (ROOT / "results" / name).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
