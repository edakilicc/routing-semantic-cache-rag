"""E1 pilot (PLAN.md 6.3): verification, runs and the pre-registered selection rule.

  python -m src.analysis.e1_pilot verify     # re-fetch endpoints, compare, one test call each
  python -m src.analysis.e1_pilot run        # pilot runs for candidates that passed (0.15 $ each)
  python -m src.analysis.e1_pilot report     # measures + gates + weighted score (rule fixed)

Verification: the endpoints of every candidate are fetched again from the public OpenRouter
API and compared with the dated snapshot (provider, tag, prices, tools / tool_choice, status,
`reasoning` parameter). Then one test call per candidate through the pinned endpoint with the
agent's first-call format (system prompt B, `search` tool, tool_choice auto). The candidate
passes if the endpoint exists with tools, the call succeeds, the upstream equals the pinned
provider and the tool call parses. No fallback provider. Spend cap of this step: 0.02 $.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone

from src.budget import check_room, ledger
from src.config import ROOT, load_config
from src.cost import call_cost
from src.llm import LLMClient
from src.prompts import QUESTION_TEMPLATE, SEARCH_TOOL, SYSTEM_PROMPT_JSON

SNAPSHOT = ROOT / "results" / "p2_openrouter_candidates_20261216.json"
VERIFY_OUT = ROOT / "results" / "p2_e1_verification.json"
VERIFY_LOG = ROOT / "logs" / "p2_pilot_e1_verify.jsonl"
QUESTIONS = ROOT / "results" / "p2_pilot_e1_questions.json"
VERIFY_CAP = 0.02
RUN_CAP = 0.15
TOTAL_CAP = 0.77
TEST_QUESTION = "Which country is the city of Ankara the capital of?"


def fetch_endpoints(model):
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}),
                                timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))["data"]


def per_m(x):
    return None if x in (None, "", "-1") else round(float(x) * 1e6, 6)


def verify():
    cfg = load_config()
    check_room(VERIFY_CAP, cfg)
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["models"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    out = {"read_at_utc": now, "snapshot": SNAPSHOT.name, "candidates": {}}
    client = LLMClient(cfg)
    spent = 0.0
    for model, c in cfg["e1_candidates"].items():
        d = fetch_endpoints(model)
        eps = d.get("endpoints") or []
        ep = next((e for e in eps if e.get("tag") == c["endpoint_tag"]), None)
        old = next((e for e in snap[model]["endpoints"] if e["tag"] == c["endpoint_tag"]), None)
        rec = {"endpoint_found": ep is not None, "pinned": c["endpoint_tag"]}
        if ep is not None:
            pr = ep.get("pricing") or {}
            sp = ep.get("supported_parameters") or []
            now_v = {"provider": ep.get("provider_name"), "quantization": ep.get("quantization"),
                     "prompt": per_m(pr.get("prompt")), "completion": per_m(pr.get("completion")),
                     "input_cache_read": per_m(pr.get("input_cache_read")),
                     "tools": "tools" in sp, "tool_choice": "tool_choice" in sp,
                     "reasoning_param": "reasoning" in sp, "status": ep.get("status"),
                     "uptime_last_30m": ep.get("uptime_last_30m")}
            rec["now"] = now_v
            rec["snapshot"] = old
            rec["differences"] = {k: [old.get(k), now_v[k]] for k in
                                  ("provider", "quantization", "prompt", "completion", "input_cache_read",
                                   "tools", "tool_choice", "status") if old and old.get(k) != now_v[k]}
            cfg_p = c["prices"]
            rec["config_prices_match_now"] = (cfg_p["input"] == now_v["prompt"]
                                              and cfg_p["output"] == now_v["completion"]
                                              and (cfg_p["cached_input"] or 0) == (now_v["input_cache_read"] or 0))
            rec["reasoning_setting_ok"] = (not c["reasoning"]) or now_v["reasoning_param"]
        ok_ep = bool(ep) and rec["now"]["tools"] and rec["now"]["tool_choice"]
        test = {"called": False}
        if ok_ep and spent < VERIFY_CAP:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT_JSON.format(max_searches=cfg["agent"]["max_searches"])},
                    {"role": "user", "content": QUESTION_TEMPLATE.format(question=TEST_QUESTION)}]
            try:
                r = client.chat(model, msgs, log_path=VERIFY_LOG,
                                log_extra={"purpose": "e1_verify", "model": model},
                                tools=[SEARCH_TOOL], tool_choice="auto", parallel_tool_calls=False)
                cost = call_cost(model, r.input_tokens, r.output_tokens, min(r.reasoning_tokens, r.output_tokens),
                                 r.cached_input_tokens, cfg) if not r.error_code else 0.0
                spent += cost
                parsed = None
                if r.tool_calls:
                    try:
                        a = json.loads(r.tool_calls[0]["arguments"] or "{}")
                        parsed = r.tool_calls[0]["name"] == "search" and isinstance(a.get("query"), str)
                    except json.JSONDecodeError:
                        parsed = False
                test = {"called": True, "error_code": r.error_code, "error_type": r.error_type,
                        "upstream": r.upstream, "upstream_ok": r.upstream == c["provider_name"],
                        "tool_calls": r.tool_calls, "tool_call_parsed": parsed,
                        "content": (r.content or "")[:300], "finish_reason": r.finish_reason,
                        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                        "reasoning_tokens": r.reasoning_tokens, "latency_ms": r.latency_ms,
                        "cost_usd": cost, "billed_cost_usd": r.billed_cost_usd}
            except Exception as e:  # noqa: BLE001 - a failing candidate is a result, not a crash
                test = {"called": True, "exception": f"{type(e).__name__}: {str(e)[:400]}"}
        rec["test_call"] = test
        rec["passed"] = bool(ok_ep and test.get("called") and not test.get("exception")
                             and not test.get("error_code") and test.get("upstream_ok")
                             and test.get("tool_call_parsed"))
        out["candidates"][model] = rec
        print(model, "PASSED" if rec["passed"] else "FAILED", json.dumps(
            {k: rec.get(k) for k in ("differences", "config_prices_match_now")}), flush=True)
    out["verify_spend_usd"] = spent
    VERIFY_OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


def run(only=None):
    cfg = load_config()
    v = json.loads(VERIFY_OUT.read_text(encoding="utf-8"))
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    passed = [m for m, r in v["candidates"].items() if r["passed"]]
    py = sys.executable
    for m in passed:
        short = cfg["e1_candidates"][m]["short"]
        if only and short not in only:
            continue
        out = ROOT / "logs" / f"p2_pilot_e1_{short}.jsonl"
        for ds in ("hotpotqa", "musique"):
            qf = ROOT / "data" / "routing_p2" / f"e1_qids_{ds}.txt"
            qf.parent.mkdir(parents=True, exist_ok=True)
            qf.write_text("\n".join(qs["datasets"][ds]["qids"]), encoding="utf-8")
            spent_m = sum(float(r.get("cost_usd") or 0) for r in _read(out))
            pilot_total = sum(e["cost_usd"] for k, e in ledger(cfg)["per_log"].items()
                              if k.startswith("p2_pilot_e1"))
            cap = round(RUN_CAP - spent_m, 6)
            if pilot_total + cap > TOTAL_CAP + 1e-9:
                raise SystemExit(f"pilot total {pilot_total:.4f} + {cap} > {TOTAL_CAP}")
            if cap <= 0:
                print(f"{short}: candidate cap reached"); break
            cmd = [py, "-m", "src.run_agent", "--out", str(out), "--dataset", ds, "--qids-file", str(qf),
                   "--models", m, "--max-cost-usd", str(cap), "--hide-scores"]
            print(">>", short, ds, "cap", cap, flush=True)
            subprocess.run(cmd, check=False, cwd=ROOT)


def _read(path):
    from src.logging_utils import read_jsonl
    return list(read_jsonl(path)) if path.exists() else []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["verify", "run", "report"])
    ap.add_argument("--only", nargs="*", help="candidate short names (run)")
    a = ap.parse_args()
    {"verify": verify, "run": lambda: run(a.only)}.get(a.step, lambda: (_ for _ in ()).throw(SystemExit("report: see e1_report")))()
