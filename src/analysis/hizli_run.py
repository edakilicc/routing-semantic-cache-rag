"""Fast Qwen4, section C runs (PLAN_HIZLI.md). Paid; hard cap 2 USD over all logs/hizli_*. Validation questions only.

    python -m src.analysis.hizli_run c1     # endpoint list, 3 providers x 5 questions, pick one
    python -m src.analysis.hizli_run c2     # 100 originals per dataset x {low, off}, serial
    python -m src.analysis.hizli_run c5     # all remaining val items with the setting that passed C4
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

from src.agent import ReActAgent
from src.config import ROOT, load_config
from src.data import load_dataset
from src.data.base import check_frozen_data
from src.llm import LLMClient
from src.logging_utils import append_jsonl, utc_now
from src.metrics import score_answer
from src.retrieval import HybridRetriever
from src.run_agent import cache_eval_questions, git_state

M = "qwen/qwen4-35b-a3b"
RES, LOGS = ROOT / "results", ROOT / "logs"
DATASETS = ("hotpotqa", "musique")
CAP = 2.0


def cost_of(r):
    return max(r.get("cost_usd") or 0.0, r.get("billed_cost_usd") or 0.0)


def rows(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class Ledger:
    def __init__(self, folder=LOGS, cap=CAP, reserve=0.02):
        self.cap, self.reserve = cap, reserve
        self.spent = sum(cost_of(r) for p in sorted(Path(folder).glob("hizli_*.jsonl")) for r in rows(p))

    def add(self, x):
        self.spent += x

    def room(self):
        return self.spent + self.reserve <= self.cap


class Client(LLMClient):
    """The project's client; only the pinned endpoint and the reasoning switch differ."""
    off = False

    def effective_settings(self, model=None):
        s = super().effective_settings(model)
        if self.off:
            s["reasoning_effort"] = "off"
        return s

    def _request_kwargs(self, model=None):
        kw = super()._request_kwargs(model)
        if self.off:
            kw["extra_body"]["reasoning"] = {"enabled": False}
        return kw


def make_client(endpoint, off):
    cfg = copy.deepcopy(load_config())
    p = endpoint["pricing"]
    f = lambda k: float(p[k]) * 1e6 if p.get(k) else None
    cfg["e1_candidates"][M] = {"short": "qwen4", "endpoint_tag": endpoint["tag"], "provider_name": endpoint["provider_name"],
                               "reasoning": True, "prices": {"input": f("prompt"), "cached_input": f("input_cache_read"),
                                                             "output": f("completion")}}
    c = Client(cfg)
    c.off = off
    return c


def endpoints():
    LLMClient(load_config())                                             # loads .env and checks the key
    q = urllib.request.Request(f"https://openrouter.ai/api/v1/models/{M}/endpoints",
                               headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"].strip()})
    e = json.load(urllib.request.urlopen(q, timeout=30))["data"]["endpoints"]
    ok = [x for x in e if {"tools", "tool_choice"} <= set(x["supported_parameters"]) and x["quantization"] not in ("fp4", "int4")
          and x.get("throughput_last_30m")]
    ok.sort(key=lambda x: -x["throughput_last_30m"]["p50"])
    best = {}
    for x in ok:
        best.setdefault(x["provider_name"], x)
    keep = ("provider_name", "tag", "quantization", "throughput_last_30m", "latency_last_30m", "pricing")
    return [{k: x[k] for k in keep} for x in e], [{k: x[k] for k in keep} for x in list(best.values())[:3]]


def val_questions(ds):
    qs = load_dataset(f"{ds}_p2")[0]
    der, _ = cache_eval_questions(ROOT / "data" / f"{ds}_p2" / "cache_eval.jsonl", qs)
    return ({q.qid: q for q in qs if q.split == "val"}, {q.qid: q for q in der if q.split == "val"})


def sample(ds, n):
    return random.Random(42).sample(sorted(val_questions(ds)[0]), n)


def run_jobs(ds, jobs, out, led, git):
    """jobs: (question, agent, extra). Resumable; one job at a time."""
    done = {(r["qid"], r["variant"]) for r in rows(out)}
    for n, (q, agent, extra) in enumerate(jobs, 1):
        assert q.split == "val"
        if (q.qid, extra["variant"]) in done:
            continue
        if not led.room():
            print(f"STOP: budget {led.spent:.4f} of {led.cap} USD, {len(jobs) - n + 1} jobs left", flush=True)
            return False
        r = agent.run(q.question, model=M, qid=q.qid)
        r.update({"dataset": f"{ds}_p2", "split": "val", "qtype": q.qtype, "git": git, **extra,
                  "scores": score_answer(r["answer"], q.answer, r["supporting_doc_ids"], q.supporting_doc_ids,
                                         aliases=q.answer_aliases) if q.answer else None})
        append_jsonl(out, r)
        led.add(cost_of(r))
        if n % 10 == 0 or r["error"]:
            print(f"{ds} {n}/{len(jobs)} {extra['variant']} {r['latency_ms'] / 1000:.1f}s spend {led.spent:.4f} {r['error'] or ''}"[:220], flush=True)
    return True


def main():
    step, led, git = sys.argv[1], Ledger(), git_state()
    if step == "c1":
        allp, top = endpoints()
        (RES / "hizli_endpoints.json").write_text(json.dumps({"ts": utc_now(), "model": M, "all": allp, "top3": top}, indent=1), encoding="utf-8")
        print([(e["tag"], e["throughput_last_30m"]["p50"]) for e in top], flush=True)
        for ds, n in (("hotpotqa", 3), ("musique", 2)):
            check_frozen_data(f"{ds}_p2")
            ret, Q = HybridRetriever.for_dataset(f"{ds}_p2"), val_questions(ds)[0]
            ag = {e["tag"]: ReActAgent(c, ret, c.cfg) for e in top for c in [make_client(e, False)]}
            run_jobs(ds, [(Q[q], ag[t], {"variant": t}) for q in sample(ds, n) for t in ag], LOGS / "hizli_c1.jsonl", led, git)
        return
    C = json.loads((RES / "hizli_choice.json").read_text(encoding="utf-8"))
    e = C["endpoint"]
    variants = ("low", "off") if step == "c2" else (C["setting"],)
    ok = True
    for ds in DATASETS:
        check_frozen_data(f"{ds}_p2")
        Q, D = val_questions(ds)
        ret = HybridRetriever.for_dataset(f"{ds}_p2")
        ag = {v: ReActAgent(c, ret, c.cfg) for v in variants for c in [make_client(e, v == "off")]}
        first = sample(ds, 100)
        if step == "c2":
            jobs = [(Q[q], ag[v], {"variant": v}) for q in first for v in variants]
        else:
            jobs = [(q, ag[v], {"variant": v}) for v in variants for k, q in sorted({**Q, **D}.items()) if k not in first]
        random.Random(42).shuffle(jobs)
        ok = ok and run_jobs(ds, jobs, LOGS / f"hizli_{step}_{ds}.jsonl", led, git)
        if step == "c5" and ok:                                          # llm_error jobs once more, as in the main run
            bad = {r["qid"] for r in rows(LOGS / f"hizli_c5_{ds}.jsonl") if str(r.get("error") or "").startswith("llm_error")}
            ok = run_jobs(ds, [(q, a, {**x}) for q, a, x in jobs if q.qid in bad], LOGS / f"hizli_c5_retry_{ds}.jsonl", led, git)
        del ret, ag
    print("DONE" if ok else "INCOMPLETE", f"total spend {led.spent:.4f} USD", flush=True)


if __name__ == "__main__":
    main()
