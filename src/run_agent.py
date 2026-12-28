"""Batch runner: answer questions with one or more models and log every trajectory.

  python -m src.run_agent --out logs/pilot.jsonl --splits router_train --n 30
  python -m src.run_agent --out logs/full_hotpotqa.jsonl              # all 300 x 2 models
  python -m src.run_agent --out logs/cache_eval_hotpotqa.jsonl --cache-eval --hide-scores

--cache-eval (step 3.3) runs the paraphrase and near-miss edit items of
data/<dataset>/cache_eval.jsonl instead of the dataset questions (natural near-miss pairs
are real dataset questions, already in the main logs, and are skipped). An item's gold is
the original's answer (paraphrase) or none (edit without a new answer: not scored).

Jobs are (question, model) pairs in a seeded random order, so the two models are
interleaved. The run RESUMES: a job already in --out with no API error is skipped;
jobs that ended with an API error (llm_error) are run again. Each record holds the
full trajectory (src/agent.py), the scores (src/metrics.py), the split/type, and the
git commit of the code that produced it.
"""
from __future__ import annotations

import argparse
import copy
import random
import subprocess
import sys
import uuid
from pathlib import Path

from src.agent import FORMATS, SCHEDULES, ReActAgent
from src.config import ROOT, load_config
from src.data import load_dataset
from src.llm import GroqClient
from src.logging_utils import append_jsonl, read_jsonl
from src.metrics import score_answer
from src.data.base import Question, check_frozen_data
from src.budget import check_room, is_phase2
from dataclasses import replace
from src.retrieval import HybridRetriever


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "src", "config.yaml"))}


def job_key(qid: str, model: str, mode: str, fmt: str) -> tuple:
    return (qid, model, mode, fmt)


def done_keys(path: Path) -> set[tuple]:
    return {job_key(r["qid"], r["model"], r["retrieval_mode"],
                    r.get("output_format", "finish_tool"))
            for r in read_jsonl(path)
            if not str(r.get("error") or "").startswith("llm_error")}


CACHE_EVAL_RUN_TYPES = ("paraphrase", "near_miss_edit")


def cache_eval_questions(path: Path, questions: list[Question]) -> tuple[list[Question], dict]:
    """Questions for the cache-eval items in `path` (paraphrases and edits only), and
    item metadata by item id. Paraphrases keep the original's gold answer and support;
    edits have no support and, without a new answer, no gold (answer "")."""
    by_id = {q.qid: q for q in questions}
    out, meta = [], {}
    for it in read_jsonl(path):
        if it["type"] not in CACHE_EVAL_RUN_TYPES:
            continue
        orig = by_id[it["orig_id"]]
        assert it["split"] == orig.split
        para = it["type"] == "paraphrase"
        out.append(replace(orig, qid=it["id"], question=it["question"],
                           answer=it.get("gold") or "",
                           answer_aliases=list(it.get("gold_aliases") or []),
                           supporting_doc_ids=orig.supporting_doc_ids if para else [],
                           supporting_facts=orig.supporting_facts if para else []))
        meta[it["id"]] = {"orig_id": it["orig_id"], "type": it["type"],
                          "label": it["label"], "cosine_to_orig": it["cosine_to_orig"],
                          "has_gold": bool(it.get("gold"))}
    return sorted(out, key=lambda q: q.qid), meta


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="JSONL log file (appended, resumable)")
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--splits", nargs="+", default=["router_train", "val", "test"])
    ap.add_argument("--n", type=int, help="seeded sample of n questions from --splits")
    ap.add_argument("--qids-file", help="file with one qid per line (overrides --splits/--n)")
    ap.add_argument("--cache-eval", action="store_true",
                    help="run data/<dataset>/cache_eval.jsonl paraphrases + edits (step 3.3)")
    ap.add_argument("--models", nargs="+", default=["small", "strong"],
                    help="small | strong | full model names")
    ap.add_argument("--schedules", nargs="+", choices=list(SCHEDULES), default=None,
                    help="step-level routing policies (P1, P2) instead of --models; logged "
                         "with model = 'schedule:<P>'")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the job plan and exit (no API call)")
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--formats", nargs="+", default=[cfg["agent"]["output_format"]],
                    choices=list(FORMATS), help="agent output format(s); default from config")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-cost-usd", type=float, default=None,
                    help="stop before the next job once this run has spent this much "
                         "(max of our cost metric and the provider-reported cost)")
    ap.add_argument("--hide-scores", action="store_true",
                    help="do not print EM/F1/support per job (scores are still logged); "
                         "use for runs that include the test split (PLAN.md test rule)")
    ap.add_argument("--check-after", type=int, default=None,
                    help="after this many jobs of this run, check health per model and "
                         "stop (exit 3) if a limit below is exceeded")
    ap.add_argument("--max-reject-rate", type=float, default=0.05,
                    help="rejected calls / all LLM calls, per model")
    ap.add_argument("--max-llm-error-rate", type=float, default=0.02,
                    help="jobs ending in llm_error / jobs, per model")
    args = ap.parse_args()

    check_frozen_data(args.dataset)
    questions, _ = load_dataset(args.dataset)
    ce_meta = {}
    if args.cache_eval:
        questions, ce_meta = cache_eval_questions(
            ROOT / "data" / args.dataset / "cache_eval.jsonl", questions)
    if args.qids_file:
        wanted = Path(args.qids_file).read_text(encoding="utf-8").split()
        by_id = {q.qid: q for q in questions}
        selected = [by_id[x] for x in wanted]
    else:
        selected = sorted((q for q in questions if q.split in args.splits), key=lambda q: q.qid)
        if args.n:
            selected = random.Random(cfg["seed"]).sample(selected, args.n)
    models = ([f"schedule:{p}" for p in args.schedules] if args.schedules
              else [cfg["models"].get(m, m) for m in args.models])

    jobs = [(q, m, f) for q in selected for m in models for f in args.formats]
    random.Random(cfg["seed"]).shuffle(jobs)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    done = done_keys(out)
    todo = [(q, m, f) for q, m, f in jobs if job_key(q.qid, m, args.mode, f) not in done]
    if is_phase2(out) and todo and not args.dry_run:
        led = check_room(args.max_cost_usd, cfg)
        print(f"Phase 2 budget: spent {led['spent_usd']:.4f} of {led['cap_usd']:.2f} USD; "
              f"this run's cap {args.max_cost_usd:.4f}")
    run_id = uuid.uuid4().hex[:8]
    run_name = args.run_name or out.stem
    git = git_state()
    print(f"{len(selected)} questions x {len(models)} models x {len(args.formats)} formats "
          f"= {len(jobs)} jobs; "
          f"{len(jobs) - len(todo)} already done; {len(todo)} to run -> {out}")
    if git["dirty"]:
        print("WARNING: uncommitted changes in src/ or config.yaml; the logged commit "
              "does not fully describe this run.")
    if args.dry_run:
        from collections import Counter
        print("dry run: jobs by model", dict(Counter(m for _, m, _ in todo)),
              "| by split", dict(Counter(q.split for q, _, _ in todo)))
        return
    if not todo:
        return

    client, retriever = GroqClient(cfg), HybridRetriever.for_dataset(args.dataset)
    agents = {}
    for f in args.formats:
        fcfg = copy.deepcopy(cfg)
        fcfg["agent"]["output_format"] = f
        agents[f] = ReActAgent(client, retriever, fcfg, retrieval_mode=args.mode)
    spent = 0.0
    health = {}   # model -> counters for this run
    for i, (q, model, fmt) in enumerate(todo, 1):
        if args.max_cost_usd is not None and spent >= args.max_cost_usd:
            print(f"STOP: spent {spent:.4f} USD >= --max-cost-usd {args.max_cost_usd}; "
                  f"{len(todo) - i + 1} jobs left (rerun the same command to continue)")
            break
        sched = model.split(":", 1)[1] if model.startswith("schedule:") else None
        res = agents[fmt].run(q.question, model=model, qid=q.qid, schedule=sched)
        spent += max(res["cost_usd"], res.get("billed_cost_usd") or 0.0)
        res.update({
            "run_id": run_id, "run_name": run_name, "git": git, "dataset": q.dataset,
            "split": q.split, "qtype": q.qtype, "gold_answer": q.answer,
            "gold_answer_aliases": q.answer_aliases,
            "gold_supporting_doc_ids": q.supporting_doc_ids,
            "scores": (score_answer(res["answer"], q.answer, res["supporting_doc_ids"],
                                    q.supporting_doc_ids, aliases=q.answer_aliases)
                       if q.answer else None),
        })
        if q.qid in ce_meta:
            res["cache_eval"] = ce_meta[q.qid]
        append_jsonl(out, res)
        s = res["scores"]
        flag = f" ERROR {res['error']}" if res["error"] else ""
        flag += f" rejected={res['n_rejected_calls']}" if res["n_rejected_calls"] else ""
        score_txt = "" if (args.hide_scores or s is None) else (
            f"EM={s['em']:.0f} F1={s['f1']:.2f} spR={s['sp_recall']:.2f} ")
        print(f"[{i}/{len(todo)}] {model.split('/')[-1]:13s} {fmt:11s} {q.qid} {score_txt}"
              f"calls={res['n_llm_calls']} "
              f"{res['latency_ms'] / 1000:.1f}s{flag} | run spend {spent:.4f} USD", flush=True)
        h = health.setdefault(model, {"jobs": 0, "calls": 0, "rejected": 0, "llm_error": 0,
                                      "no_answer": 0})
        h["jobs"] += 1
        h["calls"] += res["n_llm_calls"]
        h["rejected"] += res["n_rejected_calls"]
        h["llm_error"] += str(res.get("error") or "").startswith("llm_error")
        h["no_answer"] += not (res.get("answer") or "").strip()
        if args.check_after and i == args.check_after:
            if not health_ok(health, args):
                print(f"STOP: health check after {i} jobs failed; "
                      f"{len(todo) - i} jobs left (rerun the same command to continue)", flush=True)
                sys.exit(3)


def health_ok(health: dict, args) -> bool:
    ok = True
    for model, h in sorted(health.items()):
        rej = h["rejected"] / h["calls"] if h["calls"] else 0.0
        err = h["llm_error"] / h["jobs"] if h["jobs"] else 0.0
        bad = rej > args.max_reject_rate or err > args.max_llm_error_rate
        ok &= not bad
        print(f"HEALTH {model.split('/')[-1]}: jobs {h['jobs']}, calls {h['calls']}, "
              f"rejected {h['rejected']} ({rej:.1%}, limit {args.max_reject_rate:.0%}), "
              f"llm_error {h['llm_error']} ({err:.1%}, limit {args.max_llm_error_rate:.0%}), "
              f"no_answer {h['no_answer']}" + ("  <-- OVER LIMIT" if bad else ""), flush=True)
    return ok


if __name__ == "__main__":
    main()
