"""Re-measure retrieval time for ALL Phase 2 val/test jobs (original + derived, both datasets)
on an idle machine (PLAN.md 6.1, registered deviation, 17.12.2026, decided before any test
score was seen). No API call; reads only queries, retrieved ids and timing fields, never scores.

  python -m src.analysis.remeasure_retrieval_p2
  python -m src.analysis.remeasure_retrieval_p2 --pair qwen4   # E1 second pair (PLAN.md 6.2,
      18.12.2026): Qwen4 val/test jobs + a control of 300 random 20b-pair jobs in the same session

Why: the first re-measurement (src.analysis.remeasure_retrieval, HotpotQA_p2 derived jobs in a
busy window only) showed that re-measured values are systematically ~25 ms/search faster than
undisturbed logged values (tight loop, warm caches), so they cannot be mixed with logged ones.
Therefore every Phase 2 val/test job is re-measured the same way and the latency analysis uses
the re-measured retrieval time everywhere; logged latency is reported as a sensitivity analysis.

Method (same as the first pass): for each job (latest record per key), each logged search query
is run again with the same retriever (dataset corpus, k, mode) and timed with perf_counter
around retriever.search; the job's retrieval time is the sum. Jobs of a dataset (both logs, both
splits, both models) are interleaved in random order (seed 42) after a 20-job warm-up.

Output (raw logs unchanged):
  logs/p2_retrieval_remeasured_<ds>.jsonl  one row per job: log, qid, model, split, key fields,
      retrieval_ms_logged/remeasured, llm_latency_ms, latency_ms_logged/remeasured, ids_match,
      latency_valid (60 s single-call rule, decision 18)
  results/p2_retrieval_remeasure_all.json   health summary (no scores)

Use in analysis: remeasured_latency(ds) -> {(log, qid, model, retrieval_mode, output_format): ms}.
"""
from __future__ import annotations

import json
import random
import statistics as st
import time

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl
from src.retrieval import HybridRetriever

DATASETS = ("hotpotqa_p2", "musique_p2")
LOGS = {ds: [f"p2_main_{ds}.jsonl", f"p2_cache_eval_{ds}.jsonl"] for ds in DATASETS}
SUMMARY = ROOT / "results" / "p2_retrieval_remeasure_all.json"
BUSY_WINDOW = ("2026-12-16T19:00:00", "2026-12-16T19:50:00")   # HotpotQA_p2 derived only


QWEN_LOGS = {ds: [f"p2_e1full_qwen4_main_{ds}.jsonl", f"p2_e1full_qwen4_cache_eval_{ds}.jsonl"]
             for ds in DATASETS}
N_CONTROL = 300
CONTROL_MAX_MEDIAN_DIFF_MS = 5.0


def out_path(ds, pair="20b"):
    sfx = "" if pair == "20b" else f"_{pair}"
    return ROOT / "logs" / f"p2_retrieval_remeasured_{ds}{sfx}.jsonl"


def key(r):
    return (r["qid"], r["model"], r.get("retrieval_mode"), r.get("output_format"))


def latest_jobs(path):
    recs = {}
    for r in read_jsonl(path):
        if "cost_usd" in r:
            recs[key(r)] = r
    return list(recs.values())


def searches(r):
    return [s for s in r.get("steps", []) if s.get("type") == "search" and s.get("retrieved_ids")]


def remeasured_latency(ds, pair="20b"):
    """{(log, qid, model, retrieval_mode, output_format): latency_ms_remeasured} for analysis."""
    return {(x["log"], x["qid"], x["model"], x["retrieval_mode"], x["output_format"]):
            x["latency_ms_remeasured"] for x in read_jsonl(out_path(ds, pair))
            if not x.get("control")}


def _med(xs):
    return round(st.median(xs), 2) if xs else None


def main_qwen4():
    """Same method for the Qwen4 jobs; 300 random 20b-pair jobs are mixed into the same
    shuffled order as a between-session control (compared with the 17.12 re-measurement)."""
    cfg = load_config()
    seed = cfg["seed"]
    timeout = cfg["api"]["timeout_s"] * 1000
    summary = ROOT / "results" / "p2_retrieval_remeasure_qwen4.json"
    for ds in DATASETS:
        if out_path(ds, "qwen4").exists():
            raise SystemExit(f"{out_path(ds, 'qwen4')} exists; not overwriting")
    summ = {"seed": seed, "control_rule_ms": CONTROL_MAX_MEDIAN_DIFF_MS, "datasets": {}}
    for ds in DATASETS:
        prev = {(x["log"], x["qid"], x["model"], x["retrieval_mode"], x["output_format"]): x
                for x in read_jsonl(out_path(ds))}
        old = [(log, r) for log in LOGS[ds] for r in latest_jobs(ROOT / "logs" / log)]
        ctrl = random.Random(seed).sample(old, N_CONTROL)
        work = [(log, r, False) for log in QWEN_LOGS[ds] for r in latest_jobs(ROOT / "logs" / log)]
        work += [(log, r, True) for log, r in ctrl]
        random.Random(seed).shuffle(work)
        ret = HybridRetriever.for_dataset(ds)
        for _, r, _c in work[:20]:                     # warm-up, not measured
            for s in searches(r):
                ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
        t_start = time.time()
        rows = []
        for log, r, is_ctrl in work:
            new_ms, match = [], True
            for s in searches(r):
                t0 = time.perf_counter()
                res = ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
                new_ms.append(round((time.perf_counter() - t0) * 1000, 2))
                match &= [x["doc_id"] for x in res] == s["retrieved_ids"]
            new = round(sum(new_ms), 2)
            row = {"log": log, "qid": r["qid"], "model": r["model"], "split": r["split"],
                   "retrieval_mode": r.get("retrieval_mode"), "output_format": r.get("output_format"),
                   "ts": r["ts"], "n_searches_measured": len(new_ms),
                   "retrieval_ms_logged": r["retrieval_ms"], "retrieval_ms_remeasured": new,
                   "step_retrieval_ms_remeasured": new_ms, "llm_latency_ms": r["llm_latency_ms"],
                   "latency_ms_logged": r["latency_ms"],
                   "latency_ms_remeasured": round(r["llm_latency_ms"] + new, 1),
                   "latency_valid": all((s.get("llm_latency_ms") or 0) <= timeout for s in r["steps"]),
                   "ids_match": match, "control": is_ctrl}
            if is_ctrl:
                p = prev[(log, r["qid"], r["model"], r.get("retrieval_mode"), r.get("output_format"))]
                row["retrieval_ms_remeasured_1712"] = p["retrieval_ms_remeasured"]
            rows.append(row)
        with open(out_path(ds, "qwen4"), "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

        def ps(xs, k):
            return [x[k] / x["n_searches_measured"] for x in xs if x["n_searches_measured"]]

        q = [x for x in rows if not x["control"]]
        c = [x for x in rows if x["control"]]
        diff = _med([b - a for a, b in zip(ps(c, "retrieval_ms_remeasured_1712"),
                                           ps(c, "retrieval_ms_remeasured"))])
        d = {"jobs": len(q), "control_jobs": len(c), "minutes": round((time.time() - t_start) / 60, 1),
             "ids_mismatch": sum(not x["ids_match"] for x in rows),
             "jobs_without_search": sum(x["n_searches_measured"] == 0 for x in q),
             "latency_invalid_60s": sum(not x["latency_valid"] for x in q),
             "control": {"per_search_ms_1712_median": _med(ps(c, "retrieval_ms_remeasured_1712")),
                         "per_search_ms_now_median": _med(ps(c, "retrieval_ms_remeasured")),
                         "paired_diff_median_ms": diff,
                         "drift": bool(diff is not None and abs(diff) > CONTROL_MAX_MEDIAN_DIFF_MS)},
             "groups": {}}
        groups = {}
        for x in q:
            groups.setdefault(f'{x["log"].removesuffix(".jsonl")}|{x["split"]}', []).append(x)
        for g, xs in sorted(groups.items()):
            old_, new_ = ps(xs, "retrieval_ms_logged"), ps(xs, "retrieval_ms_remeasured")
            d["groups"][g] = {"jobs": len(xs), "per_search_ms_logged_median": _med(old_),
                              "per_search_ms_remeasured_median": _med(new_),
                              "paired_diff_median_ms": _med([b - a for a, b in zip(old_, new_)])}
        summ["datasets"][ds] = d
    summary.write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


def main():
    cfg = load_config()
    seed = cfg["seed"]
    timeout = cfg["api"]["timeout_s"] * 1000
    for ds in DATASETS:
        if out_path(ds).exists():
            raise SystemExit(f"{out_path(ds)} exists; not overwriting")
    summ = {"seed": seed, "datasets": {}}
    for ds in DATASETS:
        work = [(log, r) for log in LOGS[ds] for r in latest_jobs(ROOT / "logs" / log)]
        random.Random(seed).shuffle(work)
        ret = HybridRetriever.for_dataset(ds)
        for _, r in work[:20]:                         # warm-up, not measured
            for s in searches(r):
                ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
        t_start = time.time()
        rows = []
        for log, r in work:
            new_ms, match = [], True
            for s in searches(r):
                t0 = time.perf_counter()
                res = ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
                new_ms.append(round((time.perf_counter() - t0) * 1000, 2))
                match &= [x["doc_id"] for x in res] == s["retrieved_ids"]
            new = round(sum(new_ms), 2)
            rows.append({"log": log, "qid": r["qid"], "model": r["model"], "split": r["split"],
                         "retrieval_mode": r.get("retrieval_mode"), "output_format": r.get("output_format"),
                         "ts": r["ts"], "n_searches_measured": len(new_ms),
                         "retrieval_ms_logged": r["retrieval_ms"], "retrieval_ms_remeasured": new,
                         "step_retrieval_ms_remeasured": new_ms, "llm_latency_ms": r["llm_latency_ms"],
                         "latency_ms_logged": r["latency_ms"],
                         "latency_ms_remeasured": round(r["llm_latency_ms"] + new, 1),
                         "latency_valid": all((s.get("llm_latency_ms") or 0) <= timeout for s in r["steps"]),
                         "ids_match": match})
        with open(out_path(ds), "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

        def ps(xs, k):
            return [x[k] / x["n_searches_measured"] for x in xs if x["n_searches_measured"]]

        d = {"jobs": len(rows), "minutes": round((time.time() - t_start) / 60, 1),
             "ids_mismatch": sum(not x["ids_match"] for x in rows),
             "jobs_without_search": sum(x["n_searches_measured"] == 0 for x in rows),
             "latency_invalid_60s": sum(not x["latency_valid"] for x in rows), "groups": {}}
        groups = {}
        for x in rows:
            busy = x["log"].startswith("p2_cache_eval_hotpotqa") and BUSY_WINDOW[0] <= x["ts"][:19] < BUSY_WINDOW[1]
            g = f'{x["log"].removesuffix(".jsonl")}|{x["split"]}' + ("|busy_window" if busy else "")
            groups.setdefault(g, []).append(x)
        for g, xs in sorted(groups.items()):
            old, new = ps(xs, "retrieval_ms_logged"), ps(xs, "retrieval_ms_remeasured")
            d["groups"][g] = {"jobs": len(xs),
                              "per_search_ms_logged_median": _med(old),
                              "per_search_ms_remeasured_median": _med(new),
                              "paired_diff_median_ms": _med([b - a for a, b in zip(old, new)])}
        summ["datasets"][ds] = d
    SUMMARY.write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="20b", choices=["20b", "qwen4"])
    main_qwen4() if ap.parse_args().pair == "qwen4" else main()
