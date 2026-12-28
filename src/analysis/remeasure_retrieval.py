"""Re-measure retrieval time for derived-item jobs whose retrieval ran on a busy machine
(PLAN.md 6.1, registered deviation, 17.12.2026). No API call, no score read.

  python -m src.analysis.remeasure_retrieval

While logs/p2_cache_eval_hotpotqa_p2.jsonl was being written, the Phase 2 train data
preparation and part embeddings ran on the same machine between 19:00 and 19:50 UTC
(16.12.2026); the per-search retrieval median rose from ~60-75 ms to 130-240 ms. Retrieval
is deterministic, so each logged search query of the affected jobs is run again with the
same retriever (same corpus, k, mode) on an idle machine and timed the same way as the
agent (perf_counter around retriever.search). A control set of 300 jobs from outside the
window (seed 42) is re-measured in the same pass, interleaved in random order, to show
that the re-measurement reproduces undisturbed values.

Output (the raw log is not changed):
  logs/p2_cache_eval_hotpotqa_p2.retrieval_remeasured.jsonl  one row per job (affected +
      control): retrieval_ms_remeasured, latency_ms_remeasured = llm_latency_ms +
      retrieval_ms_remeasured, ids_match (same retrieved ids as logged)
  results/p2_retrieval_remeasure_hotpotqa_p2.json  summary and control comparison
"""
from __future__ import annotations

import json
import random
import statistics as st
import time

import numpy as np

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl
from src.retrieval import HybridRetriever

DATASET = "hotpotqa_p2"
LOG = ROOT / "logs" / "p2_cache_eval_hotpotqa_p2.jsonl"
OUT = ROOT / "logs" / "p2_cache_eval_hotpotqa_p2.retrieval_remeasured.jsonl"
SUMMARY = ROOT / "results" / "p2_retrieval_remeasure_hotpotqa_p2.json"
WINDOW = ("2026-12-16T19:00:00", "2026-12-16T19:50:00")   # UTC, from 10-min retrieval medians
N_CONTROL = 300


def searches(r):
    return [s for s in r.get("steps", []) if s.get("type") == "search" and s.get("retrieved_ids")]


def boot_ci(x, seed, n=2000):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def main():
    cfg = load_config()
    seed = cfg["seed"]
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    jobs = [r for r in read_jsonl(LOG) if "cost_usd" in r]
    affected = [r for r in jobs if WINDOW[0] <= r["ts"][:19] < WINDOW[1]]
    rest = [r for r in jobs if not (WINDOW[0] <= r["ts"][:19] < WINDOW[1])]
    control = random.Random(seed).sample(rest, N_CONTROL)
    work = [("affected", r) for r in affected] + [("control", r) for r in control]
    random.Random(seed).shuffle(work)
    ret = HybridRetriever.for_dataset(DATASET)
    for r in control[:20]:                       # warm-up, not measured
        for s in searches(r):
            ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
    rows = []
    for group, r in work:
        new_ms, match = [], True
        for s in searches(r):
            t0 = time.perf_counter()
            res = ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
            new_ms.append(round((time.perf_counter() - t0) * 1000, 2))
            match &= [x["doc_id"] for x in res] == s["retrieved_ids"]
        new = round(sum(new_ms), 2)
        rows.append({"qid": r["qid"], "model": r["model"], "ts": r["ts"], "group": group,
                     "n_searches_measured": len(new_ms), "retrieval_ms_logged": r["retrieval_ms"],
                     "retrieval_ms_remeasured": new, "step_retrieval_ms_remeasured": new_ms,
                     "llm_latency_ms": r["llm_latency_ms"], "latency_ms_logged": r["latency_ms"],
                     "latency_ms_remeasured": round(r["llm_latency_ms"] + new, 1),
                     "ids_match": match})
    with open(OUT, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    def per_search(xs, key):
        return [x[key] / x["n_searches_measured"] for x in xs if x["n_searches_measured"]]

    summ = {"window_utc": WINDOW, "jobs_total": len(jobs), "affected_jobs": len(affected),
            "control_jobs": N_CONTROL, "seed": seed, "ids_match_all": all(x["ids_match"] for x in rows),
            "ids_mismatch": sum(not x["ids_match"] for x in rows)}
    for g in ("affected", "control"):
        xs = [x for x in rows if x["group"] == g]
        old, new = per_search(xs, "retrieval_ms_logged"), per_search(xs, "retrieval_ms_remeasured")
        diff = [b - a for a, b in zip(old, new)]
        summ[g] = {"jobs_with_search": len(old),
                   "per_search_ms_logged_median": round(st.median(old), 2),
                   "per_search_ms_remeasured_median": round(st.median(new), 2),
                   "paired_diff_median_ms": round(st.median(diff), 2),
                   "paired_diff_median_ci95": boot_ci(diff, seed),
                   "job_latency_ms_logged_mean": round(st.mean(x["latency_ms_logged"] for x in xs), 1),
                   "job_latency_ms_remeasured_mean": round(st.mean(x["latency_ms_remeasured"] for x in xs), 1)}
    SUMMARY.write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
