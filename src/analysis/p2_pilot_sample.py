"""E1 pilot questions (PLAN.md 6.3): fixed before the pilot, no API call, no score read.

  python -m src.analysis.p2_pilot_sample   # -> results/p2_pilot_e1_questions.json

Per dataset 100 Phase 1 router_train questions, stratified by qtype (proportional, largest
remainder), seed 42. The same questions are used for every candidate. Checks: no qid in
Phase 1 val/test or Phase 2 val/test; no MiniLM cosine >= 0.95 to any Phase 1 val/test
question, Phase 1 cache-eval item, or Phase 2 val/test question; a gpt-oss-120b and a
gpt-oss-20b job record exists in logs/main_<ds>.jsonl for each question (reused, not rerun;
only presence and prompt_version are read here).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict

from src.config import ROOT, load_config
from src.data import load_dataset
from src.logging_utils import read_jsonl
from src.retrieval import embed

N = 100
COS = 0.95


def stratified(qs, n, seed):
    by = defaultdict(list)
    for q in sorted(qs, key=lambda q: q.qid):
        by[q.qtype].append(q)
    total = len(qs)
    raw = {t: n * len(v) / total for t, v in by.items()}
    quota = {t: int(r) for t, r in raw.items()}
    for t in sorted(raw, key=lambda t: (-(raw[t] - quota[t]), t))[: n - sum(quota.values())]:
        quota[t] += 1
    rng = random.Random(seed)
    out = []
    for t in sorted(by):
        out += rng.sample(by[t], quota[t])
    return out, quota


def main():
    cfg = load_config()
    seed = cfg["seed"]
    res = {"seed": seed, "n_per_dataset": N, "near_duplicate_cos": COS, "datasets": {}}
    for ds in ("hotpotqa", "musique"):
        q1, _ = load_dataset(ds)
        q2, _ = load_dataset(f"{ds}_p2")
        pool = [q for q in q1 if q.split == "router_train"]
        pick, quota = stratified(pool, N, seed)
        ids = sorted(q.qid for q in pick)
        held = [q for q in q1 if q.split in ("val", "test")] + list(q2)
        held_texts = [q.question for q in held]
        ce = ROOT / "data" / ds / "cache_eval.jsonl"
        held_texts += [r["question"] for r in read_jsonl(ce)] if ce.exists() else []
        S = embed([q.question for q in pick]) @ embed(held_texts).T
        jobs = defaultdict(set)
        pv = Counter()
        for r in read_jsonl(ROOT / "logs" / f"main_{ds}.jsonl"):
            if "cost_usd" in r and r.get("qid") in ids and not r.get("error"):
                jobs[r["model"]].add(r["qid"])
                pv[(r["model"], r.get("prompt_version"))] += 1
        res["datasets"][ds] = {
            "qids": ids,
            "sha256_qids": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "qtype_quota": quota,
            "pool_router_train": len(pool),
            "qid_overlap_heldout": len(set(ids) & {q.qid for q in held}),
            "max_cos_to_heldout": round(float(S.max()), 4),
            "pairs_ge_cos_heldout": int((S >= COS).sum()),
            "reused_jobs": {m: len(v) for m, v in jobs.items()},
            "reused_prompt_versions": {f"{m}|{p}": c for (m, p), c in pv.items()},
        }
    out = ROOT / "results" / "p2_pilot_e1_questions.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for ds, d in res["datasets"].items():
        print(ds, {k: v for k, v in d.items() if k != "qids"})


if __name__ == "__main__":
    main()
