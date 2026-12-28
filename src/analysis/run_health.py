"""Process health of a run log, WITHOUT answer quality (PLAN.md test rule).

python -m src.analysis.run_health logs/main_hotpotqa.jsonl [--expected-jobs 1000]

Reports, per model: jobs, llm_error, unanswered questions, rejected calls / all calls
(by error type), cost (our metric and provider-billed), latency, retry waits, and the
wall-clock span of the run. It never reads or prints EM/F1/support scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime

import numpy as np

from src.config import ROOT
from src.logging_utils import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--expected-jobs", type=int)
    args = ap.parse_args()
    recs = {}
    for r in read_jsonl(ROOT / args.log):
        recs[(r["qid"], r["model"], r.get("retrieval_mode"), r.get("output_format"))] = r
    rs = list(recs.values())
    ts = sorted(datetime.fromisoformat(r["ts"]) for r in read_jsonl(ROOT / args.log))
    print(f"{args.log}: {len(rs)} jobs (latest per key)"
          + (f" of {args.expected_jobs} expected" if args.expected_jobs else "")
          + f"; records written {len(ts)}; span {ts[0]:%H:%M}-{ts[-1]:%H:%M} UTC "
            f"({(ts[-1] - ts[0]).total_seconds() / 60:.1f} min)")
    print("splits:", dict(Counter(r["split"] for r in rs)),
          "| prompt versions:", dict(Counter(r["prompt_version"] for r in rs)),
          "| git:", dict(Counter((r["git"]["commit"][:7], r["git"]["dirty"]) for r in rs)))
    for m in sorted({r["model"] for r in rs}):
        g = [r for r in rs if r["model"] == m]
        calls = sum(r["n_llm_calls"] for r in g)
        rej = sum(r["n_rejected_calls"] for r in g)
        types = Counter(s.get("error_type") or s.get("error_code")
                        for r in g for s in r["steps"] if s.get("error_code"))
        llm_err = [r for r in g if str(r.get("error") or "").startswith("llm_error")]
        no_ans = sum(not (r.get("answer") or "").strip() for r in g)
        cost = sum(r["cost_usd"] for r in g)
        billed = [r["billed_cost_usd"] for r in g if r.get("billed_cost_usd") is not None]
        lat = np.array([r["latency_ms"] for r in g]) / 1000
        print(f"\n{m.split('/')[-1]}: jobs {len(g)}, llm_error {len(llm_err)} "
              f"({len(llm_err) / len(g):.1%}), no_answer {no_ans}, "
              f"rejected calls {rej}/{calls} ({rej / calls:.1%}) {dict(types)}")
        print(f"  cost (Groq list) {cost:.4f} USD, billed {sum(billed):.4f} USD "
              f"(on {len(billed)} jobs), per job {cost / len(g):.5f}")
        print(f"  latency mean {lat.mean():.2f} s, p95 {np.percentile(lat, 95):.2f} s; "
              f"mean LLM calls {calls / len(g):.2f}; "
              f"retry wait total {sum(r.get('retry_wait_ms') or 0 for r in g) / 1000:.1f} s")
        for r in llm_err[:3]:
            print(f"  llm_error example: {r['qid']}: {str(r['error'])[:160]}")


if __name__ == "__main__":
    main()
