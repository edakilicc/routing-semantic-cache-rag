"""Step 1.3: supporting-paragraph recall@k of BM25, dense and hybrid retrieval.

  python -m src.eval_retrieval --dataset hotpotqa --n 50 --k 3
  # same questions as an earlier run, other output name (e.g. after the corpus grew):
  python -m src.eval_retrieval --qids-from results/retrieval_recall_hotpotqa_per_q.csv --tag corpus500

Uses ONLY the router_train split (never val/test). Each question's full text is the
single query (no agent, no reformulation). Writes:
  results/retrieval_recall_<dataset>.csv            summary per mode (and per type)
  results/retrieval_recall_<dataset>_per_q.csv      per question and mode
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data import load_dataset
from src.retrieval import HybridRetriever

MODES = ("bm25", "dense", "hybrid")


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--qids-from", help="per_q CSV of an earlier run: evaluate the same questions")
    ap.add_argument("--tag", help="suffix for the output files (keeps earlier tables)")
    ap.add_argument("--split", default="router_train", choices=["router_train", "val"],
                    help="Phase 2 corpus part 0 has no router_train: use val (never test)")
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["seed"]

    questions, _ = load_dataset(args.dataset)
    pool = sorted((q for q in questions if q.split == args.split), key=lambda q: q.qid)
    if args.qids_from:
        wanted = list(dict.fromkeys(pd.read_csv(ROOT / args.qids_from)["qid"].astype(str)))
        by_id = {q.qid: q for q in pool}
        missing = [x for x in wanted if x not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} qids not in router_train: {missing[:3]}")
        sample = [by_id[x] for x in wanted]
        args.n = len(sample)
    else:
        sample = random.Random(seed).sample(pool, args.n)
    retriever = HybridRetriever.for_dataset(args.dataset)

    rows = []
    for q in sample:
        gold = set(q.supporting_doc_ids)
        for mode in MODES:
            got = [r["doc_id"] for r in retriever.search(q.question, k=args.k, mode=mode)]
            hit = len(gold & set(got))
            rows.append({
                "qid": q.qid, "qtype": q.qtype, "mode": mode,
                "recall": hit / len(gold), "all_found": int(hit == len(gold)),
                "n_gold": len(gold), "retrieved": " ".join(got),
            })
    per_q = pd.DataFrame(rows)

    summary = []
    for group, df in [("all", per_q)] + [(t, d) for t, d in per_q.groupby("qtype")]:
        for mode in MODES:
            m = df[df["mode"] == mode]
            lo, hi = bootstrap_ci(m["recall"].to_numpy(), seed)
            summary.append({
                "subset": group, "mode": mode, "n_questions": len(m),
                f"recall@{args.k}": round(m["recall"].mean(), 4),
                "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                f"all_found@{args.k}": round(m["all_found"].mean(), 4),
            })
    summary = pd.DataFrame(summary)

    out = ROOT / cfg["paths"]["results"]
    out.mkdir(exist_ok=True)
    stem = f"retrieval_recall_{args.dataset}" + (f"_{args.tag}" if args.tag else "")
    summary.to_csv(out / f"{stem}.csv", index=False)
    per_q.to_csv(out / f"{stem}_per_q.csv", index=False)
    print(f"{args.dataset}: {args.n} router_train questions, seed {seed}, k={args.k}, "
          f"corpus {len(retriever.corpus) if hasattr(retriever, 'corpus') else '?'} paragraphs")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
