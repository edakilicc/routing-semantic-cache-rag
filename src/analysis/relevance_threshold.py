"""Step 2.2: is an absolute similarity threshold a useful trigger for query reformulation?

Uses ONLY router_train questions. For each question (as the query) we record the max
MiniLM cosine (dense_sim) among the hybrid top-k and whether any gold supporting
paragraph was retrieved. If max_sim does not separate the two cases, a score threshold
cannot tell the agent that its search failed.

Result (15.12.2026, 120 questions): mean max_sim 0.653 when a gold paragraph was found
vs 0.637 when not (n=5). Up to a threshold of 0.55 every flagged search had in fact
found a gold paragraph and none of the 5 misses was flagged; at 0.65, 93% of flagged
searches had found one. Decision: no score-threshold trigger; reformulation is left to
the model (prompt instruction) and measured from the logs.

  python -m src.analysis.relevance_threshold      -> results/relevance_threshold.csv
"""
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data import load_dataset
from src.retrieval import HybridRetriever


def main() -> None:
    cfg = load_config()
    k = cfg["agent"]["k"]
    qs, _ = load_dataset("hotpotqa")
    train = sorted((q for q in qs if q.split == "router_train"), key=lambda q: q.qid)
    r = HybridRetriever.for_dataset("hotpotqa")

    rows = []
    for q in train:
        res = r.search(q.question, k=k, mode="hybrid")
        rows.append({
            "qid": q.qid, "max_sim": max(x["dense_sim"] for x in res),
            "gold_found": int(bool({x["doc_id"] for x in res} & set(q.supporting_doc_ids))),
        })
    df = pd.DataFrame(rows)
    out = []
    for t in np.round(np.arange(0.40, 0.71, 0.05), 2):
        low = df[df["max_sim"] < t]
        out.append({
            "threshold": t, "share_flagged": round(len(low) / len(df), 3),
            "flagged_but_gold_found": round(low["gold_found"].mean(), 3) if len(low) else None,
            "missed_searches_flagged": round(
                (df[df.gold_found == 0]["max_sim"] < t).mean(), 3),
        })
    out = pd.DataFrame(out)
    out.to_csv(ROOT / cfg["paths"]["results"] / "relevance_threshold.csv", index=False)
    print(df.groupby("gold_found")["max_sim"].describe().round(3).to_string())
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
