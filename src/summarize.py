"""Per-model summary of a run log (latest record per question/model/mode).

  python -m src.summarize logs/pilot.jsonl [--by qtype] [--csv results/pilot_summary.csv]

Reports answer quality, evidence, latency, cost, and the agent's format problems per
model: Groq-rejected calls (per call and per question), recovered calls, estimated
input-token share, forced/missing final answers and API errors.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.cost import call_cost
from src.llm import ERROR_TYPES
from src.logging_utils import read_jsonl

# old Groq-direct logs have only error_code; tool_use_failed is kept as its own bucket
ERROR_TYPE_NAMES = [name for name, _ in ERROR_TYPES] + ["tool_use_failed"]


def latest(records: list[dict]) -> list[dict]:
    by_key = {}
    for r in records:
        by_key[(r["qid"], r["model"], r["retrieval_mode"],
                r.get("output_format", "finish_tool"))] = r
    return list(by_key.values())


def flatten(r: dict) -> dict:
    steps = r["steps"]
    billed = [s for s in steps if s.get("billed_cost_usd") is not None]
    return {
        # cost check: provider-reported cost vs our metric on the SAME (billed) calls
        "billed_usd": sum(s["billed_cost_usd"] for s in billed),
        "computed_on_billed_usd": sum(
            call_cost(r["model"], s["input_tokens"], s["output_tokens"], s["reasoning_tokens"],
                      s.get("cached_input_tokens", 0)) for s in billed),
        "n_billed_calls": len(billed),
        "cached_input_tokens": r.get("cached_input_tokens", 0),
        "provider": r.get("provider") or "groq",
        "qid": r["qid"], "model": r["model"].split("/")[-1], "mode": r["retrieval_mode"],
        "format": r.get("output_format", "finish_tool"),
        "qtype": r.get("qtype"), "split": r.get("split"),
        **r["scores"],
        "latency_s": r["latency_ms"] / 1000, "retry_wait_s": r["retry_wait_ms"] / 1000,
        "cost_usd": r["cost_usd"], "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"], "reasoning_tokens": r["reasoning_tokens"],
        "input_tokens_estimated": r.get("input_tokens_estimated", 0),
        "n_llm_calls": r["n_llm_calls"], "n_searches": r["n_searches"],
        "n_rejected": r.get("n_rejected_calls", 0), "n_recovered": r.get("n_recovered_calls", 0),
        **{f"err_{t}": sum(1 for s in steps if s.get("error_code") and
                           (s.get("error_type") or s.get("error_code")) == t)
           for t in ERROR_TYPE_NAMES},
        "err_other": sum(1 for s in steps if s.get("error_code") and
                         (s.get("error_type") or s.get("error_code")) not in ERROR_TYPE_NAMES),
        "n_unrecoverable": sum(1 for s in steps if s.get("unrecoverable")),
        "finish_only_used": int(any(s["tools_offered"] == ["finish"]
                                    or s.get("tool_choice") == "none" for s in steps)),
        "no_answer": int(r["answer"] is None),
        "llm_error": int(str(r.get("error") or "").startswith("llm_error")),
        "repeated_query": sum(1 for s in steps if s.get("error") == "repeated_query"),
    }


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        calls = g["n_llm_calls"].sum()
        return pd.Series({
            "n_questions": len(g),
            "EM": g["em"].mean(), "F1": g["f1"].mean(),
            "sp_recall": g["sp_recall"].mean(), "sp_precision": g["sp_precision"].mean(),
            "mean_latency_s": g["latency_s"].mean(),
            "p95_latency_s": float(np.percentile(g["latency_s"], 95)),
            "mean_cost_usd": g["cost_usd"].mean(), "total_cost_usd": g["cost_usd"].sum(),
            "cached_input_share": (g["cached_input_tokens"].sum() / g["input_tokens"].sum()
                                   if g["input_tokens"].sum() else 0.0),
            "billed_calls": int(g["n_billed_calls"].sum()),
            "billed_total_usd": g["billed_usd"].sum(),
            "computed_on_billed_usd": g["computed_on_billed_usd"].sum(),
            "billed_vs_computed_pct": ((g["billed_usd"].sum() - g["computed_on_billed_usd"].sum())
                                       / g["computed_on_billed_usd"].sum() * 100
                                       if g["computed_on_billed_usd"].sum() else float("nan")),
            "mean_llm_calls": g["n_llm_calls"].mean(), "mean_searches": g["n_searches"].mean(),
            "rejected_per_call": g["n_rejected"].sum() / calls if calls else 0.0,
            "q_with_rejected": (g["n_rejected"] > 0).mean(),
            **{f"err_{t}": int(g[f"err_{t}"].sum()) for t in ERROR_TYPE_NAMES},
            "err_other": int(g["err_other"].sum()),
            "recovered": int(g["n_recovered"].sum()),
            "unrecoverable": int(g["n_unrecoverable"].sum()),
            "est_input_token_share": (g["input_tokens_estimated"].sum() / g["input_tokens"].sum()
                                      if g["input_tokens"].sum() else 0.0),
            "q_finish_only_used": g["finish_only_used"].mean(),
            "no_answer": int(g["no_answer"].sum()), "llm_errors": int(g["llm_error"].sum()),
            "retry_wait_s_total": g["retry_wait_s"].sum(),
        })
    return df.groupby(by).apply(agg, include_groups=False).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--by", nargs="*", default=[], help="extra grouping, e.g. qtype split")
    ap.add_argument("--csv")
    args = ap.parse_args()
    df = pd.DataFrame([flatten(r) for r in latest(read_jsonl(args.log))])
    out = summarize(df, ["provider", "model", "mode", "format", *args.by])
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.round(4).T.to_string(header=False))
    if args.csv:
        out.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
