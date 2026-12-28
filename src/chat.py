"""Interactive terminal chat with the ReAct agent.

  python -m src.chat                         # gpt-oss-120b, hybrid retrieval
  python -m src.chat --model small           # gpt-oss-20b (or a full model name)
  python -m src.chat --mode dense            # bm25 | dense | hybrid
  python -m src.chat -q "Who ...?"           # one question, then exit

Shows the searches, retrieved paragraphs, final answer and supporting paragraphs.
Every run is logged to logs/chat.jsonl (not used in any experiment).
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from src.agent import ReActAgent
from src.config import ROOT, load_config
from src.llm import GroqClient
from src.retrieval import HybridRetriever


def show(out: dict, retriever: HybridRetriever) -> None:
    by_id = {p.doc_id: p for p in retriever.corpus}
    for s in out["steps"]:
        if s.get("thought"):
            print(textwrap.fill(f"  Thought: {s['thought']}", 100, subsequent_indent="    "))
        if s["type"] == "search" and "retrieved_ids" in s:
            print(f"  Search {s['step']}: {s['query']!r}")
            for d, sc in zip(s["retrieved_ids"], s["scores"]):
                print(f"     - [{d}] {by_id[d].title}  (score {sc:.4f})")
        elif s.get("error"):
            print(f"  ! step {s['step']}: {s['error']}")
        if s.get("recovered_from"):
            print(f"  (step {s['step']}: {s['tool_calls'][0]['name']} call recovered from "
                  f"Groq error {s['recovered_from']})")
    print(f"\nAnswer: {out['answer']}")
    if out["supporting_doc_ids"]:
        print("Supporting paragraphs:")
        for d in out["supporting_doc_ids"]:
            p = by_id[d]
            print(textwrap.fill(f"  [{d}] {p.title}: {p.text}", 100,
                                subsequent_indent="      ", max_lines=4))
    dropped = set(out["supporting_doc_ids_raw"]) - set(out["supporting_doc_ids"])
    if dropped:
        print(f"  (ignored ids never retrieved: {', '.join(sorted(dropped))})")
    if out["error"]:
        print(f"Error: {out['error']}")
    wait = out["retry_wait_ms"] / 1000
    wait_txt = f" (+{wait:.1f} s rate-limit wait)" if wait else ""
    print(f"[{out['model']} | {out['n_searches']} searches, {out['n_llm_calls']} LLM calls | "
          f"tokens in/out {out['input_tokens']}/{out['output_tokens']} "
          f"(reasoning {out['reasoning_tokens']}) | latency {out['latency_ms'] / 1000:.2f} s"
          f"{wait_txt} | ${out['cost_usd']:.5f}]")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="strong",
                    help="small | strong | full model name (default: strong = gpt-oss-120b)")
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("-q", "--question", help="ask one question and exit")
    args = ap.parse_args()
    model = cfg["models"].get(args.model, args.model)

    print(f"Loading retriever ({args.dataset}, {args.mode}) ...")
    retriever = HybridRetriever.for_dataset(args.dataset)
    agent = ReActAgent(GroqClient(cfg), retriever, cfg, retrieval_mode=args.mode)
    log_path = ROOT / cfg["paths"]["logs"] / "chat.jsonl"
    print(f"Model: {model}. Empty line or 'exit' to quit.\n")

    while True:
        q = args.question or input("Question> ").strip()
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        out = agent.run(q, model=model, log_path=log_path, log_extra={"source": "chat"})
        show(out, retriever)
        print()
        if args.question:
            break


if __name__ == "__main__":
    main()
