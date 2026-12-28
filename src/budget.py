"""Phase 2 spend ledger (PLAN.md 6.0): the real API cost of every Phase 2 log.

  python -m src.budget            # spend so far, per log, and what is left of the cap

Every Phase 2 log is logs/p2_*.jsonl. A record with `cost_usd` is an agent job (its cost is
the sum of its steps at the Groq list price, decision 12); any other record with token
counts is a single LLM call (generation, pre-label, verifier, ...) and is priced here with
src/cost.py. The provider-reported charge (`billed_cost_usd`) is summed separately as a
check. Phase 1 logs are never counted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import ROOT, load_config
from src.cost import call_cost
from src.logging_utils import read_jsonl


def record_cost(r: dict, cfg: dict) -> tuple[float, float]:
    if "cost_usd" in r:
        return float(r["cost_usd"] or 0.0), float(r.get("billed_cost_usd") or 0.0)
    model = r.get("model_requested") or r.get("model")
    if model and r.get("input_tokens") is not None:
        c = call_cost(model, r.get("input_tokens") or 0, r.get("output_tokens") or 0,
                      r.get("reasoning_tokens") or 0, r.get("cached_input_tokens") or 0, cfg)
        return c, float(r.get("billed_cost_usd") or 0.0)
    return 0.0, 0.0


def ledger(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    b = cfg["budget"]
    per = {}
    for path in sorted((ROOT / "logs").glob(b["phase2_log_glob"])):
        c = billed = 0.0
        n = 0
        for r in read_jsonl(path):
            x, y = record_cost(r, cfg)
            c, billed, n = c + x, billed + y, n + 1
        per[path.name] = {"records": n, "cost_usd": c, "billed_usd": billed}
    total = sum(v["cost_usd"] for v in per.values())
    return {"cap_usd": float(b["phase2_usd"]), "spent_usd": total,
            "billed_usd": sum(v["billed_usd"] for v in per.values()),
            "left_usd": float(b["phase2_usd"]) - total, "per_log": per}


def is_phase2(out: Path) -> bool:
    return Path(out).name.startswith("p2_")


def check_room(run_cap: float | None, cfg: dict | None = None) -> dict:
    """Refuse a Phase 2 run without its own cap, or whose cap does not fit in what is left."""
    if run_cap is None:
        raise SystemExit("Phase 2 run without --max-cost-usd (PLAN.md 6.0): refused")
    led = ledger(cfg)
    if led["spent_usd"] + run_cap > led["cap_usd"] + 1e-12:
        raise SystemExit(f"Phase 2 budget: spent {led['spent_usd']:.4f} + this run's cap "
                         f"{run_cap:.4f} > {led['cap_usd']:.2f} USD: refused")
    return led


def main():
    argparse.ArgumentParser().parse_args()
    led = ledger()
    for name, v in led["per_log"].items():
        print(f"{name:45s} {v['records']:6d} records  cost {v['cost_usd']:.4f}  billed {v['billed_usd']:.4f}")
    print(f"Phase 2: spent {led['spent_usd']:.4f} USD (billed {led['billed_usd']:.4f}) of "
          f"{led['cap_usd']:.2f}; left {led['left_usd']:.4f}")


if __name__ == "__main__":
    main()
