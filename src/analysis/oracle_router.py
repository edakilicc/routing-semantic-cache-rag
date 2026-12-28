"""Routing headroom from logged runs, without new model calls.

python -m src.analysis.oracle_router logs/pilot_v2.jsonl [--out results/oracle_pilot_v2.csv]

Policies, per question (each question has one logged run per model):
  small_only, strong_only
  oracle_em : small model if its answer is correct (EM = 1), else the strong model
              (PAPER_DRAFT III: "sends a question to the small model exactly when the small
              model is correct according to the logs")
  oracle_f1 : sensitivity variant: the model with the higher F1, ties -> small model
  random_matched: sends the same share of questions to the small model as oracle_em, at
              random (expected value over 2000 draws, seed from config)
Cost and latency of a routed question are those of the chosen model's logged run.
Differences to strong_only use a paired bootstrap (2000 resamples, seed 42).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl

N_BOOT = 2000


def load_pairs(path: str, small: str, strong: str) -> pd.DataFrame:
    recs = {}
    for r in read_jsonl(ROOT / path):
        recs[(r["qid"], r["model"])] = r   # latest record per (qid, model)
    rows = []
    for qid in sorted({q for q, _ in recs}):
        s, b = recs.get((qid, small)), recs.get((qid, strong))
        if s is None or b is None:
            continue
        rows.append({"qid": qid, "qtype": s["qtype"],
                     "em_s": s["scores"]["em"], "f1_s": s["scores"]["f1"],
                     "em_b": b["scores"]["em"], "f1_b": b["scores"]["f1"],
                     "cost_s": s["cost_usd"], "cost_b": b["cost_usd"],
                     "lat_s": s["latency_ms"] / 1000, "lat_b": b["latency_ms"] / 1000})
    return pd.DataFrame(rows)


def choose(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """1 = small model, 0 = strong model."""
    n = len(df)
    return {
        "small_only": np.ones(n, dtype=int),
        "strong_only": np.zeros(n, dtype=int),
        "oracle_em": (df["em_s"].to_numpy() == 1).astype(int),
        "oracle_f1": (df["f1_s"].to_numpy() >= df["f1_b"].to_numpy()).astype(int),
    }


def outcome(df: pd.DataFrame, use_small: np.ndarray) -> pd.DataFrame:
    pick = lambda a, b: np.where(use_small == 1, df[a].to_numpy(), df[b].to_numpy())
    return pd.DataFrame({"em": pick("em_s", "em_b"), "f1": pick("f1_s", "f1_b"),
                         "cost": pick("cost_s", "cost_b"), "lat": pick("lat_s", "lat_b")})


def paired_ci(x: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_config()
    small, strong = cfg["models"]["small"], cfg["models"]["strong"]
    df = load_pairs(args.log, small, strong)
    rng = np.random.default_rng(cfg["seed"])
    pols = choose(df)
    base = outcome(df, pols["strong_only"])
    rows = []
    for name, use in pols.items():
        o = outcome(df, use)
        row = {"policy": name, "n": len(df), "share_small": use.mean(),
               "EM": o.em.mean(), "F1": o.f1.mean(),
               "cost_per_q_usd": o.cost.mean(), "total_cost_usd": o.cost.sum(),
               "cost_vs_strong_pct": 100 * (o.cost.sum() / base.cost.sum() - 1),
               "mean_latency_s": o.lat.mean()}
        for m in ("em", "f1"):
            d = (o[m] - base[m]).to_numpy()
            lo, hi = paired_ci(d, rng)
            row[f"d{m.upper()}_vs_strong"], row[f"d{m.upper()}_lo"], row[f"d{m.upper()}_hi"] = d.mean(), lo, hi
        rows.append(row)
    # random router with the oracle's share: expectation over draws
    share = pols["oracle_em"].mean()
    k = int(round(share * len(df)))
    draws = []
    for _ in range(N_BOOT):
        use = np.zeros(len(df), dtype=int)
        use[rng.choice(len(df), size=k, replace=False)] = 1
        o = outcome(df, use)
        draws.append((o.em.mean(), o.f1.mean(), o.cost.sum(), o.lat.mean()))
    d = np.array(draws)
    rows.append({"policy": "random_matched", "n": len(df), "share_small": k / len(df),
                 "EM": d[:, 0].mean(), "F1": d[:, 1].mean(),
                 "cost_per_q_usd": d[:, 2].mean() / len(df), "total_cost_usd": d[:, 2].mean(),
                 "cost_vs_strong_pct": 100 * (d[:, 2].mean() / base.cost.sum() - 1),
                 "mean_latency_s": d[:, 3].mean(),
                 "dEM_vs_strong": d[:, 0].mean() - base.em.mean(),
                 "dF1_vs_strong": d[:, 1].mean() - base.f1.mean()})
    res = pd.DataFrame(rows)
    # how the two models' correctness overlaps (EM)
    both = int(((df.em_s == 1) & (df.em_b == 1)).sum())
    only_s = int(((df.em_s == 1) & (df.em_b == 0)).sum())
    only_b = int(((df.em_s == 0) & (df.em_b == 1)).sum())
    neither = int(((df.em_s == 0) & (df.em_b == 0)).sum())
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(f"EM contingency (n={len(df)}): both correct {both}, only small {only_s}, "
          f"only strong {only_b}, neither {neither}")
    if args.out:
        res.to_csv(ROOT / args.out, index=False)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
