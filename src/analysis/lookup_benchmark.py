"""Synthetic benchmark: SemanticCache.lookup time against cache size (local, no API calls).

N in {1,000, 10,000, 100,000} entries of 384-dimensional L2-normalised random vectors (seed 42); for each
N, 20 warm-up lookups and then 200 timed lookups with random normalised queries. The time is
Lookup.lookup_ms of the project's own lookup (similarities, ranking and the threshold scan), which
excludes embedding. tau_c = 0.90 and no entity check: random vectors never reach the threshold, so every
lookup is a full miss (the worst case of the scan). Entries are filled directly instead of through add()
so that building the 100,000-entry cache does not dominate the run; lookup itself is unchanged.

    python -m src.analysis.lookup_benchmark
"""
from __future__ import annotations

import json
import platform

import numpy as np

from src.cache import Entry, SemanticCache
from src.config import ROOT, load_config

D, NS, N_WARM, N_Q = 384, (1_000, 10_000, 100_000), 20, 200


def unit(rng, n):
    x = rng.standard_normal((n, D)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for n in NS:
        c = SemanticCache(0.90, policy="cache_all", entity_check=False)
        emb = unit(rng, n)
        c.entries = [Entry(question="", embedding=emb[i], answer="x", model_used="strong") for i in range(n)]
        c._emb = emb
        qs = unit(rng, N_WARM + N_Q)
        ms = [c.lookup("", q).lookup_ms for q in qs]
        t = np.array(ms[N_WARM:])
        assert not any(c.lookup("", q).hit for q in qs[:5])
        out[str(n)] = {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                       "mean_ms": float(t.mean()), "n_queries": N_Q}
        print(n, out[str(n)], flush=True)
    meta = {"label": "synthetic benchmark (random vectors), lookup only, no embedding",
            "dim": D, "seed": cfg["seed"], "warmup": N_WARM, "tau_c": 0.90, "entity_check": False,
            "numpy": np.__version__, "python": platform.python_version(), "machine": platform.processor(),
            "results": out}
    (ROOT / cfg["paths"]["results"] / "p2_lookup_benchmark.json").write_text(json.dumps(meta, indent=2),
                                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
