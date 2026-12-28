"""F1 of the random-router row (appendix Table tab:f1). No API calls, nothing is selected.

evaluate_test.random_router stored only EM for the 1000 random draws. The same draws (same seed, same stream
order, same small-model share as C1 with R1) are repeated here on the logged answers to get F1 as well; the
repeated mean EM must equal the stored one, otherwise the script stops.

    python -m src.analysis.random_f1             # results/p2_test_random_f1.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test import N_RANDOM
from src.evaluate_test_p2 import load_items, pair_spec, stream_order

RES = ROOT / "results"


def main():
    cfg = load_config()
    out = []
    for ds in ("hotpotqa", "musique"):
        for pair in ("20b", "qwen4"):
            stream = stream_order(load_items(ds, cfg, pair_spec(pair, ds, cfg), "test"), cfg["seed"])
            t = pd.read_csv(RES / f"p2_test_{ds}_{pair}_main.csv")
            st = t[(t.config == "random_same_share_as_C1") & (t.router == "R1")].iloc[0]
            n, k = len(stream), int(round(st.share_small * len(stream)))
            gold = np.array([it.has_gold for it in stream])
            v = {(m, c): np.array([getattr(getattr(it, c), m) if it.has_gold else np.nan for it in stream], dtype=float)
                 for m in ("em", "f1") for c in ("small", "strong")}
            rng = np.random.default_rng(cfg["seed"])
            em, f1 = [], []
            for _ in range(N_RANDOM):
                u = np.zeros(n, bool)
                u[rng.choice(n, k, replace=False)] = True
                em.append(np.where(u, v["em", "small"], v["em", "strong"])[gold].mean())
                f1.append(np.where(u, v["f1", "small"], v["f1", "strong"])[gold].mean())
            if n != st.n_items or gold.sum() != st.n_gold or abs(np.mean(em) - st.EM) > 1e-12:
                raise SystemExit(f"STOP: {ds} {pair}: EM {np.mean(em)} != stored {st.EM}")
            for name, c in (("small_only", "small"), ("C0", "strong")):     # stored F1 of the two fixed rows
                if abs(v["f1", c][gold].mean() - t[t.config == name].F1.iloc[0]) > 1e-12:
                    raise SystemExit(f"STOP: {ds} {pair}: F1 of {name} differs from the stored value")
            out.append({"dataset": ds, "pair": pair, "router": "R1", "n_draws": N_RANDOM, "EM": np.mean(em), "F1": np.mean(f1)})
            print(out[-1], "EM equals the stored value", flush=True)
    pd.DataFrame(out).to_csv(RES / "p2_test_random_f1.csv", index=False)


if __name__ == "__main__":
    main()
