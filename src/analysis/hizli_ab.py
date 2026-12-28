"""PLAN_HIZLI sections A (why is Qwen4 slow) and B (deadline fallback with the logged runs). No API calls.

    python -m src.analysis.hizli_ab <work dir with racax_stream_*.pkl>
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import hizli_lib as Z, racax_lib as X
from src.analysis.posthoc_p2 import load_verifier
from src.config import ROOT


def call_stats(jobs):
    """jobs: agent records. Per-question and per-call token and time statistics."""
    J = pd.DataFrame([{k: r.get(k) or 0 for k in ("n_llm_calls", "output_tokens", "reasoning_tokens")} for r in jobs])
    C = pd.DataFrame([(s["output_tokens"], s["llm_latency_ms"] / 1000) for r in jobs for s in r["steps"]
                      if s.get("output_tokens") and s.get("llm_latency_ms")], columns=["tok", "s"])
    v = C.tok / C.s
    b, a = np.polyfit(C.tok, C.s, 1)
    few = C[C.tok <= 100].s
    q95 = lambda x: float(np.percentile(x, 95))
    return {"n_questions": len(J), "calls_mean": J.n_llm_calls.mean(), "calls_p95": q95(J.n_llm_calls),
            "out_mean": J.output_tokens.mean(), "out_p95": q95(J.output_tokens), "reas_mean": J.reasoning_tokens.mean(),
            "reas_p95": q95(J.reasoning_tokens), "tok_s_median": v.median(), "tok_s_p5": float(np.percentile(v, 5)),
            "slope_s_per_100tok": 100 * b, "intercept_s": a, "r2": float(np.corrcoef(C.tok, C.s)[0, 1] ** 2),
            "few_n": len(few), "few_median_s": few.median() if len(few) else np.nan, "few_p95_s": q95(few) if len(few) else np.nan,
            "few_over5_pct": 100 * (few > 5).mean() if len(few) else np.nan}


def part_a(ds, stream):
    ids, recs = {i.id for i in stream}, {}
    for n in ("p2_main", "p2_cache_eval", "p2_e1full_qwen4_main", "p2_e1full_qwen4_cache_eval"):
        for r in X.read_val_jsonl(ROOT / "logs" / f"{n}_{ds}_p2.jsonl"):
            if "cost_usd" in r and r["split"] == "val" and r["qid"] in ids:
                recs[(r["model"], r["qid"])] = r
    out = []
    for name, m in (("M", "qwen/qwen4-35b-a3b"), ("S", "openai/gpt-oss-20b"), ("L", "openai/gpt-oss-120b")):
        jobs = [r for (k, _), r in recs.items() if k == m]
        up = sorted({s.get("upstream") for r in jobs for s in r["steps"] if s.get("upstream")})
        eff = sorted({r["settings"].get("reasoning_effort", "varsayılan") for r in jobs})
        lat = np.array([i.runs[name].lat_s for i in stream])
        out.append({"dataset": ds, "model": name, "provider": "+".join(up), "reasoning": "+".join(eff), **call_stats(jobs),
                    "lat_mean": lat.mean(), "lat_p95": np.percentile(lat, 95), **{f"done_{t}s": 100 * (lat <= t).mean() for t in (1, 2, 3, 4, 6, 10)}})
    return out


def run(a):
    ds, work = a
    z = X.load_stream(ds, work)
    st, tau = z["stream"], z["tau_r"]
    ver, info = load_verifier(ds, "val")
    old = {"C0": X.B_CFGS[0], "router": X.B_CFGS[1], "LC": X.B_CFGS[2], "strong-only": X.B_CFGS[3]}
    rows = {k: X.simulate(st, c, tau, ver, "exact") for k, c in old.items()}
    rows |= {c.name: Z.simulate(st, c, ver) for c in [Z.FCfg("M", cache=False), Z.FCfg("M + cache"), *Z.grid("M")]}
    b7 = X.simulate(st, next(c for c in X.B_CFGS if c.name == "B7"), tau, ver, "exact")
    assert (b7.em.fillna(-1) == rows["M + cache"].em.fillna(-1)).all() and np.allclose(b7.cost, rows["M + cache"].cost)
    assert info["missing_lookups"] == 0
    c0 = rows["C0"].cost.mean()
    return ds, part_a(ds, st), rows, pd.DataFrame({k: Z.metrics(r, c0) for k, r in rows.items()}).T.astype(float)


def main():
    work = Path(sys.argv[1])
    with ProcessPoolExecutor(2) as ex:
        R = list(ex.map(run, [(d, work) for d in X.DATASETS]))
    A = pd.DataFrame([x for r in R for x in r[1]])
    A.to_csv(X.RES / "hizli_a.csv", index=False)
    T = pd.concat([r[3].assign(dataset=r[0]).rename_axis("system").reset_index() for r in R])
    T.to_csv(X.RES / "hizli_b_val.csv", index=False)
    pd.set_option("display.width", 250)
    print(A.set_index(["dataset", "model"]).T.to_string())
    s = ["dataset", "system", "EM", "cost_pct_C0", "mean_lat_s", "p95_lat_s", "hit_rate", "wrong_hits", "wrong_rate", "edit_false_hits",
         "harm_hits", "help_hits", "fallback_started", "served_by_M"]
    print(T[s].round(3).to_string())


if __name__ == "__main__":
    main()
