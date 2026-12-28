"""POST-HOC, EXPLORATORY cache analyses on the val streams (PLAN.md decision 26).
The main configurations and their locked thresholds (decisions 24-25) are not changed.

  python -m src.analysis.explore_cache ordinal  hotpotqa    # (a) ordinal check, no API
  python -m src.analysis.explore_cache estimate hotpotqa    # (b) verifier cost estimate
  python -m src.analysis.explore_cache verify   hotpotqa --max-cost-usd 0.05   # (b) API
  python -m src.analysis.explore_cache verifier hotpotqa    # (b) replay with the verifier

(a) The ordinal check (src/cache.py, off by default) is added to the C2-C4 grids and the
    decision-25 rule (with its addendum) is applied again, on val only.
(b) Verifier: on a cache hit candidate, gpt-oss-20b is asked whether the two questions need
    the same answer (YES/NO; anything else = NO). Verdicts are computed once for every
    (earlier, later) pair of the val stream with cosine >= 0.80 (the lowest tau_c), logged,
    and replayed: a NO rejects the candidate and the next one is tried. The verifier call's
    logged cost and latency are added to the query that triggered it.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.logging_utils import append_jsonl, read_jsonl
from src.replay import (EM_TOL, TAU_C_GRID, Setting, load_items, prepare, quantile_grid,
                        select, simulate, stream_order, summarise, wilson)

VERIFIER_SYSTEM = (
    "You check a question-answering cache. Decide whether the two questions ask for the same "
    "information, so that the correct answer to Question A is also the correct answer to "
    "Question B. Any change of entity, number, date, ordinal or relation means NO. "
    "Reply with exactly one word: YES or NO."
)
VERIFIER_USER = "Question A: {a}\nQuestion B: {b}"
VERIFIER_PROMPT_VERSION = hashlib.sha1(
    (VERIFIER_SYSTEM + VERIFIER_USER).encode()).hexdigest()[:10]
MIN_COS = TAU_C_GRID[0]


def verdicts_path(ds):
    return ROOT / "data" / "cache_eval" / f"verifier_{ds}_val.jsonl"


def parse_verdict(text: str | None) -> bool:
    t = (text or "").strip().upper()
    return t.startswith("YES")


def stream_and_pairs(ds, cfg, with_router=True):
    stream = stream_order(load_items(ds, "val", cfg), cfg["seed"])
    if with_router:
        prepare(stream, ds, cfg)
    else:
        from src.retrieval import embed
        E = embed([it.text for it in stream])
        for it, e in zip(stream, E):
            it.emb = e
    E = np.stack([it.emb for it in stream])
    S = E @ E.T
    pairs = [(stream[i].id, stream[j].id, float(S[i, j]))
             for j in range(len(stream)) for i in range(j) if S[i, j] >= MIN_COS]
    return stream, pairs


# ---------------------------------------------------------------- (a) ordinal check
def cache_settings(R, entity_vals, ordinal):
    return {
        "C2": [Setting("C2", tau_c=t, entity=e, ordinal=ordinal)
               for t in TAU_C_GRID for e in entity_vals],
        "C3": [Setting("C3", tau_r=r, tau_c=t, entity=e, ordinal=ordinal)
               for r in R for t in TAU_C_GRID for e in entity_vals],
        "C4": [Setting("C4", tau_r=r, tau_adm=a, tau_c=t, entity=e, ordinal=ordinal)
               for r in R for a in R if a >= r for t in TAU_C_GRID for e in entity_vals]}


def select_25(g, em_c0):
    try:
        return select(g, em_c0, max_false_hits=0), "zero"
    except ValueError:
        within = g[g.EM >= em_c0 - EM_TOL - 1e-12]
        return select(g, em_c0, max_false_hits=int(within.n_false_hits.min())), "min"


def grid(stream, settings):
    return pd.DataFrame([{**s.as_dict(), **summarise(simulate(stream, s))} for s in settings])


def report_rows(chosen: dict) -> pd.DataFrame:
    out = []
    for k, (r, how) in chosen.items():
        out.append({"setting": k, "rule": how, "EM": r.EM, "cost_per_q": r.cost_per_q,
                    "p95_lat_s": r.p95_lat_s, "hit_rate": r.hit_rate,
                    "false_hits": f"{int(r.n_false_hits)}/{int(r.n_hits)}",
                    "false_hit_ci95": wilson(int(r.n_false_hits), int(r.n_hits)),
                    "edit_false_hits": f"{int(r.edit_false_hits)}/{int(r.n_edits)}",
                    "edit_false_hit_ci95": wilson(int(r.edit_false_hits), int(r.n_edits)),
                    "propagated_errors": int(r.propagated_errors),
                    "tau_r": r.tau_r, "tau_c": r.tau_c, "entity_check": r.entity_check,
                    "tau_adm": r.tau_adm})
    return pd.DataFrame(out)


def run_ordinal(ds, cfg):
    stream, _ = stream_and_pairs(ds, cfg)
    em_c0 = summarise(simulate(stream, Setting("C0")))["EM"]
    origs = np.array([it.p_hat for it in stream if it.kind == "original"])
    R = quantile_grid(origs, [cfg["routing"][ds]["tau_r_c1"]])
    chosen = {}
    for label, ordinal in (("main (no ordinal check)", False), ("ordinal check", True)):
        for k, ss in cache_settings(R, (False, True), ordinal).items():
            chosen[f"{k} | {label}"] = select_25(grid(stream, ss), em_c0)
    rep = report_rows(chosen)
    out = ROOT / "results" / f"explore_ordinal_{ds}_val.csv"
    rep.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"EM(C0) = {em_c0:.3f}\n", rep.drop(columns=["false_hit_ci95", "edit_false_hit_ci95"]))
    print("->", out)


# ---------------------------------------------------------------- (b) verifier
def estimate(ds, cfg):
    from src.tokens import ENCODING
    import tiktoken
    enc = tiktoken.get_encoding(ENCODING)
    stream, pairs = stream_and_pairs(ds, cfg, with_router=False)
    text = {it.id: it.text for it in stream}
    n_in = [len(enc.encode(VERIFIER_SYSTEM)) + len(enc.encode(VERIFIER_USER.format(
        a=text[a], b=text[b]))) + 20 for a, b, _ in pairs]          # +20: chat format overhead
    p = cfg["prices"]["groq"][cfg["models"]["small"]]
    pre = [r for r in read_jsonl(ROOT / "logs" / "cache_eval_prelabel.jsonl")]
    out_mean = float(np.mean([r["output_tokens"] for r in pre]))
    out_p95 = float(np.percentile([r["output_tokens"] for r in pre], 95))
    lat = float(np.mean([r["latency_ms"] for r in pre]))
    cost = sum(n * p["input"] for n in n_in) / 1e6 + len(pairs) * out_mean * p["output"] / 1e6
    cost_hi = sum(n * p["input"] for n in n_in) / 1e6 + len(pairs) * out_p95 * p["output"] / 1e6
    print(json.dumps({"dataset": ds, "pairs_cos_ge_0.80": len(pairs),
                      "mean_input_tokens": float(np.mean(n_in)),
                      "output_tokens_assumed_mean_p95": [out_mean, out_p95],
                      "cost_usd_mean_out": cost, "cost_usd_p95_out": cost_hi,
                      "latency_ms_per_call_assumed": lat,
                      "prompt_version": VERIFIER_PROMPT_VERSION}, indent=1))


def verify(ds, cfg, max_cost):
    from src.cost import call_cost
    from src.llm import LLMClient
    small = cfg["models"]["small"]
    stream, pairs = stream_and_pairs(ds, cfg, with_router=False)
    text = {it.id: it.text for it in stream}
    path = verdicts_path(ds)
    done = {(r["a"], r["b"]) for r in read_jsonl(path)} if path.exists() else set()
    client = LLMClient(cfg)
    spent, n = 0.0, 0
    for a, b, cos in pairs:
        if (a, b) in done:
            continue
        if spent >= max_cost:
            print(f"STOP: spent {spent:.4f} USD >= {max_cost}")
            break
        msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                {"role": "user", "content": VERIFIER_USER.format(a=text[a], b=text[b])}]
        r = client.chat(small, msgs, log_path=ROOT / "logs" / f"cache_verifier_{ds}.jsonl",
                        log_extra={"task": "cache_verifier", "a": a, "b": b,
                                   "prompt_version": VERIFIER_PROMPT_VERSION})
        c = call_cost(small, r.input_tokens, r.output_tokens, r.reasoning_tokens,
                      r.cached_input_tokens or 0, cfg)
        spent += c
        append_jsonl(path, {"a": a, "b": b, "cos": cos, "same": parse_verdict(r.content),
                            "raw": r.content, "error_code": r.error_code, "cost_usd": c,
                            "latency_ms": r.latency_ms, "model": small,
                            "prompt_version": VERIFIER_PROMPT_VERSION})
        n += 1
    print(f"verified {n} pairs now, spend {spent:.4f} USD; total {len(done) + n}/{len(pairs)}")


def run_verifier(ds, cfg):
    """Replay C2-C4 with the verifier on hit candidates; decision-25 rule (+ addendum)."""
    v = {(r["a"], r["b"]): r for r in read_jsonl(verdicts_path(ds))}
    stream, pairs = stream_and_pairs(ds, cfg)
    missing = [p for p in pairs if (p[0], p[1]) not in v]
    if missing:
        raise SystemExit(f"{len(missing)} pairs without a verdict; run `verify` first")

    def verifier(entry, query_id):
        r = v[(entry.item_id, query_id)]
        return r["same"], r["cost_usd"], r["latency_ms"]

    em_c0 = summarise(simulate(stream, Setting("C0")))["EM"]
    origs = np.array([it.p_hat for it in stream if it.kind == "original"])
    R = quantile_grid(origs, [cfg["routing"][ds]["tau_r_c1"]])
    chosen = {}
    for label, ver in (("main (no verifier)", None), ("verifier", verifier)):
        for k, ss in cache_settings(R, (False, True), False).items():
            g = pd.DataFrame([{**st.as_dict(), **summarise(simulate(stream, st, verifier=ver))}
                              for st in ss])
            chosen[f"{k} | {label}"] = select_25(g, em_c0)
    rep = report_rows(chosen)
    vv = pd.DataFrame(v.values())
    s_ = {"pairs": len(vv), "said_same": int(vv.same.sum()),
          "cost_usd": float(vv.cost_usd.sum()), "latency_ms_mean": float(vv.latency_ms.mean()),
          "unparsable_or_error": int((~vv.raw.fillna("").str.strip().str.upper()
                                      .str.match(r"^(YES|NO)")).sum())}
    out = ROOT / "results" / f"explore_verifier_{ds}_val.csv"
    rep.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"EM(C0) = {em_c0:.3f}; verifier calls: {s_}\n",
              rep.drop(columns=["false_hit_ci95", "edit_false_hit_ci95"]))
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ordinal", "estimate", "verify", "verifier"])
    ap.add_argument("dataset")
    ap.add_argument("--max-cost-usd", type=float, default=0.05)
    args = ap.parse_args()
    cfg = load_config()
    if args.what == "ordinal":
        run_ordinal(args.dataset, cfg)
    elif args.what == "estimate":
        estimate(args.dataset, cfg)
    elif args.what == "verify":
        verify(args.dataset, cfg, args.max_cost_usd)
    else:
        run_verifier(args.dataset, cfg)


if __name__ == "__main__":
    main()
