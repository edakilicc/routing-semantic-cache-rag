"""Step 2.4 pilot and 2.4b retriever-check report.

python -m src.analysis.pilot_report [--pilot logs/pilot.jsonl] [--retriever logs/retriever_check.jsonl]

Writes results/pilot_report.json plus a few CSVs. All numbers come from the logs.
Bootstrap: percentile, 2000 resamples, seed from config (42). Paired bootstrap for
model and retriever differences (same questions in both arms).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl

N_BOOT = 2000


def latest(path):
    recs = {}
    for r in read_jsonl(ROOT / path):
        recs[(r["qid"], r["model"], r.get("retrieval_mode"), r.get("output_format"))] = r
    return list(recs.values())


def boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def short(model):
    return model.split("/")[-1]


def rejected_steps(r):
    return [s for s in r["steps"] if s.get("error_code")]


def model_quality(recs, rng):
    out = {}
    for m in sorted({r["model"] for r in recs}):
        rs = [r for r in recs if r["model"] == m]
        out[short(m)] = {
            "n": len(rs),
            "EM": boot_ci([r["scores"]["em"] for r in rs], rng),
            "F1": boot_ci([r["scores"]["f1"] for r in rs], rng),
            "sp_recall": boot_ci([r["scores"]["sp_recall"] for r in rs], rng),
        }
    return out


def paired_diff(recs, key_a, key_b, field, group_key, rng):
    """Mean of (a - b) over questions present in both arms, with paired bootstrap CI."""
    a = {r["qid"]: r for r in recs if group_key(r) == key_a}
    b = {r["qid"]: r for r in recs if group_key(r) == key_b}
    common = sorted(set(a) & set(b))
    d = [a[q]["scores"][field] - b[q]["scores"][field] for q in common]
    return {"n_pairs": len(common), "mean_CI": boot_ci(d, rng),
            "a_better": sum(x > 0 for x in d), "b_better": sum(x < 0 for x in d),
            "tie": sum(x == 0 for x in d)}


def by_qtype(recs, rng):
    rows = []
    for (m, t), rs in sorted(_group(recs, lambda r: (short(r["model"]), r["qtype"])).items()):
        em, f1 = boot_ci([r["scores"]["em"] for r in rs], rng), boot_ci([r["scores"]["f1"] for r in rs], rng)
        rows.append({"model": m, "qtype": t, "n": len(rs), "EM": em[0], "EM_lo": em[1], "EM_hi": em[2],
                     "F1": f1[0], "F1_lo": f1[1], "F1_hi": f1[2]})
    return rows


def _group(recs, key):
    g = defaultdict(list)
    for r in recs:
        g[key(r)].append(r)
    return g


def rejection_effect(recs):
    """Per model: rejection rate, error types, and answer quality with vs without rejections.

    'Same questions on the other model' separates question difficulty from the rejection
    itself: if the other model also does badly on those questions, they are simply hard.
    """
    out = {}
    by_q = _group(recs, lambda r: r["qid"])
    for m in sorted({r["model"] for r in recs}):
        rs = [r for r in recs if r["model"] == m]
        calls = sum(r["n_llm_calls"] for r in rs)
        rej = sum(r["n_rejected_calls"] for r in rs)
        types = Counter(s.get("error_type") or s.get("error_code") for r in rs for s in rejected_steps(r))
        with_rej = [r for r in rs if r["n_rejected_calls"] > 0]
        without = [r for r in rs if r["n_rejected_calls"] == 0]

        def stats(group):
            if not group:
                return None
            other = [o for r in group for o in by_q[r["qid"]] if o["model"] != m]
            return {"n": len(group),
                    "EM": float(np.mean([r["scores"]["em"] for r in group])),
                    "F1": float(np.mean([r["scores"]["f1"] for r in group])),
                    "mean_searches": float(np.mean([r["n_searches"] for r in group])),
                    "mean_llm_calls": float(np.mean([r["n_llm_calls"] for r in group])),
                    "no_answer": sum(not (r.get("answer") or "").strip() for r in group),
                    "other_model_F1_same_q": float(np.mean([o["scores"]["f1"] for o in other])) if other else None}

        by_count = {}
        for k, g in sorted(_group(rs, lambda r: r["n_rejected_calls"]).items()):
            by_count[str(k)] = {"n": len(g), "F1": float(np.mean([r["scores"]["f1"] for r in g])),
                                "no_answer": sum(not (r.get("answer") or "").strip() for r in g)}
        # Was the rejected call the would-be final answer? (next accepted call answers)
        after = Counter()
        for r in rs:
            st = r["steps"]
            for i, s in enumerate(st):
                if s.get("error_code"):
                    nxt = next((t for t in st[i + 1:] if not t.get("error_code")), None)
                    after["none (question ended)" if nxt is None else nxt.get("type", "?")] += 1
        out[short(m)] = {
            "n_questions": len(rs), "llm_calls": calls, "rejected_calls": rej,
            "rejected_per_call": rej / calls if calls else None,
            "q_with_rejection": len(with_rej), "error_types": dict(types),
            "next_accepted_step_after_rejection": dict(after),
            "with_rejection": stats(with_rej), "without_rejection": stats(without),
            "by_n_rejections": by_count,
            "estimated_input_token_share": (
                sum(s.get("input_tokens", 0) for r in rs for s in r["steps"] if s.get("input_tokens_estimated"))
                / max(1, sum(s.get("input_tokens", 0) for r in rs for s in r["steps"]))),
        }
    return out


def cost_projection(recs, n_full=300):
    out = {}
    for m in sorted({r["model"] for r in recs}):
        rs = [r for r in recs if r["model"] == m]
        c = float(np.mean([r["cost_usd"] for r in rs]))
        out[short(m)] = {"mean_cost_per_q_usd": c, f"projected_{n_full}q_usd": c * n_full,
                         "mean_latency_s": float(np.mean([r["latency_ms"] for r in rs])) / 1000}
    out[f"projected_{n_full}q_both_models_usd"] = sum(v[f"projected_{n_full}q_usd"] for v in out.values())
    return out


def retriever_check(recs, rng):
    modes = sorted({r["retrieval_mode"] for r in recs})
    res = {"per_model_mode": {}}
    for (m, mode), rs in sorted(_group(recs, lambda r: (short(r["model"]), r["retrieval_mode"])).items()):
        res["per_model_mode"][f"{m}/{mode}"] = {
            "n": len(rs), "F1": boot_ci([r["scores"]["f1"] for r in rs], rng),
            "sp_recall": boot_ci([r["scores"]["sp_recall"] for r in rs], rng)}
    if {"dense", "hybrid"} <= set(modes):
        key = lambda r: r["retrieval_mode"]
        # pair on (qid, model): rekey so paired_diff matches both models' rows
        rk = [dict(r, qid=f'{r["qid"]}|{r["model"]}') for r in recs]
        res["pooled_dense_minus_hybrid"] = {
            f: paired_diff(rk, "dense", "hybrid", f, key, rng) for f in ("f1", "sp_recall")}
        for m in sorted({short(r["model"]) for r in recs}):
            sub = [r for r in recs if short(r["model"]) == m]
            res[f"{m}_dense_minus_hybrid"] = {
                f: paired_diff(sub, "dense", "hybrid", f, key, rng) for f in ("f1", "sp_recall")}
        d = res["pooled_dense_minus_hybrid"]
        switch = d["f1"]["mean_CI"][0] >= 0.10 and d["sp_recall"]["mean_CI"][0] >= 0.10
        res["decision_rule"] = "dense if pooled dense - hybrid >= 10 points on BOTH sp_recall and F1"
        res["decision"] = "dense" if switch else "hybrid"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="logs/pilot.jsonl")
    ap.add_argument("--retriever", default="logs/retriever_check.jsonl")
    args = ap.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])

    pilot = latest(args.pilot)
    models = sorted({r["model"] for r in pilot})
    report = {
        "pilot_log": args.pilot,
        "formats": sorted({r["output_format"] for r in pilot}),
        "modes": sorted({r["retrieval_mode"] for r in pilot}),
        "quality": model_quality(pilot, rng),
        "strong_minus_small": {
            f: paired_diff(pilot, models[0], models[1], f, lambda r: r["model"], rng)
            for f in ("em", "f1", "sp_recall")} if len(models) == 2 else None,
        "by_qtype": by_qtype(pilot, rng),
        "rejections": rejection_effect(pilot),
        "cost": cost_projection(pilot),
    }
    # models sorted: openai/gpt-oss-120b < openai/gpt-oss-20b, so a=120b, b=20b
    report["strong_minus_small_note"] = f"a={short(models[0])}, b={short(models[-1])}"
    if (ROOT / args.retriever).exists():
        report["retriever_check"] = retriever_check(latest(args.retriever), rng)

    res = ROOT / cfg["paths"]["results"]
    (res / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["by_qtype"]).to_csv(res / "pilot_by_qtype.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
