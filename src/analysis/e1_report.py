"""E1 pilot report: measures, gates and the pre-registered weighted score (PLAN.md 6.3), plus
the re-computed cost of repeating items 1-3 with each candidate (PLAN.md 6.4). API-free.

  python -m src.analysis.e1_report

Pilot questions are Phase 1 router_train (independent of every val/test set). Candidate runs:
logs/p2_pilot_e1_<short>.jsonl. 120b (and 20b as a reference) are reused from logs/main_<ds>.jsonl.
The selection rule below is the one written before the pilot; it is not changed here.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl

WEIGHTS = {"K1": 0.25, "K2": 0.25, "K3": 0.10, "K4": 0.15, "K5": 0.10, "K6": 0.15}
HIGHER_BETTER = {"K1": True, "K2": True, "K3": True, "K4": False, "K5": False, "K6": True}
TIE_GAP = 0.05
N_BOOT = 2000
CEIL = 1.25          # ceiling = estimate x 1.25 (PLAN.md 6.4)


def latest(path, qids, model=None):
    out = {}
    for r in read_jsonl(path):
        if "cost_usd" in r and r["qid"] in qids and (model is None or r["model"] == model):
            out[r["qid"]] = r
    return out


def job_stats(r, provider_name, timeout_ms):
    steps = r["steps"]
    ups = [s.get("upstream") for s in steps if s.get("upstream")]
    valid_search = any(s.get("type") == "search" and s.get("retrieved_ids") for s in steps)
    err = str(r.get("error") or "")
    answered = bool((r.get("answer") or "").strip())
    return {
        "em": float(r["scores"]["em"]), "f1": float(r["scores"]["f1"]), "cost": float(r["cost_usd"]),
        "lat": r["latency_ms"] / 1000 if all((s.get("llm_latency_ms") or 0) <= timeout_ms for s in steps) else np.nan,
        "calls": r["n_llm_calls"], "rejected": r["n_rejected_calls"],
        "llm_error": err.startswith("llm_error"), "no_answer": not answered,
        "tool_success": valid_search and answered and not err.startswith("llm_error"),
        "upstream_calls": len(ups),
        "upstream_ok": sum(u == provider_name for u in ups) if provider_name else len(ups),
        "upstream_unknown": sum(1 for s in steps if not s.get("upstream")),
        "wall_s": (r.get("wall_ms") or 0) / 1000,
    }


def boot(fn, n, seed):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def measures(cand, strong, seed):
    """cand / strong: aligned lists of job_stats dicts over the same questions."""
    c = {k: np.array([x[k] for x in cand], dtype=float) for k in cand[0]}
    b = {k: np.array([x[k] for x in strong], dtype=float) for k in strong[0]}
    n = len(cand)

    def m(i):
        em_c, em_b, cost_c, cost_b = c["em"][i], b["em"][i], c["cost"][i], b["cost"][i]
        use_c = em_c == 1
        oracle_cost = np.where(use_c, cost_c, cost_b).sum()
        return {"EM": em_c.mean(), "F1": c["f1"][i].mean(), "S": ((em_b == 1) & (em_c == 0)).mean(),
                "A": ((em_c == 1) & (em_b == 0)).mean(), "oracle_EM": np.maximum(em_c, em_b).mean(),
                "oracle_cost_per_job": oracle_cost / len(i), "oracle_saving": 1 - oracle_cost / cost_b.sum(),
                "cost_per_job": cost_c.mean(), "cost_ratio_to_120b": cost_c.sum() / cost_b.sum()}

    idx = np.arange(n)
    point = {k: float(v) for k, v in m(idx).items()}
    ci = {k: boot(lambda i, k=k: m(i)[k], n, seed) for k in
          ("EM", "S", "A", "oracle_EM", "oracle_saving", "cost_ratio_to_120b")}
    lat = c["lat"]
    out = {"n_jobs": n, **point, "CI95": ci,
           "mean_latency_s": float(np.nanmean(lat)), "p95_latency_s": float(np.nanpercentile(lat, 95)),
           "latency_invalid_60s": int(np.isnan(lat).sum()),
           "reject_rate_calls": float(c["rejected"].sum() / c["calls"].sum()),
           "llm_error_rate": float(c["llm_error"].mean()), "no_answer_rate": float(c["no_answer"].mean()),
           "tool_success_rate": float(c["tool_success"].mean()),
           "upstream_calls": int(c["upstream_calls"].sum()), "upstream_ok": int(c["upstream_ok"].sum()),
           "upstream_unknown_calls": int(c["upstream_unknown"].sum()),
           "mean_calls": float(c["calls"].mean()), "mean_wall_s": float(c["wall_s"].mean()),
           "strong_EM": float(b["em"].mean()), "strong_cost_per_job": float(b["cost"].mean()),
           "strong_p95_latency_s": float(np.nanpercentile(b["lat"], 95))}
    return out


def select(pooled):
    gates = {}
    for name, p in pooled.items():
        g = {"a_upstream_100pct": p["upstream_calls"] > 0 and p["upstream_ok"] == p["upstream_calls"],
             "b_llm_error_le_2pct": p["llm_error_rate"] <= 0.02,
             "c_reject_le_10pct": p["reject_rate_calls"] <= 0.10,
             "d_no_answer_le_5pct": p["no_answer_rate"] <= 0.05,
             "e_tool_success_ge_90pct": p["tool_success_rate"] >= 0.90,
             "f_cost_le_0.7x_120b": p["cost_per_job"] <= 0.7 * p["strong_cost_per_job"],
             "g_EM_ge_120b_minus_20pt": p["EM"] >= p["strong_EM"] - 0.20}
        gates[name] = {"gates": g, "passed": all(g.values())}
    ok = [n for n in pooled if gates[n]["passed"]]
    crit = {n: {"K1": pooled[n]["oracle_saving"], "K2": pooled[n]["EM"], "K3": pooled[n]["A"],
                "K4": pooled[n]["cost_ratio_to_120b"], "K5": pooled[n]["p95_latency_s"],
                "K6": 1 - pooled[n]["reject_rate_calls"]} for n in ok}
    norm, score = {n: {} for n in ok}, {}
    for k in WEIGHTS:
        vals = [crit[n][k] for n in ok]
        lo, hi = (min(vals), max(vals)) if vals else (0, 0)
        for n in ok:
            if hi == lo:
                norm[n][k] = 1.0
            else:
                z = (crit[n][k] - lo) / (hi - lo)
                norm[n][k] = z if HIGHER_BETTER[k] else 1 - z
    for n in ok:
        score[n] = sum(WEIGHTS[k] * norm[n][k] for k in WEIGHTS)
    ranking = sorted(ok, key=lambda n: -score[n])
    chosen, tie = (ranking[0] if ranking else None), None
    if len(ranking) >= 2 and score[ranking[0]] - score[ranking[1]] < TIE_GAP:
        top = [n for n in ranking if score[ranking[0]] - score[n] < TIE_GAP]
        tie = {"candidates": top, "order": "higher K2, higher K1, lower K5, lower K4"}
        chosen = sorted(top, key=lambda n: (-crit[n]["K2"], -crit[n]["K1"], crit[n]["K5"], crit[n]["K4"]))[0]
    return {"gates": gates, "criteria": crit, "normalized": norm, "score": score,
            "ranking": ranking, "tie_break": tie, "chosen": chosen}


def per_job_cost(path, model, split_filter=None):
    last = {}
    for r in read_jsonl(path):   # latest record per job (reruns replace earlier records)
        if "cost_usd" in r and r["model"] == model and (split_filter is None or r["split"] in split_filter):
            last[(r["qid"], r.get("retrieval_mode"), r.get("output_format"))] = r["cost_usd"]
    xs = list(last.values())
    return float(np.mean(xs)), len(xs)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    timeout_ms = cfg["api"]["timeout_s"] * 1000
    small, strong = cfg["models"]["small"], cfg["models"]["strong"]
    qs = json.loads((ROOT / "results" / "p2_pilot_e1_questions.json").read_text(encoding="utf-8"))["datasets"]
    names = {m: c for m, c in cfg["e1_candidates"].items()}
    per_ds, pooled_in = defaultdict(dict), defaultdict(lambda: ([], []))
    ref_small = {}
    for ds in ("hotpotqa", "musique"):
        qids = qs[ds]["qids"]
        main_log = ROOT / "logs" / f"main_{ds}.jsonl"
        sb, ss = latest(main_log, set(qids), strong), latest(main_log, set(qids), small)
        assert len(sb) == len(ss) == 100
        strong_stats = [job_stats(sb[q], None, timeout_ms) for q in qids]
        ref_small[ds] = measures([job_stats(ss[q], None, timeout_ms) for q in qids], strong_stats, seed)
        for m, c in names.items():
            path = ROOT / "logs" / f"p2_pilot_e1_{c['short']}.jsonl"
            if not path.exists():
                continue
            rc = latest(path, set(qids), m)
            if len(rc) < 100:
                per_ds[ds][c["short"]] = {"incomplete": len(rc)}
                continue
            cs = [job_stats(rc[q], c["provider_name"], timeout_ms) for q in qids]
            per_ds[ds][c["short"]] = measures(cs, strong_stats, seed)
            pooled_in[c["short"]][0].extend(cs)
            pooled_in[c["short"]][1].extend(strong_stats)
    pooled = {n: measures(a, b, seed) for n, (a, b) in pooled_in.items() if len(a) == 200}
    sel = select(pooled)
    # incomplete candidates (candidate cap reached; PLAN.md 6.3 registered deviation): gate d checked
    # with the missing jobs counted as answered (best case); failing it there eliminates them anyway
    excluded = {}
    for m, c in names.items():
        path = ROOT / "logs" / f"p2_pilot_e1_{c['short']}.jsonl"
        if c["short"] in pooled or not path.exists():
            continue
        rs = [r for ds in ("hotpotqa", "musique") for r in latest(path, set(qs[ds]["qids"]), m).values()]
        noans = sum(1 for r in rs if not r.get("answer"))
        excluded[c["short"]] = {"jobs_done": len(rs), "jobs_missing": 200 - len(rs), "no_answer": noans,
                                "no_answer_rate_best_case": noans / 200,
                                "gate_d_fails_regardless": noans / 200 > 0.05,
                                "cost_usd": sum(float(r.get("cost_usd") or 0) for r in rs)}

    # ---- re-computed cost of repeating items 1-3 with each candidate (strong runs reused)
    rerun = {}
    for m, c in names.items():
        n = c["short"]
        if n not in pooled:
            continue
        tot, hours, rows = 0.0, 0.0, {}
        for ds in ("hotpotqa", "musique"):
            pc = per_ds[ds][n]["cost_per_job"]
            s_pilot = ref_small[ds]["cost_per_job"]          # 20b on the same pilot questions
            segs = {
                "val_test_original": (ROOT / "logs" / f"p2_main_{ds}_p2.jsonl", None),
                "derived": (ROOT / "logs" / f"p2_cache_eval_{ds}_p2.jsonl", None),
                "train": None,
            }
            for seg, spec in segs.items():
                if seg == "train":
                    costs = [r["cost_usd"] for k in range(1, 7) for r in
                             read_jsonl(ROOT / "logs" / f"p2_train_{ds}_p2t{k}.jsonl") if "cost_usd" in r]
                    s_seg, jobs = float(np.mean(costs)), len(costs)
                else:
                    s_seg, jobs = per_job_cost(spec[0], small)
                est = jobs * pc * s_seg / s_pilot
                rows[f"{ds}:{seg}"] = {"jobs": jobs, "est_usd": est, "scale_20b": s_seg / s_pilot}
                tot += est
                hours += jobs * per_ds[ds][n]["mean_wall_s"] / 3600
        rerun[n] = {"est_usd": tot, "ceiling_usd": tot * CEIL, "serial_hours": hours, "parts": rows}

    out = {"rule": "PLAN.md 6.3 (pre-registered, unchanged)", "per_dataset": per_ds,
           "reference_20b": ref_small, "pooled": pooled, "excluded_incomplete": excluded, "selection": sel, "rerun_items_1_3": rerun}
    (ROOT / "results" / "p2_e1_pilot_report.json").write_text(json.dumps(out, indent=1, default=float),
                                                               encoding="utf-8")
    for n, p in pooled.items():
        g = sel["gates"][n]
        print(f"{n:9s} EM {p['EM']:.3f} (120b {p['strong_EM']:.3f}) A {p['A']:.3f} S {p['S']:.3f} "
              f"oracleEM {p['oracle_EM']:.3f} save {p['oracle_saving']:.3f} ratio {p['cost_ratio_to_120b']:.3f} "
              f"p95 {p['p95_latency_s']:.2f} rej {p['reject_rate_calls']:.3f} err {p['llm_error_rate']:.3f} "
              f"noans {p['no_answer_rate']:.3f} tool {p['tool_success_rate']:.3f} up {p['upstream_ok']}/{p['upstream_calls']} "
              f"gates {'PASS' if g['passed'] else [k for k, v in g['gates'].items() if not v]} "
              f"score {sel['score'].get(n, float('nan')):.3f}")
    for n, e in excluded.items():
        print(n, "excluded:", e)
    print("chosen:", sel["chosen"], "tie:", sel["tie_break"])
    for n, r in rerun.items():
        print(f"rerun {n}: est {r['est_usd']:.2f} ceil {r['ceiling_usd']:.2f} USD, {r['serial_hours']:.1f} h serial")


if __name__ == "__main__":
    main()
