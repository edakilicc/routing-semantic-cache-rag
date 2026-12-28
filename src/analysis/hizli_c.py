"""PLAN_HIZLI sections C3-C4 (compare settings) and D (replay, selection, locked decision). No API calls.

    python -m src.analysis.hizli_c measure <c2|c5>        # re-time the logged searches, as for the main records
    python -m src.analysis.hizli_c c3 <work dir>          # table and C4 choice
    python -m src.analysis.hizli_c d <work dir>           # comparison, selection, decision
"""
from __future__ import annotations

import json
import random
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import hizli_lib as Z, racax_lib as X
from src.analysis.hizli_run import LOGS, Ledger, rows, sample
from src.analysis.posthoc_p2 import load_verifier
from src.analysis.racax_replay import boots, select
from src.replay import Run

NEW = ("c2", "c5", "c5_retry")


def measure(step):
    from src.retrieval import HybridRetriever
    for ds in X.DATASETS:
        new = [(n, r) for n in NEW if n.startswith(step) for r in rows(LOGS / f"hizli_{n}_{ds}.jsonl")]
        old = {x["qid"] + x["model"]: x for x in X.read_val_jsonl(LOGS / f"p2_retrieval_remeasured_{ds}_p2.jsonl")
               if x["split"] == "val" and x["log"].startswith("p2_main")}
        ctrl = [("control", r) for r in X.read_val_jsonl(LOGS / f"p2_main_{ds}_p2.jsonl") if "cost_usd" in r and r["split"] == "val"]
        work = new + random.Random(X.SEED).sample(ctrl, 100)
        random.Random(X.SEED).shuffle(work)
        ret = HybridRetriever.for_dataset(f"{ds}_p2")
        srch = lambda r: [s for s in r["steps"] if s.get("type") == "search" and s.get("retrieved_ids")]
        for _, r in work[:20]:
            for s in srch(r):
                ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
        out, diff, bad = [], [], 0
        for n, r in work:
            ms = []
            for s in srch(r):
                t0 = time.perf_counter()
                res = ret.search(s["query"], k=r["agent_config"]["k"], mode=r["retrieval_mode"])
                ms.append((time.perf_counter() - t0) * 1000)
                bad += [x["doc_id"] for x in res] != s["retrieved_ids"]
            if n == "control":
                if ms:
                    diff.append((sum(ms) - old[r["qid"] + r["model"]]["retrieval_ms_remeasured"]) / len(ms))
            else:
                out.append({"step": n, "qid": r["qid"], "variant": r["variant"], "retrieval_ms": sum(ms),
                            "lat_s": (r["llm_latency_ms"] + sum(ms)) / 1000,
                            "valid": all((s.get("llm_latency_ms") or 0) <= 60000 for s in r["steps"])})
        pd.DataFrame(out).to_csv(X.RES / f"hizli_{step}_times_{ds}.csv", index=False)
        print(ds, len(out), "jobs; control median drift ms/search", round(st.median(diff), 2), "id mismatches", bad, flush=True)


def new_runs(ds, steps):
    """{(qid, variant): (Run, record)}; a retry replaces the llm_error record."""
    out = {}
    for n in steps:
        t = pd.read_csv(X.RES / f"hizli_{n[:2]}_times_{ds}.csv")
        t = t[t.step == n].set_index(["qid", "variant"]) if len(t) else t
        for r in rows(LOGS / f"hizli_{n}_{ds}.jsonl"):
            k = (r["qid"], r["variant"])
            m, sc = t.loc[k], r["scores"] or {}
            out[k] = (Run((r["answer"] or "").strip(), sc.get("em"), sc.get("f1"), r["cost_usd"], r["cost_usd"],
                          m.lat_s if m.valid else float("nan"), r["n_searches"], r["n_rejected_calls"]), r)
    return out


def c3(work):
    tab, passed = [], {}
    for ds in X.DATASETS:
        items = {i.id: i for i in X.load_stream(ds, work)["stream"]}
        c0 = np.array([i.runs["L"].cost for i in items.values()]).mean()
        lim = 1.5 * np.percentile([i.runs["L"].lat_s for i in items.values()], 95)
        N, ids = new_runs(ds, ("c2",)), sample(ds, 100)
        em = lambda run: 100 * np.array([items[q].score(run(q).answer)[0] for q in ids])
        old = em(lambda q: items[q].runs["M"])
        for v in ("M", "S", "L", "low", "off"):
            run = (lambda q: N[q, v][0]) if v in ("low", "off") else (lambda q: items[q].runs[v])
            e, lat = em(run), np.array([run(q).lat_s for q in ids])
            r = {"dataset": ds, "setting": v, "n": len(ids), "EM": e.mean(), "diff": (e - old).mean(),
                 "cost_pct_C0": 100 * np.mean([run(q).cost for q in ids]) / c0, "mean_lat_s": np.nanmean(lat),
                 "p95_lat_s": np.nanpercentile(lat, 95), "p95_limit": lim}
            rng = np.random.default_rng(X.SEED)
            b = [(e - old)[rng.integers(0, len(ids), len(ids))].mean() for _ in range(X.N_BOOT)]
            r["diff_lo"], r["diff_hi"] = np.percentile(b, 2.5), np.percentile(b, 97.5)
            if v in ("low", "off"):
                R = [N[q, v][1] for q in ids]
                S = [s for x in R for s in x["steps"]]
                r |= {"errors": sum(bool(x["error"]) for x in R), "empty": sum(not (x["answer"] or "").strip() for x in R),
                      "rejected": sum(x["n_rejected_calls"] for x in R), "invalid_lat": int(np.isnan(lat).sum()),
                      "retry_jobs": sum(x["retry_wait_ms"] > 0 for x in R),
                      "p95_wall_s": np.percentile([x["wall_ms"] / 1000 for x in R], 95),
                      "out_tokens": np.mean([x["output_tokens"] for x in R]), "reas_tokens": np.mean([x["reasoning_tokens"] for x in R]),
                      "calls_with_reasoning_pct": 100 * np.mean([(s.get("reasoning_tokens") or 0) > 0 for s in S]),
                      "tok_s_median": np.median([s["output_tokens"] / s["llm_latency_ms"] * 1000 for s in S if s.get("output_tokens")]),
                      "upstream": "+".join(sorted({s["upstream"] for s in S if s.get("upstream")}))}
                r["applied"] = v == "low" or r["calls_with_reasoning_pct"] <= 5
                r["pass"] = bool(r["applied"] and r["p95_lat_s"] <= lim and r["diff"] >= -3 - 1e-9)
                passed.setdefault(v, []).append(r)
            tab.append(r)
    ok = {v: (np.mean([r["EM"] for r in R]), np.mean([r["p95_lat_s"] for r in R])) for v, R in passed.items() if all(r["pass"] for r in R)}
    near = [v for v in ok if ok[v][0] >= max(x[0] for x in ok.values()) - 0.5 - 1e-9]
    pick = min(near, key=lambda v: ok[v][1]) if near else None
    pd.DataFrame(tab).to_csv(X.RES / "hizli_c3.csv", index=False)
    f = X.RES / "hizli_choice.json"
    C = json.loads(f.read_text(encoding="utf-8")) | {"setting": pick}
    left = 2.0 - Ledger().spent
    if pick:
        # C5 estimate: C2 mean cost per question x remaining items per dataset
        est = sum(np.mean([max(r["cost_usd"], r["billed_cost_usd"] or 0) for (q, v), (_, r) in new_runs(ds, ("c2",)).items() if v == pick])
                  * (len(X.load_stream(ds, work)["stream"]) - 100) for ds in X.DATASETS)
        C |= {"c5_estimate_usd": est, "left_before_c5_usd": left}
    f.write_text(json.dumps(C, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(tab).set_index(["dataset", "setting"]).T.to_string())
    print("PICK", pick, {k: C.get(k) for k in ("c5_estimate_usd", "left_before_c5_usd")}, "spent", 2 - left)


def stream_with_h(ds, work, setting):
    z = X.load_stream(ds, work)
    if setting:
        N = new_runs(ds, NEW)
        for i in z["stream"]:
            i.runs["H"] = N[i.id, setting][0]
    return z["stream"], z["tau_r"]


def cands(setting):
    c = Z.grid("M")
    return c + ([Z.FCfg("H", "H", cache=False), Z.FCfg("H + cache", "H"), *Z.grid("H")] if setting else [])


def stage(a):
    ds, work, setting = a
    s, tau = stream_with_h(ds, work, setting)
    ver, info = load_verifier(ds, "val")
    old = {"C0": X.B_CFGS[0], "router": X.B_CFGS[1], "LC": X.B_CFGS[2], "strong-only": X.B_CFGS[3]}
    R = {k: X.simulate(s, c, tau, ver, "exact") for k, c in old.items()}
    R |= {c.name: Z.simulate(s, c, ver) for c in [Z.FCfg("M", cache=False), Z.FCfg("M + cache"), *cands(setting)]}
    assert info["missing_lookups"] == 0
    return ds, R


def d(work):
    setting = json.loads((X.RES / "hizli_choice.json").read_text(encoding="utf-8")).get("setting")
    with ProcessPoolExecutor(2) as ex:
        R = dict(ex.map(stage, [(x, work, setting) for x in X.DATASETS]))
    c0 = {x: R[x]["C0"].cost.mean() for x in R}
    T = {x: pd.DataFrame({n: Z.metrics(r, c0[x]) for n, r in R[x].items()}).T.astype(float) for x in R}
    names = [c.name for c in cands(setting)]
    sel, ok = select(T, names, {x: T[x].p95_lat_s["C0"] for x in T})
    J = {"setting": setting, "selected": sel, "eligible": ok, "decision": "DUR"}
    if sel:
        others = ["C0", "router", "LC", "strong-only", "M", "M + cache"] + [n for n in ("H", "H + cache") if setting and n != sel]
        D = boots(R, sel, others, c0)
        D.to_csv(X.RES / "hizli_val_diffs.csv", index=False)
        dd = D.set_index(["scope", "comparison"]).loc[("birlesik", f"{sel} - LC")]
        ge = lambda k: all(T[x].loc[sel, k] <= T[x].loc["LC", k] + 1e-12 for x in T)
        k1a = all(T[x].EM[sel] >= T[x].EM["LC"] - 1e-12 for x in T)
        wr = lambda k: all(not T[x].n_gold_hits[sel] or T[x].loc[sel, k] <= T[x].loc["LC", k] + 1e-12 for x in T)
        K = {"1": bool(k1a and dd.EM_lo > 0), "2": ge("cost_pct_C0"), "3": wr("wrong_rate")}
        J |= {"K": K, "K1_each": k1a, "K1_ci": [dd.EM, dd.EM_lo, dd.EM_hi], "K3_all_hits_denominator": wr("wrong_per_all_hits"),
              "decision": "DUR" if not K["1"] else "DEVAM" if K["2"] and K["3"] else "ŞARTLI"}
        c = next(c for c in cands(setting) if c.name == sel)
        for x in X.DATASETS:
            s, _ = stream_with_h(x, work, setting)
            for g in (5, 20):
                T[x].loc[f"{sel} gecikme {g}"] = pd.Series(Z.metrics(Z.simulate(s, replace(c, delay=g), load_verifier(x, "val")[0]), c0[x])).astype(float)
        print(D.round(2).to_string())
    out = pd.concat([t.assign(dataset=x).rename_axis("system").reset_index() for x, t in T.items()])
    out.loc[out.system.isin(["C0", "router", "M", "H"]), ["harm_hits", "help_hits"]] = np.nan
    out.to_csv(X.RES / "hizli_val_table.csv", index=False)
    (X.RES / "hizli_decision.json").write_text(json.dumps(J, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(out[["dataset", "system", "EM", "cost_pct_C0", "p95_lat_s", "hit_rate", "wrong_hits", "wrong_rate", "edit_false_hits", "harm_hits",
               "help_hits", "fallback_started"]].round(3).to_string())
    print(json.dumps(J, indent=1, ensure_ascii=False, default=lambda o: o.item()))


if __name__ == "__main__":
    measure(sys.argv[2]) if sys.argv[1] == "measure" else c3(Path(sys.argv[2])) if sys.argv[1] == "c3" else d(Path(sys.argv[2]))
