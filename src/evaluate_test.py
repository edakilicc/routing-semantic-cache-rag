"""Test evaluation with the locked thresholds (PLAN.md decision 27). No grid, no selection:
every threshold comes from config.yaml `thresholds` (status LOCKED, chosen on val).

  python -m src.evaluate_test main hotpotqa --unlock-test        # main table, tau_adm curve,
                                                                  # post-hoc ordinal (+ verifier)
  python -m src.evaluate_test verify hotpotqa --unlock-test --max-cost-usd 0.006   # API, post-hoc
  python -m src.evaluate_test step_routing                        # val only: no test records

Metrics and 95% CIs (decision 27 (6)): EM, F1, dEM vs C0 (paired), cost per question, P95
latency and hit rate by a cluster bootstrap over intent groups (2000 reps, seed 42,
percentile); false-hit, edit false-hit and propagated-error rates by Wilson intervals.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.logging_utils import append_jsonl, read_jsonl
from src.replay import (N_BOOT, N_RANDOM, Setting, _json, _latest, _plain, cascade_x,
                        decomposition, fit_cascade, load_items, prepare, simulate,
                        stream_order, summarise, wilson)

INF = math.inf
# decision 27 (4): fixed before the test split was read (val small-routed p_hat percentiles)
TAU_ADM_GRID = {
    "hotpotqa": [0.5077146047763296, 0.5133, 0.5192, 0.5314, 0.5415, 0.5504, 0.5558, 0.5676,
                 0.5867, 0.6033, INF],
    "musique": [0.13776383865532676, 0.14040352009850135, 0.1586, 0.1731, 0.1975, 0.2174,
                0.2777, 0.3335, 0.3708, 0.4035, 0.4702, INF],
}
MAIN_ORDER = ["C0", "C1", "C2", "C3", "C4", "C4_strong_admission", "C5", "small_only", "oracle"]


# ---------------------------------------------------------------- setup
def build(ds: str, split: str, cfg: dict):
    stream = stream_order(load_items(ds, split, cfg), cfg["seed"])
    prepare(stream, ds, cfg)
    model, info = fit_cascade(ds, cfg)          # router_train only
    X = np.array([cascade_x(it.small, it.p_hat) for it in stream])
    for it, p in zip(stream, model.predict_proba(X)[:, 1]):
        it.casc = float(p)
    return stream, info


def locked(ds: str, cfg: dict) -> dict[str, Setting]:
    th = cfg["thresholds"][ds]
    assert th["status"] == "LOCKED", f"{ds}: thresholds are not locked"
    f = lambda v: float("nan") if v is None else float(v)
    out = {"C0": Setting("C0"), "small_only": Setting("small_only"), "oracle": Setting("oracle")}
    for k in ("C1", "C2", "C3", "C4", "C4_strong_admission", "C5"):
        t = th[k]
        out[k] = Setting("C4" if k == "C4_strong_admission" else k, f(t["tau_r"]), f(t["tau_c"]),
                         t["entity_check"], f(t["tau_adm"]), f(t["tau_casc"]))
    assert TAU_ADM_GRID[ds][0] == out["C4"].tau_r       # grid starts at "admit every small answer"
    return out


# ---------------------------------------------------------------- statistics
def boot(rows: list[dict], rows_c0: list[dict], seed: int) -> dict:
    """Cluster bootstrap over intent groups (an original + its paraphrases; an edit alone)."""
    d, d0 = pd.DataFrame(rows), pd.DataFrame(rows_c0)
    assert (d.item.to_numpy() == d0.item.to_numpy()).all()
    groups = d.group.unique()
    idx = {g: np.flatnonzero(d.group.to_numpy() == g) for g in groups}
    gold = d.has_gold.to_numpy()
    em, f1, em0 = (d.em.to_numpy(float), d.f1.to_numpy(float), d0.em.to_numpy(float))
    cost, lat, hit = d.cost.to_numpy(float), d.lat_s.to_numpy(float), d.hit.to_numpy(float)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("EM", "F1", "dEM_vs_C0", "cost_per_q", "p95_lat_s", "hit_rate")}
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])
        gg = take[gold[take]]
        out["EM"].append(em[gg].mean())
        out["F1"].append(f1[gg].mean())
        out["dEM_vs_C0"].append(em[gg].mean() - em0[gg].mean())
        out["cost_per_q"].append(cost[take].mean())
        out["p95_lat_s"].append(np.nanpercentile(lat[take], 95))
        out["hit_rate"].append(hit[take].mean())
    return {k + "_ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in out.items()}


def row_summary(rows: list[dict], rows_c0: list[dict], seed: int) -> dict:
    s = summarise(rows)
    d = pd.DataFrame(rows)
    s["dEM_vs_C0"] = s["EM"] - pd.DataFrame(rows_c0)[d.has_gold].em.mean()
    s["n_admission_refused"] = int((d.admission == "refused").sum())
    s["n_groups"] = int(d.group.nunique())
    s["propagated_rate_ci95"] = wilson(s["propagated_errors"], s["n_gold"])
    s.update(boot(rows, rows_c0, seed))
    return s


def random_router(stream, share_small: float, seed: int) -> dict:
    """Random router at C1's small-model share on this stream (decision 27 (6))."""
    n = len(stream)
    k = int(round(share_small * n))
    rng = np.random.default_rng(seed)
    gold = np.array([it.has_gold for it in stream])
    em_s = np.array([it.small.em if it.has_gold else np.nan for it in stream], dtype=float)
    em_b = np.array([it.strong.em if it.has_gold else np.nan for it in stream], dtype=float)
    c_s, c_b = np.array([it.small.cost for it in stream]), np.array([it.strong.cost for it in stream])
    l_s = np.array([it.small.lat_s + it.t_router_ms / 1e3 for it in stream])
    l_b = np.array([it.strong.lat_s + it.t_router_ms / 1e3 for it in stream])
    em0 = em_b[gold].mean()
    draws = []
    for _ in range(N_RANDOM):
        u = np.zeros(n, bool)
        u[rng.choice(n, k, replace=False)] = True
        e = np.where(u, em_s, em_b)[gold].mean()
        draws.append({"EM": e, "dEM_vs_C0": e - em0, "cost_per_q": np.where(u, c_s, c_b).mean(),
                      "p95_lat_s": np.nanpercentile(np.where(u, l_s, l_b), 95)})
    df = pd.DataFrame(draws)
    out = {"config": "random", "share_small": k / n, "n_items": n, "n_gold": int(gold.sum()),
           "n_draws": N_RANDOM, "interval": "2.5-97.5 percentiles of the draws (routing only)"}
    for m in df.columns:
        out[m] = float(df[m].mean())
        out[m + "_ci95"] = [float(df[m].quantile(0.025)), float(df[m].quantile(0.975))]
    return out


# ---------------------------------------------------------------- tau_adm curve
def tau_adm_curve(ds, stream, S, rows_c0, seed, split) -> pd.DataFrame:
    c4 = S["C4"]
    points = [("C3 (cache_all, locked)", S["C3"])]
    points.append(("cache_strong_only", Setting("C3", c4.tau_r, c4.tau_c, c4.entity,
                                                policy="cache_strong_only")))
    points += [(f"C4 tau_adm={a:.4f}" if a != INF else "C4 tau_adm=inf",
                Setting("C4", c4.tau_r, c4.tau_c, c4.entity, a)) for a in TAU_ADM_GRID[ds]]
    out = []
    for name, s in points:
        r = row_summary(simulate(stream, s), rows_c0, seed)
        out.append({"split": split, "point": name, "policy": s.policy or (
                        "raca" if s.config == "C4" else "cache_all"),
                    "tau_r": s.tau_r, "tau_c": s.tau_c, "entity_check": s.entity,
                    "tau_adm": s.tau_adm if s.config == "C4" else np.nan,
                    "is_locked_C4": s.config == "C4" and s.tau_adm == S["C4"].tau_adm,
                    **{k: r[k] for k in CURVE_COLS}})
    return pd.DataFrame(out)


CURVE_COLS = ["n_items", "n_gold", "propagated_errors", "propagated_rate_ci95", "EM", "EM_ci95",
              "dEM_vs_C0", "dEM_vs_C0_ci95", "cost_per_q", "cost_per_q_ci95", "hit_rate",
              "hit_rate_ci95", "n_hits", "n_false_hits", "false_hit_rate_ci95",
              "edit_false_hits", "n_edits", "p95_lat_s", "p95_lat_s_ci95", "share_small",
              "n_bypass", "n_admission_refused"]


# ---------------------------------------------------------------- post-hoc verifier (decision 26/27)
def verdicts_path(ds):
    return ROOT / "data" / "cache_eval" / f"verifier_{ds}_test.jsonl"


def pairs_above(stream, min_cos):
    E = np.stack([it.emb for it in stream])
    S = E @ E.T
    return [(stream[i].id, stream[j].id, float(S[i, j]))
            for j in range(len(stream)) for i in range(j) if S[i, j] >= min_cos - 1e-12]


def min_tau_c(S):
    return min(S[k].tau_c for k in ("C2", "C3", "C4"))


def verify(ds, cfg, max_cost):
    from src.analysis.explore_cache import (VERIFIER_PROMPT_VERSION, VERIFIER_SYSTEM,
                                            VERIFIER_USER, parse_verdict)
    from src.cost import call_cost
    from src.llm import LLMClient
    from src.retrieval import embed
    small = cfg["models"]["small"]
    S = locked(ds, cfg)
    stream = stream_order(load_items(ds, "test", cfg), cfg["seed"])
    for it, e in zip(stream, embed([it.text for it in stream])):
        it.emb = e
    pairs = pairs_above(stream, min_tau_c(S))
    text = {it.id: it.text for it in stream}
    path = verdicts_path(ds)
    done = {(r["a"], r["b"]) for r in read_jsonl(path)} if path.exists() else set()
    todo = [p for p in pairs if (p[0], p[1]) not in done]
    print(f"{ds} test: {len(pairs)} pairs with cosine >= {min_tau_c(S)}, {len(todo)} to verify")
    client, spent, n = LLMClient(cfg), 0.0, 0
    for a, b, cos in todo:
        if spent >= max_cost:
            print(f"STOP: spent {spent:.4f} USD >= {max_cost}")
            break
        msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                {"role": "user", "content": VERIFIER_USER.format(a=text[a], b=text[b])}]
        r = client.chat(small, msgs, log_path=ROOT / "logs" / f"cache_verifier_{ds}.jsonl",
                        log_extra={"task": "cache_verifier", "split": "test", "a": a, "b": b,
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


# ---------------------------------------------------------------- main (test)
def run_main(ds, cfg):
    seed = cfg["seed"]
    S = locked(ds, cfg)
    stream, casc_info = build(ds, "test", cfg)
    rows = {k: simulate(stream, s) for k, s in S.items()}
    c0 = rows["C0"]
    summ = {}
    for k in MAIN_ORDER:
        summ[k] = {"setting": S[k].as_dict(), **row_summary(rows[k], c0, seed),
                   "decomposition_vs_C0": decomposition(rows[k])}
    summ["random_same_share_as_C1"] = random_router(stream, summ["C1"]["share_small"], seed)
    meta = {"dataset": ds, "split": "test", "decision": "PLAN.md 27 (locked thresholds, no grid)",
            "n_stream": len(stream),
            "by_kind": pd.Series([i.kind for i in stream]).value_counts().to_dict(),
            "n_gold": int(sum(i.has_gold for i in stream)),
            "n_groups": int(len({i.group for i in stream})), "n_boot": N_BOOT, "seed": seed,
            "cascade_model": casc_info,
            "overhead_ms_mean": {"embed": float(np.mean([i.t_embed_ms for i in stream])),
                                 "router": float(np.mean([i.t_router_ms for i in stream])),
                                 "entity": float(np.mean([i.t_entity_ms for i in stream]))}}
    res = ROOT / cfg["paths"]["results"]

    # tau_adm curve: val and test (no selection)
    vstream, _ = build(ds, "val", cfg)
    vrows_c0 = simulate(vstream, S["C0"])
    curve = pd.concat([tau_adm_curve(ds, vstream, S, vrows_c0, seed, "val"),
                       tau_adm_curve(ds, stream, S, c0, seed, "test")], ignore_index=True)
    curve.to_csv(res / f"tau_adm_curve_{ds}.csv", index=False)

    # post-hoc (decision 26/27 (8)): ordinal check and verifier at the locked thresholds
    post = []
    for k in ("C2", "C3", "C4"):
        s = S[k]
        so = Setting(s.config, s.tau_r, s.tau_c, s.entity, s.tau_adm, s.tau_casc, ordinal=True)
        post.append({"analysis": "ordinal check (post-hoc)", "config": k,
                     **{c: v for c, v in row_summary(simulate(stream, so), c0, seed).items()
                        if c in CURVE_COLS}})
    vpath = verdicts_path(ds)
    pairs = pairs_above(stream, min_tau_c(S))
    v = {(r["a"], r["b"]): r for r in read_jsonl(vpath)} if vpath.exists() else {}
    missing = [p for p in pairs if (p[0], p[1]) not in v]
    verifier_info = {"pairs": len(pairs), "verdicts": len(v), "missing": len(missing)}
    if not missing:
        def verifier(entry, query_id):
            r = v[(entry.item_id, query_id)]
            return r["same"], r["cost_usd"], r["latency_ms"]
        vv = pd.DataFrame(v.values()) if v else pd.DataFrame(columns=["same", "cost_usd", "latency_ms"])
        verifier_info.update(said_same=int(vv.same.sum()), cost_usd=float(vv.cost_usd.sum()),
                             latency_ms_mean=float(vv.latency_ms.mean()) if len(vv) else None)
        for k in ("C2", "C3", "C4"):
            post.append({"analysis": "verifier (post-hoc)", "config": k,
                         **{c: x for c, x in row_summary(simulate(stream, S[k], verifier=verifier),
                                                         c0, seed).items() if c in CURVE_COLS}})
    meta["posthoc_verifier"] = verifier_info
    pd.DataFrame(post).to_csv(res / f"test_{ds}_posthoc.csv", index=False)

    (res / f"test_{ds}_results.json").write_text(json.dumps(
        {"meta": meta, "results": {k: {c: _plain(x) if not isinstance(x, dict) else x
                                       for c, x in v_.items()} for k, v_ in summ.items()}},
        indent=2, default=_json), encoding="utf-8")
    table = pd.DataFrame([{"config": k, **{c: summ[k].get(c) for c in MAIN_COLS}}
                          for k in list(MAIN_ORDER) + ["random_same_share_as_C1"]])
    table.to_csv(res / f"test_{ds}_main.csv", index=False)
    pd.concat([pd.DataFrame(r).assign(config=k) for k, r in rows.items()]).drop(
        columns=["answer", "bypassed_answer"], errors="ignore").to_csv(
        res / f"test_{ds}_items.csv", index=False)
    print(json.dumps(meta, indent=1, default=_json))
    print("->", res / f"test_{ds}_main.csv", res / f"tau_adm_curve_{ds}.csv",
          res / f"test_{ds}_posthoc.csv")


MAIN_COLS = ["n_items", "n_gold", "EM", "EM_ci95", "F1", "F1_ci95", "dEM_vs_C0", "dEM_vs_C0_ci95",
             "cost_per_q", "cost_per_q_ci95", "p95_lat_s", "p95_lat_s_ci95", "n_lat_invalid",
             "share_small", "share_escalated", "hit_rate", "hit_rate_ci95", "n_hits",
             "n_false_hits", "false_hit_rate_ci95", "edit_false_hits", "n_edits",
             "edit_false_hit_ci95", "propagated_errors", "propagated_rate_ci95", "n_bypass",
             "n_admission_refused", "mean_overhead_ms"]


# ---------------------------------------------------------------- step routing (val only)
STEP_LOGS = {"hotpotqa": {"P1": "step_routing_hotpotqa_p1fix.jsonl", "P2": "step_routing_hotpotqa.jsonl"},
             "musique": {"P1": "step_routing_musique.jsonl", "P2": "step_routing_musique.jsonl"}}
PRE_FIX = {"a17e694"}


def run_step_routing(cfg):
    seed, out = cfg["seed"], []
    timeout = cfg["api"]["timeout_s"] * 1000
    for ds in ("hotpotqa", "musique"):
        S = locked(ds, cfg)
        stream, _ = build(ds, "val", cfg)
        orig = [it for it in stream if it.kind == "original"]
        per = {}                                   # name -> (em, f1, cost, lat) arrays
        def arr(vals):
            return np.array(vals, dtype=float)
        per["C0"] = [(it.strong.em, it.strong.f1, it.strong.cost, it.strong.lat_s) for it in orig]
        per["small_only"] = [(it.small.em, it.small.f1, it.small.cost, it.small.lat_s) for it in orig]
        c1 = [it.small if it.p_hat >= S["C1"].tau_r else it.strong for it in orig]
        per["C1"] = [(r.em, r.f1, r.cost, r.lat_s + it.t_router_ms / 1e3) for r, it in zip(c1, orig)]
        c5 = []
        for it in orig:
            esc = (not it.small.answer) or it.casc < S["C5"].tau_casc
            if esc:
                c5.append((it.strong.em, it.strong.f1, it.small.cost + it.strong.cost,
                           it.small.lat_s + it.strong.lat_s + it.t_router_ms / 1e3))
            else:
                c5.append((it.small.em, it.small.f1, it.small.cost, it.small.lat_s + it.t_router_ms / 1e3))
        per["C5"] = c5
        calls = {}
        for P in ("P1", "P2"):
            recs = _latest(ROOT / "logs" / STEP_LOGS[ds][P], "val")
            recs = {q: r for (q, m), r in recs.items() if m == f"schedule:{P}"}
            assert not any((r.get("git") or {}).get("commit") in PRE_FIX for r in recs.values()) \
                or P == "P2", f"{ds} {P}: pre-fix records"
            rr = [recs[it.id] for it in orig]
            per[P] = [((r.get("scores") or {}).get("em"), (r.get("scores") or {}).get("f1"),
                       r["cost_usd"], r["latency_ms"] / 1000 if all(
                           (s.get("llm_latency_ms") or 0) <= timeout for s in r["steps"]) else np.nan)
                      for r in rr]
            calls[P] = (float(np.mean([r["n_llm_calls"] for r in rr])),
                        sum(not (r.get("answer") or "").strip() for r in rr),
                        sum(r["n_rejected_calls"] for r in rr), sum(r["n_llm_calls"] for r in rr))
        A = {k: arr(v) for k, v in per.items()}
        n = len(orig)
        rng = np.random.default_rng(seed)
        B = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, a in A.items():
            em, f1, cost, lat = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
            row = {"dataset": ds, "split": "val", "config": k, "n_questions": n,
                   "EM": em.mean(), "EM_ci95": ci([em[b].mean() for b in B]),
                   "F1": f1.mean(), "F1_ci95": ci([f1[b].mean() for b in B]),
                   "dEM_vs_C0": em.mean() - A["C0"][:, 0].mean(),
                   "dEM_vs_C0_ci95": ci([em[b].mean() - A["C0"][b, 0].mean() for b in B]),
                   "cost_per_q": cost.mean(), "cost_per_q_ci95": ci([cost[b].mean() for b in B]),
                   "p95_lat_s": float(np.nanpercentile(lat, 95)),
                   "p95_lat_s_ci95": ci([np.nanpercentile(lat[b], 95) for b in B]),
                   "n_lat_invalid": int(np.isnan(lat).sum())}
            if k in calls:
                row.update(mean_llm_calls=calls[k][0], no_answer=calls[k][1],
                           rejected=f"{calls[k][2]}/{calls[k][3]}")
            out.append(row)
    df = pd.DataFrame(out)
    path = ROOT / cfg["paths"]["results"] / "step_routing_val.csv"
    df.to_csv(path, index=False)
    print("->", path)




# ---------------------------------------------------------------- markdown report (from files)
def _ci(v, d=3, scale=1.0):
    if isinstance(v, str):
        v = json.loads(v.replace("nan", "NaN")) if v.startswith("[") else v
    if not isinstance(v, (list, tuple)) or any(x is None or (isinstance(x, float) and np.isnan(x)) for x in v):
        return "–"
    return f"[{v[0] * scale:.{d}f}; {v[1] * scale:.{d}f}]"


def _n(v, d=3, scale=1.0):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * scale:.{d}f}"


def run_report(cfg):
    res = ROOT / cfg["paths"]["results"]
    md = ["# Test sonuçları (PLAN.md karar 27)", "",
          "Üretildi: `python -m src.evaluate_test report` (dosyalardan; sayılar elle yazılmadı). "
          "Eşikler `config.yaml` `thresholds` (LOCKED, yalnızca val'de seçildi); testte grid ya da seçim yok.", "",
          "**Tanımlar.** EM/F1: akıştaki altın cevaplı öğelerin ortalaması. ΔEM: aynı öğelerde C0'a göre fark (eşleştirilmiş). "
          "Maliyet: soru başına ortalama, m$ (tüm öğeler; Groq liste fiyatı; hit = 0; post-hoc doğrulayıcı çağrısı dahil). "
          "P95: öğe gecikmelerinin 95. yüzdeliği, s (başarılı istek süresi + ölçülen gömme/varlık/lookup/router yükü; karar 18 geçersizleri hariç). "
          "Hit oranı: hit / lookup. False hit: hit kaydının niyet grubu sorununkinden farklı. Düzenleme false hit: cache'ten servis edilen düzenleme / düzenleme. "
          "Yayılan hata: aynı niyet grubundan, küçük modelin ürettiği kaydın yanlış (EM = 0) cevabının servis edilmesi (sayı ve altınlı öğeye oran).", "",
          "**%95 GA.** EM, F1, ΔEM, maliyet, P95, hit oranı: niyet grubuna göre küme bootstrap (özgün + parafrazları bir küme, her düzenleme ayrı; 2000 tekrar, seed 42, yüzdelik). "
          "False hit, düzenleme false hit, yayılan hata oranı: Wilson (öğeler bağımsız varsayıldı). "
          "Rastgele router: 1000 çekilişin ortalaması; aralık çekilişlerin 2,5–97,5. yüzdelikleri (yalnızca routing rastgeleliği, örnekleme belirsizliği değil). "
          "Oracle dağıtılamaz bir üst sınırdır.", ""]
    for ds in ("hotpotqa", "musique"):
        meta = json.loads((res / f"test_{ds}_results.json").read_text(encoding="utf-8"))["meta"]
        m = pd.read_csv(res / f"test_{ds}_main.csv")
        md += [f"## {ds}: test akışı", "",
               f"Öğe {meta['n_stream']} ({', '.join(f'{k} {v}' for k, v in meta['by_kind'].items())}), "
               f"altınlı {meta['n_gold']}, niyet grubu (bootstrap kümesi) {meta['n_groups']}.", "",
               "| konf. | EM [GA] | ΔEM vs C0 [GA] | F1 [GA] | maliyet m$/soru [GA] | P95 s [GA] | küçük model payı |",
               "|---|---|---|---|---|---|---|"]
        for _, r in m.iterrows():
            md.append(f"| {r.config} | {_n(r.EM)} {_ci(r.EM_ci95)} | {_n(r.dEM_vs_C0)} {_ci(r.dEM_vs_C0_ci95)} | "
                      f"{_n(r.F1)} {_ci(r.F1_ci95)} | {_n(r.cost_per_q, 3, 1e3)} {_ci(r.cost_per_q_ci95, 3, 1e3)} | "
                      f"{_n(r.p95_lat_s, 2)} {_ci(r.p95_lat_s_ci95, 2)} | {_n(r.share_small)} |")
        inv = m[m.config == "C0"].n_lat_invalid.iloc[0]
        md += ["", f"Gecikmesi geçersiz öğe (karar 18), C0: {int(inv)}.", "",
               "| konf. | lookup | hit oranı [GA] | hit | false hit [Wilson] | düzenleme false hit [Wilson] | yayılan hata (oran [Wilson]) | RACA atlama | kabul reddi |",
               "|---|---|---|---|---|---|---|---|---|"]
        for _, r in m[m.config.isin(["C2", "C3", "C4", "C4_strong_admission"])].iterrows():
            md.append(f"| {r.config} | {int(r.n_items)} | {_n(r.hit_rate)} {_ci(r.hit_rate_ci95)} | {int(r.n_hits)} | "
                      f"{int(r.n_false_hits)}/{int(r.n_hits)} {_ci(r.false_hit_rate_ci95)} | "
                      f"{int(r.edit_false_hits)}/{int(r.n_edits)} {_ci(r.edit_false_hit_ci95)} | "
                      f"{int(r.propagated_errors)} ({_n(r.propagated_errors / r.n_gold)} {_ci(r.propagated_rate_ci95)}) | "
                      f"{int(r.n_bypass)} | {int(r.n_admission_refused)} |")
        c = pd.read_csv(res / f"tau_adm_curve_{ds}.csv")
        md += ["", f"### {ds}: τ_adm eğrisi (val ve test; diğer eşikler kilitli; seçim yok)", "",
               "| bölüm | nokta | yayılan hata [Wilson oran] | EM [GA] | maliyet m$/soru [GA] | hit oranı [GA] | false hit | küçük pay | kabul reddi |",
               "|---|---|---|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            name = r.point + (" (kilitli C4)" if r.is_locked_C4 else "")
            md.append(f"| {r.split} | {name} | {int(r.propagated_errors)} {_ci(r.propagated_rate_ci95)} | "
                      f"{_n(r.EM)} {_ci(r.EM_ci95)} | {_n(r.cost_per_q, 3, 1e3)} {_ci(r.cost_per_q_ci95, 3, 1e3)} | "
                      f"{_n(r.hit_rate)} {_ci(r.hit_rate_ci95)} | {int(r.n_false_hits)}/{int(r.n_hits)} | "
                      f"{_n(r.share_small)} | {int(r.n_admission_refused)} |")
        p = pd.read_csv(res / f"test_{ds}_posthoc.csv")
        v = meta["posthoc_verifier"]
        md += ["", f"### {ds}: POST-HOC keşif analizleri (karar 26; kilitli eşiklerde, testte ayrı)", "",
               f"Doğrulayıcı: {v['pairs']} test çifti (kosinüs ≥ kilitli τ_c), {v.get('said_same', '–')} 'aynı', "
               f"{_n(v.get('cost_usd'), 4)} $, ort. {_n(v.get('latency_ms_mean'), 0)} ms.", "",
               "| analiz | konf. | EM [GA] | maliyet m$/soru | hit | false hit [Wilson] | düzenleme false hit | yayılan hata | P95 s |",
               "|---|---|---|---|---|---|---|---|---|"]
        for _, r in p.iterrows():
            md.append(f"| {r.analysis} | {r.config} | {_n(r.EM)} {_ci(r.EM_ci95)} | {_n(r.cost_per_q, 3, 1e3)} | "
                      f"{int(r.n_hits)} | {int(r.n_false_hits)}/{int(r.n_hits)} {_ci(r.false_hit_rate_ci95)} | "
                      f"{int(r.edit_false_hits)}/{int(r.n_edits)} | {int(r.propagated_errors)} | {_n(r.p95_lat_s, 2)} |")
        md.append("")
    s = pd.read_csv(res / "step_routing_val.csv")
    md += ["## Adım bazlı routing (P1/P2): YALNIZCA VAL", "",
           "Test kaydı yok; **testte ölçülemedi** (karar 27 (7): test koşusu ≈ 0,43 $, kalan bütçeyi aşıyor, onaysız koşulmadı). "
           "Val 90 özgün soru (akış ve cache yok); aynı sorularda C0/C1/C5. GA: soru düzeyinde bootstrap (2000, seed 42), ΔEM eşleştirilmiş. "
           "P1/P2 koşuları ana koşulardan farklı zamanda yapıldı; gecikme karşılaştırması API zaman varyansı içerir. HotpotQA P1 = düzeltilmiş yeniden koşu.", "",
           "| veri seti | konf. | n | EM [GA] | ΔEM vs C0 [GA] | F1 [GA] | maliyet m$/soru [GA] | P95 s [GA] | ort. çağrı | cevapsız | red |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        md.append(f"| {r.dataset} | {r.config} | {int(r.n_questions)} | {_n(r.EM)} {_ci(r.EM_ci95)} | "
                  f"{_n(r.dEM_vs_C0)} {_ci(r.dEM_vs_C0_ci95)} | {_n(r.F1)} {_ci(r.F1_ci95)} | "
                  f"{_n(r.cost_per_q, 3, 1e3)} {_ci(r.cost_per_q_ci95, 3, 1e3)} | {_n(r.p95_lat_s, 2)} {_ci(r.p95_lat_s_ci95, 2)} | "
                  f"{_n(r.get('mean_llm_calls'), 2)} | {'' if pd.isna(r.get('no_answer')) else int(r.no_answer)} | "
                  f"{'' if pd.isna(r.get('rejected')) else r.rejected} |")
    out = res / "test_report.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "verify", "step_routing", "report"])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=0.0)
    args = ap.parse_args()
    cfg = load_config()
    if args.what == "step_routing":
        run_step_routing(cfg)
        return
    if args.what == "report":
        run_report(cfg)
        return
    if not args.unlock_test:
        raise SystemExit("test split is locked (PLAN.md decisions 16, 27): --unlock-test")
    if args.what == "verify":
        verify(args.dataset, cfg, args.max_cost_usd)
    else:
        run_main(args.dataset, cfg)


if __name__ == "__main__":
    main()
