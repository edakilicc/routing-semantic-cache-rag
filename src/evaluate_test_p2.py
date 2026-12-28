"""Phase 2 A1 test evaluation at the LOCKED thresholds (config.yaml thresholds_p2), both pairs.

  python -m src.evaluate_test_p2 hotpotqa --pair 20b --unlock-test
  python -m src.evaluate_test_p2 musique  --pair qwen4 --unlock-test
  python -m src.evaluate_test_p2 replot                      # val Pareto figures, label layout only

Protocol: PLAN.md 6.2, "KİLİT + test protokolü" (18.12.2026, committed before the test was
opened): decision 27 method on Phase 2 data, no grid and no selection on test. Post-hoc analyses
(PH1 cache tau_c = 0.90 trade-off, PH2 latency-aware selection for the Qwen4 pair) are reported
separately and labelled post-hoc; they never change the locked results.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test import CURVE_COLS, MAIN_COLS, random_router, row_summary
from src.replay import EM_TOL, bands, decomposition, select, stream_order, summarise, _json, _plain
from src.replay_p2 import (ROUTERS, SettingP2, fit_cascade, load_items, logged_latency, plot,
                           prepare, setting_of, simulate, use_router)
from src.routing_p2 import pair_spec
from src import replay as R1P

N_BOOT_AUC = 2000
PH_TAU_C = 0.90
PH2_L = (1.0, 1.5, 2.0)


def _f(v):
    return float("nan") if v is None else float(v)


def locked(ds, pair, cfg) -> tuple[dict, dict]:
    th = cfg["thresholds_p2"][ds][pair]
    assert th["status"] == "LOCKED", f"{ds}/{pair}: thresholds are not locked"
    S = {"C0": SettingP2("C0"), "small_only": SettingP2("small_only"), "oracle": SettingP2("oracle")}
    for k, t in th.items():
        if k == "status" or k.startswith("tau_adm_grid"):
            continue
        conf = "C4" if k.startswith("C4_strong") else k.split("_")[0]
        S[k] = SettingP2(conf, _f(t["tau_r"]), _f(t["tau_c"]), t["entity_check"], _f(t["tau_adm"]),
                         _f(t["tau_casc"]), router=t["router"] or "")
    grids = {n: [float(x) for x in th[f"tau_adm_grid_{n}"]] for n in ROUTERS}
    return S, grids


def build(ds, pair, split, cfg):
    ps = pair_spec(pair, ds, cfg)
    stream = stream_order(load_items(ds, cfg, ps, split), cfg["seed"])
    pos = {it.id: n for n, it in enumerate(stream)}
    assert all(it.kind == "original" or pos[it.id] > pos[it.orig_id] for it in stream)
    taus, uses_emb, train, F, y_tr = prepare(stream, ds, cfg, ps)
    model, info = fit_cascade(train, F, y_tr, cfg["seed"])
    X = np.array([R1P.cascade_x(it.small, it.ph["R1"]) for it in stream])
    for it, p in zip(stream, model.predict_proba(X)[:, 1]):
        it.casc = float(p)
    return stream, uses_emb, taus, info, ps


def sim(stream, s, uses_emb):
    use_router(stream, s.router if s.router in ROUTERS else "R1", uses_emb)
    return simulate(stream, s)


def auc_ci(stream, seed):
    from sklearn.metrics import roc_auc_score
    o = [it for it in stream if it.kind == "original"]
    y = np.array([it.small.em for it in o], dtype=float)
    out = {"n": len(o), "positive_rate": float(y.mean())}
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(o), len(o)) for _ in range(N_BOOT_AUC)]
    for n in ROUTERS:
        p = np.array([it.ph[n] for it in o])
        bs = [roc_auc_score(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)]
        out[n] = {"AUC": float(roc_auc_score(y, p)),
                  "AUC_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def curve(stream, S, grids, uses_emb, rows_c0, seed, split):
    out = []
    for n in ROUTERS:
        c4, c3 = S[f"C4_{n}"], S[f"C3_{n}"]
        pts = [("C3 (cache_all, locked)", c3),
               ("cache_strong_only", SettingP2("C3", c4.tau_r, c4.tau_c, c4.entity, policy="cache_strong_only",
                                               router=n))]
        pts += [(f"C4 tau_adm={a:.4f}" if not math.isinf(a) else "C4 tau_adm=inf",
                 SettingP2("C4", c4.tau_r, c4.tau_c, c4.entity, a, router=n)) for a in grids[n]]
        for name, s in pts:
            r = row_summary(sim(stream, s, uses_emb), rows_c0, seed)
            out.append({"split": split, "router": n, "point": name,
                        "policy": s.policy or ("raca" if s.config == "C4" else "cache_all"),
                        "tau_r": s.tau_r, "tau_c": s.tau_c, "entity_check": s.entity,
                        "tau_adm": s.tau_adm if s.config == "C4" else np.nan,
                        "is_locked_C4": s.config == "C4" and s.tau_adm == c4.tau_adm,
                        **{k: r[k] for k in CURVE_COLS}})
    return pd.DataFrame(out)


def ph1_settings(S):
    out = {}
    for e in (False, True):
        tag = "ent" if e else "noent"
        out[f"C2_tc0.90_{tag}"] = SettingP2("C2", tau_c=PH_TAU_C, entity=e)
        for n in ROUTERS:
            tr = S[f"C1_{n}"].tau_r
            out[f"C3_{n}_tc0.90_{tag}"] = SettingP2("C3", tau_r=tr, tau_c=PH_TAU_C, entity=e, router=n)
            out[f"C4_{n}_tc0.90_{tag}_adm=tau_r"] = SettingP2("C4", tau_r=tr, tau_c=PH_TAU_C, entity=e,
                                                              tau_adm=tr, router=n)
            out[f"C4_{n}_tc0.90_{tag}_adm=inf"] = SettingP2("C4", tau_r=tr, tau_c=PH_TAU_C, entity=e,
                                                            tau_adm=math.inf, router=n)
    return out


def _norm_router(g):
    g = g.copy()
    g["router"] = g["router"].fillna("").astype(str).replace("nan", "")
    return g


def ph2_select(vstream, uses_emb, ds, pair, cfg):
    """Post-hoc: val grid filtered by P95 <= L x C0 val P95, then the decision 24/25 rule."""
    res = ROOT / cfg["paths"]["results"]
    g = _norm_router(pd.read_csv(res / f"p2_replay_{ds}_{pair}_val_grid.csv"))
    meta = json.loads((res / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["meta"]
    sweep = []
    for n in ROUTERS:
        use_router(vstream, n, uses_emb)
        for r in meta["tau_r_grids"][n]:
            s = SettingP2("C1", tau_r=float(r), router=n)
            sweep.append({**s.as_dict(), **summarise(simulate(vstream, s))})
    g = pd.concat([g, pd.DataFrame(sweep)], ignore_index=True)
    g = g[g.config != "oracle"]
    c0 = g[g.config == "C0"].iloc[0]
    out = {}
    for L in PH2_L:
        gl = g[g.p95_lat_s <= L * c0.p95_lat_s + 1e-12]
        within = gl[gl.EM >= c0.EM - EM_TOL - 1e-12]
        if within.empty:
            out[L] = None
            continue
        out[L] = select(gl, c0.EM, max_false_hits=int(within.n_false_hits.min()))
    return out, float(c0.p95_lat_s), len(g)


def run(ds, pair, cfg):
    t0 = time.perf_counter()
    seed = cfg["seed"]
    S, grids = locked(ds, pair, cfg)
    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    tag = f"p2_test_{ds}_{pair}"

    # ---- val: reproduce locked values (check), val half of curve / PH1 / PH2
    vstream, v_emb, _, _, _ = build(ds, pair, "val", cfg)
    vsel = json.loads((res / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["selected"]
    vrows = {k: sim(vstream, s, v_emb) for k, s in S.items()}
    check = {}
    for k in S:
        sv = summarise(vrows[k])
        check[k] = {"EM": sv["EM"], "EM_val_selected": vsel[k]["EM"], "cost": sv["cost_usd"],
                    "cost_val_selected": vsel[k]["cost_usd"]}
        assert abs(sv["EM"] - vsel[k]["EM"]) < 1e-9 and abs(sv["cost_usd"] - vsel[k]["cost_usd"]) < 1e-9, (k, check[k])
    print(f"val check OK ({len(S)} locked settings), {time.perf_counter() - t0:.0f}s", flush=True)
    vc0 = vrows["C0"]
    curve_val = curve(vstream, S, grids, v_emb, vc0, seed, "val")
    ph1 = ph1_settings(S)
    post = [{"analysis": "PH1 tau_c=0.90 (post-hoc)", "split": "val", "key": k, **s.as_dict(),
             **{c: v for c, v in row_summary(sim(vstream, s, v_emb), vc0, seed).items() if c in CURVE_COLS}}
            for k, s in ph1.items()]
    ph2 = {}
    if pair == "qwen4":
        ph2, c0_p95_val, n_grid = ph2_select(vstream, v_emb, ds, pair, cfg)
        for L, r in ph2.items():
            post.append({"analysis": "PH2 latency-aware selection (post-hoc)", "split": "val", "key": f"L={L}",
                         "c0_val_p95_s": c0_p95_val, "n_grid_val": n_grid,
                         **({"note": "no setting within EM tolerance under P95 limit"} if r is None else
                            {**setting_of(r).as_dict(),
                             **{c: _plain(r.get(c)) for c in ["EM", "cost_per_q", "p95_lat_s", "share_small",
                                                              "hit_rate", "n_false_hits", "propagated_errors"]}})})
    v_auc = auc_ci(vstream, seed)
    del vstream, vrows

    # ---- test
    stream, uses_emb, taus, casc_info, ps = build(ds, pair, "test", cfg)
    print(f"test stream built ({len(stream)}), {time.perf_counter() - t0:.0f}s", flush=True)
    rows = {k: sim(stream, s, uses_emb) for k, s in S.items()}
    c0 = rows["C0"]
    summ = {}
    for k, s in S.items():
        summ[k] = {"setting": s.as_dict(), **row_summary(rows[k], c0, seed),
                   "decomposition_vs_C0": decomposition(rows[k]),
                   "prefix_cost_usd": float(sum(x["prefix_cost"] for x in rows[k]))}
        if s.config in ("C2", "C3", "C4"):
            summ[k]["cosine_bands"] = bands(stream, rows[k])
    with logged_latency(stream):
        for k, s in S.items():
            lg = summarise(sim(stream, s, uses_emb))
            summ[k]["logged_latency"] = {"mean_lat_s": lg["mean_lat_s"], "p95_lat_s": lg["p95_lat_s"]}
    rnd = {}
    for n in ROUTERS:
        use_router(stream, n, uses_emb)
        rnd[n] = random_router(stream, summ[f"C1_{n}"]["share_small"], seed)
    summ["random_same_share_as_C1"] = rnd
    curve_test = curve(stream, S, grids, uses_emb, c0, seed, "test")
    pd.concat([curve_val, curve_test], ignore_index=True).to_csv(res / f"{tag}_tau_adm_curve.csv", index=False)
    for k, s in ph1.items():
        post.append({"analysis": "PH1 tau_c=0.90 (post-hoc)", "split": "test", "key": k, **s.as_dict(),
                     **{c: v for c, v in row_summary(sim(stream, s, uses_emb), c0, seed).items() if c in CURVE_COLS}})
    for L, r in ph2.items():
        if r is None:
            post.append({"analysis": "PH2 latency-aware selection (post-hoc)", "split": "test", "key": f"L={L}",
                         "note": "no setting selected on val"})
            continue
        s = setting_of(r)
        s.router = s.router if s.router in ROUTERS else ""
        rr = row_summary(sim(stream, s, uses_emb), c0, seed)
        post.append({"analysis": "PH2 latency-aware selection (post-hoc)", "split": "test", "key": f"L={L}",
                     **s.as_dict(), **{c: v for c, v in rr.items() if c in CURVE_COLS + ["mean_lat_s"]}})
    pd.DataFrame(post).to_csv(res / f"{tag}_posthoc.csv", index=False)

    lat_bad = {"small": int(sum(np.isnan(i.small.lat_s) for i in stream)),
               "strong": int(sum(np.isnan(i.strong.lat_s) for i in stream))}
    meta = {"dataset": ds, "pair": pair, "small_model": ps["small"], "split": "test",
            "decision": "PLAN.md 6.2 'KİLİT + test protokolü' (18.12.2026), decision 27 method; locked thresholds_p2",
            "n_stream": len(stream), "by_kind": pd.Series([i.kind for i in stream]).value_counts().to_dict(),
            "n_gold": int(sum(i.has_gold for i in stream)), "n_groups": int(len({i.group for i in stream})),
            "seed": seed, "cascade_model": casc_info, "latency_invalid_items": lat_bad,
            "small_llm_error_items": int(sum(1 for i in stream if str(i.small.rec.get("error") or "").startswith("llm_error"))),
            "strong_llm_error_items": int(sum(1 for i in stream if str(i.strong.rec.get("error") or "").startswith("llm_error"))),
            "router_AUC": {"val": v_auc, "test": auc_ci(stream, seed)},
            "val_check_locked_vs_selected": "OK (EM and cost identical)",
            "overhead_ms_mean": {"embed": float(np.mean([i.t_embed_ms for i in stream])),
                                 "entity": float(np.mean([i.t_entity_ms for i in stream])),
                                 **{f"router_{n}_noemb": float(np.mean([i.t_noemb[n] for i in stream])) for n in ROUTERS}},
            "runtime_s": time.perf_counter() - t0}
    (res / f"{tag}_results.json").write_text(json.dumps(
        {"meta": meta, "results": {k: {c: _plain(x) if not isinstance(x, (dict, list)) else x for c, x in v.items()}
                                   for k, v in summ.items()}}, indent=2, default=_json), encoding="utf-8")
    table = [{"config": k, "router": S[k].router, **{c: summ[k].get(c) for c in MAIN_COLS}} for k in S]
    table += [{"config": "random_same_share_as_C1", "router": n, **{c: rnd[n].get(c) for c in MAIN_COLS}}
              for n in ROUTERS]
    pd.DataFrame(table).to_csv(res / f"{tag}_main.csv", index=False)
    pd.concat([pd.DataFrame(r).assign(config_key=k) for k, r in rows.items()]).drop(
        columns=["answer", "bypassed_answer"], errors="ignore").to_csv(res / f"{tag}_items.csv", index=False)
    pts = {k: pd.Series({"EM": summ[k]["EM"], "cost_per_q": summ[k]["cost_per_q"], "p95_lat_s": summ[k]["p95_lat_s"]})
           for k in S if "strong_admission" not in k}
    plot(None, pts, rnd, ds, pair, figs / f"p2_pareto_{ds}_{pair}_test.png", split="test")
    print(json.dumps(meta, indent=1, default=_json))


def replot(cfg):
    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    for ds in ("hotpotqa", "musique"):
        for pair in ("20b", "qwen4"):
            allg = pd.read_csv(res / f"p2_replay_{ds}_{pair}_val_grid.csv")
            sel = json.loads((res / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["selected"]
            pts = {k: pd.Series({c: v[c] for c in ("EM", "cost_per_q", "p95_lat_s")}) for k, v in sel.items()
                   if k != "random_same_share_as_C1" and "__" not in k and "separate" not in k
                   and "strong_admission" not in k}
            plot(allg, pts, None, ds, pair, figs / f"p2_pareto_{ds}_{pair}_val.png")
            print("->", figs / f"p2_pareto_{ds}_{pair}_val.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hotpotqa", "musique", "replot"])
    ap.add_argument("--pair", default="20b", choices=["20b", "qwen4"])
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.dataset == "replot":
        return replot(cfg)
    if not a.unlock_test:
        raise SystemExit("test split is locked: pass --unlock-test (PLAN.md 6.2, thresholds_p2 LOCKED)")
    run(a.dataset, a.pair, cfg)


if __name__ == "__main__":
    main()
