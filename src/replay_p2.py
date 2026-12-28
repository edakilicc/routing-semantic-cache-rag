"""A1: offline replay of Phase 2 val streams for both model pairs (C0-C5), API-free.

  python -m src.replay_p2 hotpotqa --pair 20b
  python -m src.replay_p2 hotpotqa --pair qwen4
  python -m src.replay_p2 musique  --pair 20b|qwen4

Pre-registered in PLAN.md 6.2 (A1 + second-pair details, 18.12.2026, before any val result).
Same method as Phase 1 (src.replay: stream, simulation, decision 24/25 selection, bootstrap,
bands, budget mode, Pareto), on Phase 2 data, with three routers (R1/R2/R3, src.routing_p2):
C1/C3/C4 are evaluated with each router separately; no choice between routers is made.

Latency = re-measured retrieval time (registered deviation 17.12.2026); the selected settings
are also reported with logged latency (sensitivity, no re-selection). Test is refused; the
thresholds found here are NOT locked (that needs the user's approval).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import replay as R1P            # Phase 1 functions, used unchanged
from src.cache import EntityExtractor, Entry, SemanticCache
from src.config import ROOT, load_config
from src.cost import call_cost
from src.data import load_dataset
from src.logging_utils import read_jsonl
from src.replay import (EM_TOL, TAU_C_GRID, N_RANDOM, B_FACTORS, L_FACTORS, Item, Run, Setting,
                        bands, best_under_budget, category, cluster_boot, decomposition, ece,
                        quantile_grid, select, stream_order, summarise, _plain, _json)
from src.routing_p2 import (CorpusView, R2_FEATURES, knn_scores, load_train, pair_spec, prefix,
                            r2_features)

ROUTERS = ("R1", "R2", "R3")


# ---------------------------------------------------------------- data
@dataclass
class RunP2(Run):
    lat_logged: float = float("nan")
    pre_cost: float = 0.0            # R2: small-model prefix up to the first search step
    pre_lat: float = 0.0
    pre_lat_logged: float = 0.0
    rec: dict | None = None


def _price(model, cfg):
    if model in cfg["prices"]["groq"]:
        return cfg["prices"]["groq"][model]
    p = dict(cfg["e1_candidates"][model]["prices"])
    if p.get("cached_input") is None:
        p["cached_input"] = p["input"]
    return p


def _run(r, rm, cfg) -> RunP2:
    p = _price(r["model"], cfg)
    nodisc = r["cost_usd"] + (r.get("cached_input_tokens") or 0) * (p["input"] - p["cached_input"]) / 1e6
    ok = rm["latency_valid"]
    sc = r.get("scores") or {}
    steps, first = prefix(r)
    if first is None:                 # never searched: the prefix is the whole run
        pre_cost = r["cost_usd"]
        pre_lat = rm["latency_ms_remeasured"] / 1000 if ok else float("nan")
        pre_lat_l = r["latency_ms"] / 1000 if ok else float("nan")
    else:
        pre_cost = sum(call_cost(s["model"], s.get("input_tokens") or 0, s.get("output_tokens") or 0,
                                 s.get("reasoning_tokens") or 0, s.get("cached_input_tokens") or 0, cfg)
                       for s in steps if s.get("model"))
        llm = sum(s.get("llm_latency_ms") or 0 for s in steps)
        pre_lat = (llm + rm["step_retrieval_ms_remeasured"][0]) / 1000 if ok else float("nan")
        pre_lat_l = (llm + (first.get("retrieval_ms") or 0)) / 1000 if ok else float("nan")
    return RunP2(answer=(r.get("answer") or "").strip(), em=sc.get("em"), f1=sc.get("f1"),
                 cost=r["cost_usd"], cost_nodisc=nodisc,
                 lat_s=rm["latency_ms_remeasured"] / 1000 if ok else float("nan"),
                 n_searches=r.get("n_searches") or 0, rejected=r.get("n_rejected_calls") or 0,
                 lat_logged=r["latency_ms"] / 1000 if ok else float("nan"),
                 pre_cost=pre_cost, pre_lat=pre_lat, pre_lat_logged=pre_lat_l, rec=r)


def _latest(path, split="val"):
    out = {}
    for r in read_jsonl(path):
        if "cost_usd" in r and r["split"] == split:     # test never kept
            out[(r["qid"], r["model"])] = r
    return out


def _rm(ds, logs, pair, split="val"):
    sfx = "" if pair == "20b" else f"_{pair}"
    out = {}
    for x in read_jsonl(ROOT / "logs" / f"p2_retrieval_remeasured_{ds}_p2{sfx}.jsonl"):
        if x["log"] in logs and x["split"] == split and not x.get("control"):
            out[(x["qid"], x["model"])] = x
    return out


def load_items(ds, cfg, ps, split="val") -> list[Item]:
    small, strong = ps["small"], cfg["models"]["strong"]
    base_logs = [f"p2_main_{ds}_p2.jsonl", f"p2_cache_eval_{ds}_p2.jsonl"]
    recs, rm = {}, {}
    for lg in base_logs:
        recs.update(_latest(ROOT / "logs" / lg, split))
    rm.update(_rm(ds, base_logs, "20b", split))
    if ps["sfx"]:
        recs = {k: v for k, v in recs.items() if k[1] == strong}
        rm = {k: v for k, v in rm.items() if k[1] == strong}
        q_logs = [f"p2_e1full_qwen4_main_{ds}_p2.jsonl", f"p2_e1full_qwen4_cache_eval_{ds}_p2.jsonl"]
        for lg in q_logs:
            recs.update(_latest(ROOT / "logs" / lg, split))
        rm.update(_rm(ds, q_logs, "qwen4", split))
    run = lambda qid, m: _run(recs[(qid, m)], rm[(qid, m)], cfg)
    items = []
    for q in sorted((q for q in load_dataset(f"{ds}_p2")[0] if q.split == split), key=lambda q: q.qid):
        items.append(Item(q.qid, q.question, "original", q.qid, q.qid, q.answer,
                          list(q.answer_aliases), run(q.qid, small), run(q.qid, strong)))
    for it in read_jsonl(ROOT / "data" / f"{ds}_p2" / "cache_eval.jsonl"):
        if it["split"] != split or it["type"] == "near_miss_pair":
            continue
        kind = "paraphrase" if it["type"] == "paraphrase" else "edit"
        items.append(Item(it["id"], it["question"], kind, it["orig_id"],
                          it["orig_id"] if kind == "paraphrase" else it["id"],
                          it.get("gold") or None, list(it.get("gold_aliases") or []),
                          run(it["id"], small), run(it["id"], strong),
                          cosine_to_orig=it["cosine_to_orig"]))
    return items


# ---------------------------------------------------------------- routers (real, timed)
def prepare(items, ds, cfg, ps):
    from src.retrieval import embed
    from src.routing_v2 import FeatureExtractor
    import spacy
    sfx = ps["sfx"]
    res = ROOT / cfg["paths"]["results"]
    summ = json.loads((res / f"p2_router_{ds}{sfx}_summary.json").read_text(encoding="utf-8"))
    r1 = pickle.loads((res / "routers" / f"p2_router_{ds}{sfx}_r1.pkl").read_bytes())["model"]
    r2 = pickle.loads((res / "routers" / f"p2_router_{ds}{sfx}_r2.pkl").read_bytes())["model"]
    F = pickle.loads((ROOT / "data" / "routing_p2" / f"{ds}{sfx}_features.pkl").read_bytes())
    train = load_train(ds, cfg, ps)
    assert F["qid_tr"] == [x["qid"] for x in train]
    y_tr = np.array([x["y"] for x in train])
    k = summ["routers"]["R3"]["k"]
    taus = {n: summ["routers"][n]["tau_r"] for n in ROUTERS}
    fx, ex, cv = FeatureExtractor(f"{ds}_p2"), EntityExtractor(), CorpusView(f"{ds}_p2")
    nlp = spacy.load("en_core_web_sm")
    e0 = embed(["warm up"]); fx(["warm up"]); ex("warm up"); knn_scores(F["E_tr"], y_tr, e0, k)
    for it in items:
        t0 = time.perf_counter(); it.emb = embed([it.text])[0]
        t1 = time.perf_counter(); it.ents = ex(it.text)
        t2 = time.perf_counter()
        it.t_embed_ms, it.t_entity_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3
        it.ph, it.t_noemb = {}, {}
        t0 = time.perf_counter(); it.ph["R1"] = float(r1.predict_proba(fx([it.text]))[0, 1])
        it.t_noemb["R1"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        h = r2_features([{"rec": it.small.rec, "question": it.text}], cv, nlp, it.emb[None, :])
        it.ph["R2"] = float(r2.predict_proba(h)[0, 1])
        it.t_noemb["R2"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); it.ph["R3"] = float(knn_scores(F["E_tr"], y_tr, it.emb[None, :], k)[0])
        it.t_noemb["R3"] = (time.perf_counter() - t0) * 1e3
    uses_emb = {"R1": False, "R2": True, "R3": True}
    return taus, uses_emb, train, F, y_tr


def use_router(items, name, uses_emb):
    for it in items:
        it.p_hat = it.ph[name]
        it.t_router_ms = it.t_noemb[name] + (it.t_embed_ms if uses_emb[name] else 0.0)
        it.t_router_cached_ms = it.t_noemb[name]      # embedding already computed by the cache
        it.r2 = name == "R2"


# ---------------------------------------------------------------- cascade (C5)
def fit_cascade(train, F, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.routing_p2 import fit_calibrated, lr_model
    from sklearn.calibration import CalibratedClassifierCV
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    base = CalibratedClassifierCV(lr_model(seed), method="sigmoid",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    p_oof = cross_val_predict(base, F["H1_tr"], y, cv=cv, method="predict_proba")[:, 1]
    X = np.array([[x["rec"].get("n_searches") or 0,
                   math.log1p(len((x["rec"].get("answer") or "").strip().split())),
                   float((x["rec"].get("n_rejected_calls") or 0) > 0), p]
                  for x, p in zip(train, p_oof)])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=seed)).fit(X, y)
    lr = model[-1]
    return model, {"n_train": len(y), "positive_rate": float(y.mean()), "p_hat_feature": "R1 (out-of-fold)",
                   "coef_standardised": dict(zip(R1P.CASCADE_FEATURES, map(float, lr.coef_[0]))),
                   "intercept": float(lr.intercept_[0])}


# ---------------------------------------------------------------- simulation
@dataclass
class SettingP2(Setting):
    router: str = ""

    def as_dict(self):
        return {**super().as_dict(), "router": self.router}


def simulate(stream, s: SettingP2, verifier=None) -> list[dict]:
    """src.replay.simulate + R2 prefix and no double-counted embedding (PLAN.md 6.2 A1 details)."""
    cache = None
    if s.config in ("C2", "C3", "C4"):
        policy = "raca" if s.config == "C4" else "cache_all"
        if s.policy is not None:
            assert s.config == "C3" and s.policy in ("cache_all", "cache_strong_only")
            policy = s.policy
        cache = SemanticCache(s.tau_c, policy=policy, tau_adm=s.tau_adm if s.config == "C4" else None,
                              entity_check=bool(s.entity), ordinal_check=s.ordinal, verifier=verifier)
    rows = []
    for it in stream:
        row = {"item": it.id, "kind": it.kind, "group": it.group, "has_gold": it.has_gold,
               "hit": False, "false_hit": False, "bypass": False, "entry_model": None,
               "entry_item": None, "sim": float("nan"), "escalated": False, "admission": None,
               "lookup_ms": float("nan"), "bypassed_entry_item": None, "embed_ms": 0.0,
               "entity_ms": 0.0, "router_ms": 0.0, "rejected_by": "", "prefix_cost": 0.0,
               "prefix_lat_s": 0.0}
        over, consulted, hit, v_cost = 0.0, False, None, 0.0
        r_ms = it.t_router_cached_ms if cache is not None else it.t_router_ms
        if cache is not None:
            over += it.t_embed_ms + (it.t_entity_ms if s.entity else 0.0)
            row["embed_ms"], row["entity_ms"] = it.t_embed_ms, (it.t_entity_ms if s.entity else 0.0)
            lk = cache.lookup(it.text, it.emb, it.ents, query_id=it.id)
            over += lk.lookup_ms + lk.verifier_ms
            v_cost = lk.verifier_cost
            row["lookup_ms"], row["rejected_by"], row["sim"] = lk.lookup_ms, ",".join(lk.rejected_by), lk.sim
            if lk.hit:
                hit = lk.entry
                if s.config == "C4" and hit.model_used == "small":
                    over += r_ms
                    row["router_ms"] += r_ms
                    consulted = True
                    if SemanticCache.bypass(hit, it.p_hat, s.tau_r):
                        row["bypass"], row["bypassed_entry_item"] = True, hit.item_id
                        row["bypassed_answer"] = hit.answer
                        hit = None
        if hit is not None:
            row.update(hit=True, served_by="cache", entry_model=hit.model_used, entry_item=hit.item_id,
                       false_hit=hit.meta["group"] != it.group, answer=hit.answer, cost=0.0,
                       cost_nodisc=0.0, lat_s=over / 1000)
        else:
            if s.config in ("C0", "C2"):
                who = "strong"
            elif s.config == "small_only":
                who = "small"
            elif s.config == "oracle":
                who = "small" if it.small.em == 1 else "strong"
            elif s.config == "C5":
                over += it.t_router_ms
                row["router_ms"] += it.t_router_ms
                esc = (not it.small.answer) or it.casc < s.tau_casc
                row["escalated"] = esc
                who = "strong" if esc else "small"
            else:
                if not consulted:
                    over += r_ms
                    row["router_ms"] += r_ms
                    consulted = True
                who = "small" if it.p_hat >= s.tau_r else "strong"
            run = it.small if who == "small" else it.strong
            cost, nod, lat = run.cost, run.cost_nodisc, run.lat_s
            if row["escalated"]:
                cost, nod = it.small.cost + it.strong.cost, it.small.cost + it.strong.cost_nodisc
                lat = it.small.lat_s + it.strong.lat_s
            row.update(served_by=who, answer=run.answer, cost=cost, cost_nodisc=nod, lat_s=lat + over / 1000)
            if cache is not None:
                row["admission"] = cache.add(Entry(
                    question=it.text, embedding=it.emb, answer=run.answer, model_used=who,
                    p_hat=it.p_hat, entities=it.ents, item_id=it.id, meta={"group": it.group}))
        if consulted and it.r2 and row["served_by"] != "small":
            # R2 ran the small model's prefix; it is wasted unless the small model answers
            row["prefix_cost"], row["prefix_lat_s"] = it.small.pre_cost, it.small.pre_lat
            row["cost"] += it.small.pre_cost
            row["cost_nodisc"] += it.small.pre_cost
            row["lat_s"] += it.small.pre_lat
        row["verifier_cost"] = v_cost
        row["cost"] += v_cost
        row["cost_nodisc"] += v_cost
        row["overhead_ms"] = over
        if it.has_gold:
            row["em"], row["f1"] = it.score(row["answer"])
            row["em_c0"] = it.strong.em
        else:
            row["em"] = row["f1"] = row["em_c0"] = float("nan")
        row["category"] = category(row)
        rows.append(row)
    return rows


def run_grid(stream, settings):
    return pd.DataFrame([{**s.as_dict(), **summarise(simulate(stream, s))} for s in settings])


def setting_of(r) -> SettingP2:
    f = lambda v: float(v) if v is not None and not pd.isna(v) else float("nan")
    e = r.entity_check
    return SettingP2(r.config, f(r.tau_r), f(r.tau_c),
                     None if e is None or (isinstance(e, float) and np.isnan(e)) else bool(e),
                     f(r.tau_adm), f(r.tau_casc), router=r.get("router") or "")


class logged_latency:
    """Context: swap re-measured latency for logged latency (sensitivity)."""
    def __init__(self, stream):
        self.runs = [r for it in stream for r in (it.small, it.strong)]

    def __enter__(self):
        for r in self.runs:
            r.lat_s, r.lat_logged = r.lat_logged, r.lat_s
            r.pre_lat, r.pre_lat_logged = r.pre_lat_logged, r.pre_lat

    def __exit__(self, *a):
        self.__enter__()


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hotpotqa", "musique"])
    ap.add_argument("--pair", default="20b", choices=["20b", "qwen4"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    if a.split == "test":
        raise SystemExit("test split is locked (PLAN.md decisions 16/27); thresholds are not locked yet")
    cfg = load_config()
    ds, seed, pair = a.dataset, cfg["seed"], a.pair
    ps = pair_spec(pair, ds, cfg)
    t_start = time.perf_counter()
    stream = stream_order(load_items(ds, cfg, ps), seed)
    pos = {it.id: n for n, it in enumerate(stream)}
    assert all(it.kind == "original" or pos[it.id] > pos[it.orig_id] for it in stream)
    taus, uses_emb, train, F, y_tr = prepare(stream, ds, cfg, ps)
    casc_model, casc_info = fit_cascade(train, F, y_tr, seed)
    X = np.array([R1P.cascade_x(it.small, it.ph["R1"]) for it in stream])
    for it, p in zip(stream, casc_model.predict_proba(X)[:, 1]):
        it.casc = float(p)

    grids, chosen, infeasible, R_grids = {}, {}, [], {}
    use_router(stream, "R1", uses_emb)
    base = {"C0": [SettingP2("C0")], "small_only": [SettingP2("small_only")],
            "oracle": [SettingP2("oracle")],
            "C2": [SettingP2("C2", tau_c=t, entity=e) for t in TAU_C_GRID for e in (False, True)],
            "C5": [SettingP2("C5", tau_casc=t, router="R1") for t in sorted({it.casc for it in stream} | {math.inf})]}
    for kk, v in base.items():
        grids[kk] = run_grid(stream, v)
        print(f"grid {kk}: {len(v)} settings, {time.perf_counter() - t_start:.0f}s", flush=True)
    em_c0 = grids["C0"].EM.iloc[0]
    for n in ROUTERS:
        use_router(stream, n, uses_emb)
        origs = np.array([it.p_hat for it in stream if it.kind == "original"])
        Rg = quantile_grid(origs, [taus[n]])
        R_grids[n] = Rg
        g = {f"C1_{n}": [SettingP2("C1", tau_r=taus[n], router=n)],
             f"C3_{n}": [SettingP2("C3", tau_r=r, tau_c=t, entity=e, router=n)
                         for r in Rg for t in TAU_C_GRID for e in (False, True)],
             f"C4_{n}": [SettingP2("C4", tau_r=r, tau_adm=x, tau_c=t, entity=e, router=n)
                         for r in Rg for x in Rg if x >= r for t in TAU_C_GRID for e in (False, True)],
             f"C1sweep_{n}": [SettingP2("C1", tau_r=r, router=n) for r in Rg]}
        for kk, v in g.items():
            grids[kk] = run_grid(stream, v)
            print(f"grid {kk}: {len(v)} settings, {time.perf_counter() - t_start:.0f}s", flush=True)
    allg = pd.concat([v for kk, v in grids.items() if not kk.startswith("C1sweep")], ignore_index=True)

    for kk in ("C0", "small_only", "oracle"):
        chosen[kk] = grids[kk].iloc[0]
    chosen["C5"] = select(grids["C5"], em_c0)
    cache_grids = {"C2": grids["C2"]}
    for n in ROUTERS:
        chosen[f"C1_{n}"] = grids[f"C1_{n}"].iloc[0]
        cache_grids[f"C3_{n}"] = grids[f"C3_{n}"]
        cache_grids[f"C4_{n}"] = grids[f"C4_{n}"]
        cache_grids[f"C4_strong_admission_{n}"] = grids[f"C4_{n}"][np.isinf(grids[f"C4_{n}"].tau_adm)]
    for kk, g in cache_grids.items():
        within = g[g.EM >= em_c0 - EM_TOL - 1e-12]
        try:
            chosen[kk] = select(g, em_c0, max_false_hits=0)
        except ValueError:
            infeasible.append(kk)
            if within.empty:
                continue
            chosen[kk] = select(g, em_c0, max_false_hits=int(within.n_false_hits.min()))
        if within.empty:
            continue
        chosen[f"{kk}__rule_v1"] = select(g, em_c0)
        ge = g[g.entity_check == True]   # noqa: E712
        if (ge.EM >= em_c0 - EM_TOL - 1e-12).any():
            chosen[f"{kk}__entity_required"] = select(ge, em_c0)
        chosen[f"{kk}__min_false_hits"] = select(g, em_c0, max_false_hits=int(within.n_false_hits.min()))
    if "C2" in chosen:
        c2 = chosen["C2"]
        for n in ROUTERS:
            g3, g4 = grids[f"C3_{n}"], grids[f"C4_{n}"]
            m3 = g3[(g3.tau_r == taus[n]) & (g3.tau_c == c2.tau_c) & (g3.entity_check == c2.entity_check)]
            chosen[f"C3_separate_{n}"] = m3.iloc[0]
            m4 = g4[(g4.tau_r == taus[n]) & (g4.tau_c == c2.tau_c) & (g4.entity_check == c2.entity_check)]
            try:
                chosen[f"C4_separate_{n}"] = select(m4, em_c0, max_false_hits=0)
            except ValueError:
                infeasible.append(f"C4_separate_{n}")
                w4 = m4[m4.EM >= em_c0 - EM_TOL - 1e-12]
                if len(w4):
                    chosen[f"C4_separate_{n}"] = select(m4, em_c0, max_false_hits=int(w4.n_false_hits.min()))

    def sim_chosen(kk, r):
        use_router(stream, r.get("router") or "R1", uses_emb)
        return simulate(stream, setting_of(r))

    rows = {kk: sim_chosen(kk, r) for kk, r in chosen.items()}
    with logged_latency(stream):
        rows_logged = {kk: sim_chosen(kk, r) for kk, r in chosen.items()}

    # random router at each router's C1 share (no prefix cost; plain random reference)
    rng = np.random.default_rng(seed)
    gold = np.array([it.has_gold for it in stream])
    em_s = np.array([it.small.em if it.has_gold else np.nan for it in stream], dtype=float)
    em_b = np.array([it.strong.em if it.has_gold else np.nan for it in stream], dtype=float)
    c_s, c_b = np.array([it.small.cost for it in stream]), np.array([it.strong.cost for it in stream])
    rnd = {}
    for n in ROUTERS:
        use_router(stream, n, uses_emb)
        l_s = np.array([it.small.lat_s + it.t_router_ms / 1e3 for it in stream])
        l_b = np.array([it.strong.lat_s + it.t_router_ms / 1e3 for it in stream])
        k_small = int(round(chosen[f"C1_{n}"].share_small * len(stream)))
        draws = []
        for _ in range(N_RANDOM):
            u = np.zeros(len(stream), bool)
            u[rng.choice(len(stream), k_small, replace=False)] = True
            draws.append({"EM": np.where(u, em_s, em_b)[gold].mean(), "cost_usd": np.where(u, c_s, c_b).sum(),
                          "p95_lat_s": np.nanpercentile(np.where(u, l_s, l_b), 95),
                          "mean_lat_s": np.nanmean(np.where(u, l_s, l_b))})
        r_ = {m: float(np.mean([d[m] for d in draws])) for m in draws[0]}
        r_.update(config="random", router=n, share_small=k_small / len(stream),
                  cost_per_q=r_["cost_usd"] / len(stream),
                  EM_range_2_5_97_5=[float(np.percentile([d["EM"] for d in draws], q)) for q in (2.5, 97.5)])
        rnd[n] = r_

    # tau_adm curve (decision 27 (4)): selected C4 per router, other thresholds fixed
    curve = []
    for n in ROUTERS:
        kk = f"C4_{n}"
        if kk not in chosen:
            continue
        c4 = chosen[kk]
        use_router(stream, n, uses_emb)
        small_p = np.array([it.p_hat for it in stream if it.kind == "original" and it.p_hat >= c4.tau_r])
        grid_adm = sorted({float(c4.tau_r)} | {round(float(np.percentile(small_p, q)), 4)
                                                for q in range(10, 100, 10)} | {math.inf}) if len(small_p) else [math.inf]
        for x in grid_adm:
            s4 = SettingP2("C4", tau_r=float(c4.tau_r), tau_adm=x, tau_c=float(c4.tau_c),
                           entity=bool(c4.entity_check), router=n)
            curve.append({"router": n, "variant": "C4", "tau_adm": x, **summarise(simulate(stream, s4))})
        s3 = SettingP2("C3", tau_r=float(c4.tau_r), tau_c=float(c4.tau_c), entity=bool(c4.entity_check),
                       router=n, policy="cache_strong_only")
        curve.append({"router": n, "variant": "cache_strong_only", "tau_adm": float("nan"),
                      **summarise(simulate(stream, s3))})
    curve = pd.DataFrame(curve)

    # ---- reports
    summ = {}
    for kk, r in chosen.items():
        lg = summarise(rows_logged[kk])
        summ[kk] = {**{c: _plain(v) for c, v in r.items()},
                    "decomposition_vs_C0": decomposition(rows[kk]),
                    "ci95": cluster_boot(rows[kk], rows["C0"], seed),
                    "prefix_cost_usd": float(sum(x["prefix_cost"] for x in rows[kk])),
                    "logged_latency": {"mean_lat_s": lg["mean_lat_s"], "p95_lat_s": lg["p95_lat_s"]}}
        if kk.split("__")[0].startswith(("C2", "C3", "C4")):
            summ[kk]["cosine_bands"] = bands(stream, rows[kk])
    summ["random_same_share_as_C1"] = rnd
    c5 = pd.DataFrame(rows["C5"])
    esc = c5.escalated.to_numpy()
    yg = np.array([it.small.em for it in stream if it.has_gold], dtype=float)
    summ["C5"]["cascade"] = {
        **casc_info,
        "wasted_small_cost_usd": float(sum(it.small.cost for it, e in zip(stream, esc) if e)),
        "cached_token_loss_usd": float(sum(it.strong.cost_nodisc - it.strong.cost for it, e in zip(stream, esc) if e)),
        "ECE_cascade_score": ece(yg, np.array([it.casc for it in stream if it.has_gold])),
        "ECE_router_p_hat": {n: ece(yg, np.array([it.ph[n] for it in stream if it.has_gold])) for n in ROUTERS},
        "n_gold": int(len(yg))}
    c0 = chosen["C0"]
    budget = []
    for bf in B_FACTORS:
        for lf in L_FACTORS:
            B, L = bf * c0.cost_per_q, lf * c0.p95_lat_s
            b = best_under_budget(allg[allg.config != "oracle"], B, L)
            budget.append({"B_factor": bf, "L_factor": lf, "B_usd_per_q": B, "L_s": L,
                           **({} if b is None else {kk: b[kk] for kk in
                              ["config", "router", "tau_r", "tau_c", "entity_check", "tau_adm", "tau_casc",
                               "EM", "cost_per_q", "p95_lat_s", "share_small", "hit_rate", "n_false_hits"]})})
    budget = pd.DataFrame(budget)

    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    tag = f"p2_replay_{ds}_{pair}_val"
    allg.to_csv(res / f"{tag}_grid.csv", index=False)
    budget.to_csv(res / f"{tag}_budget.csv", index=False)
    curve.to_csv(res / f"{tag}_tau_adm_curve.csv", index=False)
    pd.concat([pd.DataFrame(v).assign(config_key=kk) for kk, v in rows.items()]).drop(
        columns=["answer", "bypassed_answer"], errors="ignore").to_csv(res / f"{tag}_items.csv", index=False)
    meta = {"dataset": ds, "pair": pair, "small_model": ps["small"], "split": "val", "test_read": False,
            "decision": "PLAN.md 6.2 A1 + second-pair details (18.12.2026); decisions 24 + 25 (+ addendum)",
            "thresholds_locked": False, "latency": "re-measured retrieval (logged = sensitivity)",
            "n_stream": len(stream), "by_kind": pd.Series([i.kind for i in stream]).value_counts().to_dict(),
            "EM_C0": float(em_c0), "tau_r_C1": taus, "tau_r_grids": R_grids, "tau_c_grid": TAU_C_GRID,
            "overhead_ms_mean": {"embed": float(np.mean([i.t_embed_ms for i in stream])),
                                 "entity": float(np.mean([i.t_entity_ms for i in stream])),
                                 **{f"router_{n}_noemb": float(np.mean([i.t_noemb[n] for i in stream])) for n in ROUTERS}},
            "small_llm_error_items": int(sum(1 for i in stream if str(i.small.rec.get("error") or "").startswith("llm_error"))),
            "latency_invalid_items": {"small": int(sum(np.isnan(i.small.lat_s) for i in stream)),
                                      "strong": int(sum(np.isnan(i.strong.lat_s) for i in stream))},
            "grid_sizes": {kk: len(v) for kk, v in grids.items()},
            "zero_false_hits_infeasible_min_rule_used": infeasible,
            "runtime_s": time.perf_counter() - t_start}
    (res / f"{tag}_selected.json").write_text(json.dumps({"meta": meta, "selected": summ}, indent=2, default=_json),
                                              encoding="utf-8")
    plot(allg, chosen, rnd, ds, pair, figs / f"p2_pareto_{ds}_{pair}_val.png")
    print(json.dumps(meta, indent=1, default=_json))
    cols = ["router", "EM", "F1", "cost_per_q", "p95_lat_s", "share_small", "hit_rate", "n_false_hits",
            "propagated_errors", "tau_r", "tau_c", "entity_check", "tau_adm", "tau_casc"]
    t = pd.DataFrame({kk: {c: v.get(c) for c in cols} for kk, v in summ.items() if kk != "random_same_share_as_C1"}).T
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(t)


def _short(k):
    """C3_R1 -> C3-R1; C4_strong_admission_R2 -> C4s-R2; small_only -> small-only."""
    return {"small_only": "small-only"}.get(k, k.replace("_strong_admission", "s").replace("_", "-"))


def _place_labels(ax, pts, x):
    """Callout column right of the plot: points closer than ~1.2% of both axis ranges share one
    label; labels keep their points' vertical order and are spread apart (1-D, min gap), each
    joined to its point by a thin leader line."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    fx = lambda v: (v - x0) / (x1 - x0)
    fy = lambda v: (v - y0) / (y1 - y0)
    groups = []
    for _, r in pts.sort_values("EM", ascending=False).iterrows():
        px, py = fx(float(r[x])), fy(float(r.EM))
        for g in groups:
            if abs(g["x"] - px) < 0.012 and abs(g["y"] - py) < 0.012:
                g["labs"].append(_short(r.label))
                break
        else:
            groups.append({"x": px, "y": py, "labs": [_short(r.label)], "dx": float(r[x]), "dy": float(r.EM)})
    for g in groups:
        parts, line, out = g["labs"], "", []
        for w in parts:
            if line and len(line) + len(w) + 2 > 22:
                out.append(line + ",")
                line = w
            else:
                line = f"{line}, {w}" if line else w
        g["txt"] = "\n".join(out + [line])
        g["h"] = 0.034 * (len(out) + 1)
    groups.sort(key=lambda g: -g["y"])            # top to bottom
    pos, prev = [], 1.0 + 1e9
    for g in groups:                              # downward pass: no overlap
        t = min(g["y"], prev - g["h"] / 2 - 0.006) if pos else g["y"]
        pos.append(t)
        prev = t - g["h"] / 2
    over = (pos[-1] - groups[-1]["h"] / 2) if pos else 0.0
    if over < 0:                                  # pushed below the axis: shift up, re-pass upward
        pos[-1] -= over
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = max(pos[k], pos[k + 1] + (groups[k]["h"] + groups[k + 1]["h"]) / 2 + 0.006)
    for g, t in zip(groups, pos):
        ax.annotate(g["txt"], (g["dx"], g["dy"]), xytext=(1.03, t), textcoords="axes fraction",
                    fontsize=6.5, color="#191919", va="center", ha="left", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#a0a0a0", lw=0.5, shrinkA=1, shrinkB=3,
                                    connectionstyle="arc,angleA=180,angleB=0,armA=6,armB=0,rad=0"))


def plot(allg, chosen, rnd, ds, pair, path, split="val"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRIDC, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    main_keys = [kk for kk in chosen if "__" not in kk and "separate" not in kk and "strong_admission" not in kk]
    pts = pd.DataFrame([{"label": kk, "EM": float(chosen[kk].EM), "cost_per_q": float(chosen[kk].cost_per_q),
                         "p95_lat_s": float(chosen[kk].p95_lat_s)} for kk in main_keys])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, x, xl in ((axes[0], "cost_per_q", "Cost per question (USD)"), (axes[1], "p95_lat_s", "P95 latency (s)")):
        if allg is not None:
            ax.scatter(allg[x], allg.EM, s=5, color="#c9c9c9", label="grid settings (val)", zorder=1)
            fr = R1P.pareto(pd.concat([allg[[x, "EM"]], pts[[x, "EM"]]], ignore_index=True), x)
            ax.plot(fr[x], fr.EM, color=BLUE, lw=2, marker="o", ms=3, label="Pareto frontier", zorder=2)
            h = fr[fr.on_hull]
            ax.plot(h[x], h.EM, color=ORANGE, lw=1.5, ls="--", label="convex hull", zorder=2)
        ax.scatter(pts[x], pts.EM, s=36, color=INK, edgecolor="white", linewidth=1.5, zorder=3,
                   label="selected (locked) settings")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(xl, color=INK2, fontsize=9)
        ax.set_ylabel(f"EM ({split} stream)", color=INK2, fontsize=9)
    hh, lab = axes[0].get_legend_handles_labels()
    fig.legend(hh, lab, loc="lower center", ncol=4, frameon=False, fontsize=8)
    small = "gpt-oss-20b" if pair == "20b" else "Qwen4-35B-A3B"
    what = "validation stream" if split == "val" else "test stream, locked settings only"
    fig.suptitle(f"{ds} (Phase 2), 120b + {small}: cost/latency vs. EM, {what}", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.17, top=0.9, wspace=0.5)
    for ax, x in ((axes[0], "cost_per_q"), (axes[1], "p95_lat_s")):
        _place_labels(ax, pts, x)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
