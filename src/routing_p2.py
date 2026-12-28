"""Phase 2 routers: learning curve (A2) and three routers R1/R2/R3 (A3). API-free.

  python -m src.routing_p2 hotpotqa
  python -m src.routing_p2 musique
  python -m src.routing_p2 <ds> --pair qwen4   # second pair 120b + Qwen4 (PLAN.md 6.2,
                                               # A1 + second pair details, 18.12.2026)

Pre-registered in PLAN.md 6.2 ("A2/A3 uygulama ayrintilari", 17.12.2026, before val was
looked at). Train = 5,000 Phase 2 train questions (20b runs only, label 20b EM == 1);
val = Phase 2 val originals (300). Test records are skipped while reading (decision 16/27);
test AUCs come later, after thresholds are locked.

Val latency uses the re-measured retrieval time (latency_ms_remeasured, registered deviation
17.12.2026); the same tables with logged latency are written as a sensitivity analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, load_config
from src.cost import call_cost
from src.data import load_corpus
from src.logging_utils import read_jsonl
from src.retrieval import cached_embeddings, embed
from src.routing import EM_TOLERANCE, N_BOOT, boot_auc
from src.routing_v2 import FEATURE_NAMES as R1_FEATURES, FeatureExtractor

PARTS = 6
SIZES = (120, 500, 1000, 2000)
CURVE_SEEDS = (42, 43, 44, 45, 46)
R1_C = 0.01
K_GRID = (5, 10, 20, 50, 100, 200)
R2_FEATURES = ["query_q_sim", "psg_sim_max", "psg_sim_mean", "entity_coverage", "title_diversity",
               "rrf_entropy", "rrf_margin12", "reasoning_tokens_log1p", "prefix_rejected", "no_search"]
CACHE_DIR = ROOT / "data" / "routing_p2"
QWEN = "qwen/qwen4-35b-a3b"


def pair_spec(pair, ds, cfg):
    """Small model and its logs for a pair; the strong model is always 120b (p2_main)."""
    if pair == "20b":
        return {"small": cfg["models"]["small"], "train_log": lambda k: f"p2_train_{ds}_p2t{k}.jsonl",
                "val_log": f"p2_main_{ds}_p2.jsonl", "rm_pair": "20b", "sfx": "", "label": "20b EM == 1"}
    return {"small": QWEN, "train_log": lambda k: f"p2_e1full_qwen4_train_{ds}_p2t{k}.jsonl",
            "val_log": f"p2_e1full_qwen4_main_{ds}_p2.jsonl", "rm_pair": "qwen4", "sfx": "_qwen4",
            "label": "Qwen4 EM == 1"}


# ---------------------------------------------------------------- data
def _latest(path, keep):
    out = {}
    for r in read_jsonl(path):
        if "cost_usd" in r and keep(r):
            out[(r["qid"], r["model"])] = r
    return out


def load_train(ds, cfg, ps):
    small = ps["small"]
    rows = []
    for k in range(1, PARTS + 1):
        recs = _latest(ROOT / "logs" / ps["train_log"](k), lambda r: r["split"] == "train")
        assert all(m == small for _, m in recs), "train must be the pair's small model only"
        for (qid, _), r in sorted(recs.items()):
            rows.append({"qid": qid, "part": f"{ds}_p2t{k}", "question": r["question"],
                         "y": int(r["scores"]["em"] == 1), "rec": r})
    assert len(rows) == 5000, len(rows)
    return rows


def _remeasured(ds, log, pair="20b"):
    out = {}
    sfx = "" if pair == "20b" else f"_{pair}"
    for x in read_jsonl(ROOT / "logs" / f"p2_retrieval_remeasured_{ds}_p2{sfx}.jsonl"):
        if x["log"] == log and x["split"] == "val" and not x.get("control"):
            out[(x["qid"], x["model"])] = x
    return out


def load_val(ds, cfg, ps):
    small, strong = ps["small"], cfg["models"]["strong"]
    log = f"p2_main_{ds}_p2.jsonl"
    recs = _latest(ROOT / "logs" / log, lambda r: r["split"] == "val")   # test never kept
    rm = _remeasured(ds, log)
    if ps["val_log"] != log:
        recs = {k: v for k, v in recs.items() if k[1] == strong}
        recs.update(_latest(ROOT / "logs" / ps["val_log"], lambda r: r["split"] == "val"))
        rm = {k: v for k, v in rm.items() if k[1] == strong}
        rm.update(_remeasured(ds, ps["val_log"], ps["rm_pair"]))
    rows = []
    for qid in sorted({q for q, _ in recs}):
        s, b = recs[(qid, small)], recs[(qid, strong)]
        ms, mb = rm[(qid, small)], rm[(qid, strong)]
        rows.append({"qid": qid, "question": s["question"], "qtype": s.get("qtype"),
                     "y": int(s["scores"]["em"] == 1),
                     "em_s": s["scores"]["em"], "f1_s": s["scores"]["f1"],
                     "em_b": b["scores"]["em"], "f1_b": b["scores"]["f1"],
                     "cost_s": s["cost_usd"], "cost_b": b["cost_usd"],
                     "lat_s": ms["latency_ms_remeasured"] / 1000 if ms["latency_valid"] else np.nan,
                     "lat_b": mb["latency_ms_remeasured"] / 1000 if mb["latency_valid"] else np.nan,
                     "lat_s_logged": s["latency_ms"] / 1000 if ms["latency_valid"] else np.nan,
                     "lat_b_logged": b["latency_ms"] / 1000 if mb["latency_valid"] else np.nan,
                     "rec": s, "step_ret_rm": ms["step_retrieval_ms_remeasured"],
                     "lat_valid_s": ms["latency_valid"]})
    assert len(rows) == 300, len(rows)
    return rows


# ---------------------------------------------------------------- features
def _search_steps(r):
    return [s for s in r["steps"] if s.get("type") == "search" and s.get("retrieved_ids")]


def prefix(r):
    """Steps up to and including the first search step; whole run if 20b never searched."""
    for i, s in enumerate(r["steps"]):
        if s.get("type") == "search" and s.get("retrieved_ids"):
            return r["steps"][: i + 1], s
    return r["steps"], None


class CorpusView:
    def __init__(self, name):
        corpus = load_corpus(name)
        self.idx = {p.doc_id: i for i, p in enumerate(corpus)}
        self.corpus = corpus
        self.emb = cached_embeddings(name, corpus)


def r2_features(rows, cv: CorpusView, nlp, q_emb):
    firsts = [prefix(x["rec"])[1] for x in rows]
    queries = [f["query"] if f else "" for f in firsts]
    qq = embed(queries)
    out = []
    for x, f, qe, qv in zip(rows, firsts, q_emb, qq):
        steps, _ = prefix(x["rec"])
        rejected = float(any(s.get("type") == "invalid" or s.get("error_type") for s in steps))
        reas = math.log1p(x["rec"]["steps"][0].get("reasoning_tokens") or 0) if x["rec"]["steps"] else 0.0
        if f is None:
            out.append([0, 0, 0, 0, 0, 0, 0, reas, rejected, 1.0])
            continue
        ids = [i for i in f["retrieved_ids"] if i in cv.idx]
        P = cv.emb[[cv.idx[i] for i in ids]]
        sims = P @ qe
        paras = [cv.corpus[cv.idx[i]] for i in ids]
        blob = " ".join(f"{p.title} {p.text}" for p in paras).lower()
        ents = {e.text.lower() for e in nlp(x["question"]).ents}
        cov = sum(e in blob for e in ents) / len(ents) if ents else 1.0
        sc = np.asarray(f.get("scores") or [1.0], dtype=float)
        p = sc / sc.sum()
        ent = float(-(p * np.log(p)).sum())
        out.append([float(qv @ qe), float(sims.max()), float(sims.mean()), cov,
                    len({p.title for p in paras}) / max(len(paras), 1), ent,
                    float(sc[0] - sc[1]) if len(sc) > 1 else 0.0, reas, rejected, 0.0])
    return np.array(out, dtype=float)


def r2_prefix_cost_lat(x, cfg):
    """Extra cost/latency when R2 sends a question to the strong model after the 20b prefix."""
    steps, first = prefix(x["rec"])
    if first is None:
        return x["cost_s"], x["lat_s"], x["lat_s_logged"]
    cost = sum(call_cost(s["model"], s.get("input_tokens") or 0, s.get("output_tokens") or 0,
                         s.get("reasoning_tokens") or 0, s.get("cached_input_tokens") or 0, cfg)
               for s in steps if s.get("model"))
    llm = sum(s.get("llm_latency_ms") or 0 for s in steps)
    ok = x["lat_valid_s"]
    lat = (llm + x["step_ret_rm"][0]) / 1000 if ok else np.nan
    lat_logged = (llm + (first.get("retrieval_ms") or 0)) / 1000 if ok else np.nan
    return cost, lat, lat_logged


def build_features(ds, cfg, train, val, ps=None):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sfx = ps["sfx"] if ps else ""
    path = CACHE_DIR / f"{ds}{sfx}_features.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    import spacy
    nlp = spacy.load("en_core_web_sm")
    if sfx:   # second pair: E and R1 features depend on the question and corpus only -> reuse
        base = pickle.loads((CACHE_DIR / f"{ds}_features.pkl").read_bytes())
        assert base["qid_tr"] == [x["qid"] for x in train] and base["qid_va"] == [x["qid"] for x in val]
        H2_tr = np.zeros((len(train), len(R2_FEATURES)))
        for k in range(1, PARTS + 1):
            name = f"{ds}_p2t{k}"
            ix = [i for i, x in enumerate(train) if x["part"] == name]
            H2_tr[ix] = r2_features([train[i] for i in ix], CorpusView(name), nlp, base["E_tr"][ix])
            print(f"R2 features {name}: {len(ix)}", flush=True)
        H2_va = r2_features(val, CorpusView(f"{ds}_p2"), nlp, base["E_va"])
        feats = {**base, "H2_tr": H2_tr, "H2_va": H2_va}
        path.write_bytes(pickle.dumps(feats))
        return feats
    E_tr = embed([x["question"] for x in train])
    E_va = embed([x["question"] for x in val])
    H1_tr = np.zeros((len(train), len(R1_FEATURES)))
    H2_tr = np.zeros((len(train), len(R2_FEATURES)))
    for k in range(1, PARTS + 1):
        name = f"{ds}_p2t{k}"
        ix = [i for i, x in enumerate(train) if x["part"] == name]
        fx = FeatureExtractor(name)
        H1_tr[ix] = fx([train[i]["question"] for i in ix])
        H2_tr[ix] = r2_features([train[i] for i in ix], CorpusView(name), nlp, E_tr[ix])
        del fx
        print(f"features {name}: {len(ix)}", flush=True)
    fx = FeatureExtractor(f"{ds}_p2")
    H1_va = fx(val_q := [x["question"] for x in val])
    H2_va = r2_features(val, CorpusView(f"{ds}_p2"), nlp, E_va)
    feats = {"E_tr": E_tr, "E_va": E_va, "H1_tr": H1_tr, "H1_va": H1_va, "H2_tr": H2_tr, "H2_va": H2_va,
             "qid_tr": [x["qid"] for x in train], "qid_va": [x["qid"] for x in val]}
    path.write_bytes(pickle.dumps(feats))
    return feats


# ---------------------------------------------------------------- models
def lr_model(seed):
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=R1_C, max_iter=5000, random_state=seed))])


def fit_calibrated(X, y, seed):
    m = CalibratedClassifierCV(lr_model(seed), method="sigmoid",
                               cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return m.fit(X, y)


def knn_scores(E_ref, y_ref, E_q, k, exclude_self=False):
    S = E_q @ E_ref.T
    if exclude_self:
        np.fill_diagonal(S, -np.inf)
    nn = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return y_ref[nn].mean(axis=1)


def choose_k(E, y, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    res = []
    for k in K_GRID:
        aucs = [roc_auc_score(y[te], knn_scores(E[tr], y[tr], E[te], k)) for tr, te in cv.split(E, y)]
        res.append({"k": k, "cv_auc_mean": float(np.mean(aucs)), "cv_auc_sd": float(np.std(aucs))})
    best = sorted(res, key=lambda d: (-round(d["cv_auc_mean"], 12), d["k"]))[0]
    return best["k"], res


# ---------------------------------------------------------------- evaluation on val
def outcome(va, use_small, cost_b, lat_b):
    u = np.asarray(use_small, bool)
    em = np.where(u, va["em_s"], va["em_b"])
    lat = np.where(u, va["lat_s"], lat_b)
    return {"share_small": float(u.mean()), "EM": float(em.mean()),
            "F1": float(np.where(u, va["f1_s"], va["f1_b"]).mean()),
            "cost_usd": float(np.where(u, va["cost_s"], cost_b).sum()),
            "mean_latency_s": float(np.nanmean(lat)), "p95_latency_s": float(np.nanpercentile(lat, 95))}


def sweep(va, score, cost_b, lat_b):
    taus = np.concatenate([np.unique(score)[::-1], [np.inf]])
    return pd.DataFrame([{"tau": float(t), **outcome(va, score >= t, cost_b, lat_b)} for t in taus])


def select(sw, em_c0):
    ok = sw[sw["EM"] >= em_c0 - EM_TOLERANCE - 1e-12]
    return ok.sort_values(["cost_usd", "EM", "tau"], ascending=[True, False, False]).iloc[0]


def evaluate(va, p, rng, cost_b=None, lat_b=None):
    cost_b = va["cost_b"] if cost_b is None else cost_b
    lat_b = va["lat_b"] if lat_b is None else lat_b
    c0 = outcome(va, np.zeros(len(va["y"])), va["cost_b"], va["lat_b"])
    sw = sweep(va, p, cost_b, lat_b)
    ch = select(sw, c0["EM"])
    return {"val_AUC_CI": boot_auc(va["y"], p, rng), "tau_r": float(ch["tau"]),
            "C1": {k: float(v) for k, v in ch.items() if k != "tau"}}, sw


def random_same_share(va, share, rng, n=N_BOOT):
    k = int(round(share * len(va["y"])))
    ds = []
    for _ in range(n):
        u = np.zeros(len(va["y"]), bool)
        u[rng.choice(len(va["y"]), k, replace=False)] = True
        ds.append(outcome(va, u, va["cost_b"], va["lat_b"]))
    return {m: float(np.mean([d[m] for d in ds])) for m in ds[0]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hotpotqa", "musique"])
    ap.add_argument("--pair", default="20b", choices=["20b", "qwen4"])
    args = ap.parse_args()
    ds = args.dataset
    cfg = load_config()
    ps = pair_spec(args.pair, ds, cfg)
    sfx = ps["sfx"]
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    train, val = load_train(ds, cfg, ps), load_val(ds, cfg, ps)
    n_err_tr = sum(str(x["rec"].get("error") or "").startswith("llm_error") for x in train)
    n_err_va = sum(str(x["rec"].get("error") or "").startswith("llm_error") for x in val)
    F = build_features(ds, cfg, train, val, ps)
    assert F["qid_tr"] == [x["qid"] for x in train] and F["qid_va"] == [x["qid"] for x in val]
    y_tr = np.array([x["y"] for x in train])
    va = {c: np.array([x[c] for x in val], dtype=float) for c in
          ("y", "em_s", "f1_s", "em_b", "f1_b", "cost_s", "cost_b", "lat_s", "lat_b",
           "lat_s_logged", "lat_b_logged")}
    va["y"] = va["y"].astype(int)
    va_logged = {**va, "lat_s": va["lat_s_logged"], "lat_b": va["lat_b_logged"]}

    refs = {"strong_only_C0": outcome(va, np.zeros(300), va["cost_b"], va["lat_b"]),
            "small_only": outcome(va, np.ones(300), va["cost_b"], va["lat_b"]),
            "oracle": outcome(va, va["em_s"] == 1, va["cost_b"], va["lat_b"])}

    # ---- A2 learning curve (R1 spec fixed)
    curve = []
    for size in SIZES + (5000,):
        for s in (CURVE_SEEDS if size < 5000 else (seed,)):
            idx = np.random.default_rng(s).permutation(5000)[:size] if size < 5000 else np.arange(5000)
            m = fit_calibrated(F["H1_tr"][idx], y_tr[idx], s)
            p = m.predict_proba(F["H1_va"])[:, 1]
            ev, _ = evaluate(va, p, np.random.default_rng(seed))
            curve.append({"size": size, "rep_seed": s, "train_pos_rate": float(y_tr[idx].mean()),
                          "val_auc": ev["val_AUC_CI"][0], "auc_ci_lo": ev["val_AUC_CI"][1],
                          "auc_ci_hi": ev["val_AUC_CI"][2], "tau_r": ev["tau_r"],
                          **{f"C1_{k}": v for k, v in ev["C1"].items()}})
            print(f"curve size {size} seed {s}: val AUC {ev['val_AUC_CI'][0]:.3f}", flush=True)
    curve = pd.DataFrame(curve)
    agg = curve.groupby("size").agg(val_auc_mean=("val_auc", "mean"), val_auc_sd=("val_auc", "std"),
                                    C1_EM_mean=("C1_EM", "mean"), C1_cost_mean=("C1_cost_usd", "mean"),
                                    C1_share_small_mean=("C1_share_small", "mean")).reset_index()
    gain = float(agg.set_index("size").loc[5000, "val_auc_mean"] - agg.set_index("size").loc[2000, "val_auc_mean"])

    # ---- A3 routers on 5,000
    r1 = fit_calibrated(F["H1_tr"], y_tr, seed)
    r2 = fit_calibrated(F["H2_tr"], y_tr, seed)
    k, k_cv = choose_k(F["E_tr"], y_tr, seed)
    p = {"R1": r1.predict_proba(F["H1_va"])[:, 1], "R2": r2.predict_proba(F["H2_va"])[:, 1],
         "R3": knn_scores(F["E_tr"], y_tr, F["E_va"], k)}
    pre = np.array([r2_prefix_cost_lat(x, cfg) for x in val], dtype=float)
    extra = {"R1": (va["cost_b"], va["lat_b"], va["lat_b_logged"]),
             "R2": (va["cost_b"] + pre[:, 0], va["lat_b"] + pre[:, 1], va["lat_b_logged"] + pre[:, 2]),
             "R3": (va["cost_b"], va["lat_b"], va["lat_b_logged"])}
    routers, sweeps = {}, []
    for name in ("R1", "R2", "R3"):
        cb, lb, lbl = extra[name]
        ev, sw = evaluate(va, p[name], np.random.default_rng(seed), cb, lb)
        ev_l, _ = evaluate(va_logged, p[name], np.random.default_rng(seed), cb, lbl)
        ev["C1_logged_latency"] = ev_l["C1"]
        ev["random_same_share"] = random_same_share(va, ev["C1"]["share_small"], rng)
        routers[name] = ev
        sweeps.append(sw.assign(router=name))
    routers["R2"]["prefix_cost_usd_mean"] = float(pre[:, 0].mean())
    routers["R2"]["prefix_latency_s_mean"] = float(np.nanmean(pre[:, 1]))
    routers["R3"]["k"], routers["R3"]["k_cv"] = k, k_cv

    # ---- overhead (ms per question, first 50 val questions)
    import spacy
    nlp = spacy.load("en_core_web_sm")
    fx = FeatureExtractor(f"{ds}_p2")
    cvw = CorpusView(f"{ds}_p2")
    ov = {"R1": [], "R2": [], "R3": []}
    for i, x in enumerate(val[:50]):
        t0 = time.perf_counter(); r1.predict_proba(fx([x["question"]])); ov["R1"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        e = embed([x["question"]]); r2.predict_proba(r2_features([x], cvw, nlp, e))
        ov["R2"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); knn_scores(F["E_tr"], y_tr, embed([x["question"]]), k); ov["R3"].append(time.perf_counter() - t0)
    info = {"R1": "question text features + one hybrid search score stats (no LLM)",
            "R2": f"{args.pair} first-search prefix: query, top-3 passage content, ranking uncertainty, reasoning length",
            "R3": "MiniLM question embedding, kNN over 5,000 train labels"}
    for n in routers:
        routers[n]["overhead_ms_mean"] = float(np.mean(ov[n]) * 1000)
        routers[n]["information"] = info[n]

    res = ROOT / cfg["paths"]["results"]
    (res / "routers").mkdir(exist_ok=True)
    for n, m in (("r1", r1), ("r2", r2)):
        with open(res / "routers" / f"p2_router_{ds}{sfx}_{n}.pkl", "wb") as f:
            pickle.dump({"model": m, "features": R1_FEATURES if n == "r1" else R2_FEATURES,
                         "C": R1_C, "calibration": "sigmoid, 5-fold", "label": ps["label"],
                         "trained_on": F["qid_tr"], "date": str(date.today())}, f)
    curve.to_csv(res / f"p2_router_{ds}{sfx}_curve.csv", index=False)
    pd.concat(sweeps).to_csv(res / f"p2_router_{ds}{sfx}_val_sweep.csv", index=False)
    summ = {"dataset": ds, "pair": args.pair, "small_model": ps["small"], "label": ps["label"],
            "llm_error_jobs_train_label0": n_err_tr, "llm_error_jobs_val": n_err_va,
            "test_split_read": False, "decision": "PLAN.md 6.2 A2/A3 (17.12.2026)"
            + ("" if args.pair == "20b" else " + second-pair details (18.12.2026)"),
            "n_train": 5000, "train_pos_rate": float(y_tr.mean()), "n_val": 300,
            "val_pos_rate": float(va["y"].mean()), "latency": "re-measured retrieval (logged = sensitivity)",
            "curve": agg.to_dict(orient="records"),
            "extension_rule": ({"auc5000_minus_mean_auc2000": gain, "threshold": 0.01,
                                "recommend_10k": bool(gain >= 0.01)} if args.pair == "20b" else
                               {"auc5000_minus_mean_auc2000": gain, "not_applicable": "second pair"}),
            "routers": routers, "references_val": refs}
    (res / f"p2_router_{ds}{sfx}_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "routers"}, indent=1))
    for n, r in routers.items():
        print(n, "AUC", [round(a, 3) for a in r["val_AUC_CI"]], "tau", round(r["tau_r"], 4),
              {k: round(v, 4) for k, v in r["C1"].items()}, "overhead ms", round(r["overhead_ms_mean"], 1))


if __name__ == "__main__":
    main()
