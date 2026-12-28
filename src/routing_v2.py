"""Single pre-registered router improvement round (PLAN.md decision 20).

  python -m src.routing_v2 hotpotqa
  python -m src.routing_v2 musique

Features (fixed before running): word and character length; spaCy en_core_web_sm entity
count; comparison cue count + flag (COMPARISON_WORDS); one hybrid search with the question
itself (k=3, rag-v2 retriever): top RRF score, RRF gap 1st-3rd, top dense cosine, dense gap
1st-3rd. Variants: A = these 9 features, B = MiniLM embedding + these 9 features.
LogisticRegression, C in C_GRID. Selection ONLY on router_train: 5-fold stratified CV
(seed 42), mean AUC; ties -> variant A, then smaller C. The decision-19 router (embedding
only) is reported as a CV reference, not a candidate. The chosen model is Platt-calibrated
(sigmoid, 5-fold CalibratedClassifierCV) on router_train, then looked at ONCE on val (AUC,
Brier, calibration, tau_r by the decision-19 rule). Whatever the result, this router is
final. Test records are skipped while reading the log (decision 16).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, load_config
from src.retrieval import HybridRetriever, embed
from src.routing import (C_GRID, N_BOOT, boot_auc, calibration, load_pairs, outcome,
                         plot_calibration, plot_cost_em, select, sweep)

COMPARISON_WORDS = {
    "or", "both", "same", "either", "neither", "than", "more", "less", "older", "younger",
    "earlier", "later", "first", "last", "larger", "smaller", "higher", "lower", "longer",
    "shorter", "bigger", "greater", "fewer", "most", "least",
}
FEATURE_NAMES = ["n_words", "n_chars", "n_entities", "n_comparison_words", "has_comparison",
                 "rrf_top", "rrf_gap13", "dense_top", "dense_gap13"]   # 9, as pre-registered


class FeatureExtractor:
    def __init__(self, dataset: str):
        import spacy
        self.nlp = spacy.load("en_core_web_sm")
        self.retriever = HybridRetriever.for_dataset(dataset)

    def __call__(self, questions: list[str]) -> np.ndarray:
        rows = []
        for q in questions:
            words = q.replace("?", " ").replace(",", " ").split()
            low = [w.lower().strip(".'\"") for w in words]
            n_cmp = sum(w in COMPARISON_WORDS for w in low)
            res = self.retriever.search(q, k=3, mode="hybrid")
            rrf = [r["score"] for r in res] or [0.0]
            den = [r["dense_sim"] for r in res] or [0.0]
            rows.append([
                len(words), len(q), len(self.nlp(q).ents), n_cmp, float(n_cmp > 0),
                rrf[0], rrf[0] - rrf[-1], den[0], den[0] - den[-1],
            ])
        return np.array(rows, dtype=float)


def make_model(variant: str, C: float, n_emb: int, seed: int) -> Pipeline:
    n_hand = len(FEATURE_NAMES)
    if variant == "A":
        pre = ColumnTransformer([("hand", StandardScaler(), list(range(n_hand)))])
    else:
        pre = ColumnTransformer([("emb", "passthrough", list(range(n_emb))),
                                 ("hand", StandardScaler(), list(range(n_emb, n_emb + n_hand)))])
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(C=C, max_iter=5000, random_state=seed))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    df = load_pairs(args.dataset, cfg)
    tr = df[df.split == "router_train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    y_tr = (tr["em_s"] == 1).astype(int).to_numpy()
    y_va = (va["em_s"] == 1).astype(int).to_numpy()

    fx = FeatureExtractor(args.dataset)
    E_tr, E_va = embed(tr["question"].tolist()), embed(va["question"].tolist())
    H_tr, H_va = fx(tr["question"].tolist()), fx(va["question"].tolist())
    n_emb = E_tr.shape[1]
    X = {"A": (H_tr, H_va), "B": (np.hstack([E_tr, H_tr]), np.hstack([E_va, H_va]))}

    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    grid = []
    for variant in ("A", "B"):
        for C in C_GRID:
            auc = cross_val_score(make_model(variant, C, n_emb, seed), X[variant][0], y_tr,
                                  cv=cv, scoring="roc_auc")
            grid.append({"variant": variant, "C": C, "cv_auc_mean": float(auc.mean()),
                         "cv_auc_sd": float(auc.std())})
    ref = []
    for C in C_GRID:   # decision-19 router (embedding only): reference, not a candidate
        auc = cross_val_score(LogisticRegression(C=C, max_iter=5000, random_state=seed),
                              E_tr, y_tr, cv=cv, scoring="roc_auc")
        ref.append({"variant": "embedding_only (decision 19)", "C": C,
                    "cv_auc_mean": float(auc.mean()), "cv_auc_sd": float(auc.std())})
    g = pd.DataFrame(grid)
    best = g.sort_values(["cv_auc_mean", "variant", "C"], ascending=[False, True, True]).iloc[0]
    variant, C = best["variant"], float(best["C"])

    model = CalibratedClassifierCV(make_model(variant, C, n_emb, seed), method="sigmoid", cv=cv)
    model.fit(X[variant][0], y_tr)

    # ---- the single look at val ----
    p_va = model.predict_proba(X[variant][1])[:, 1]
    auc_va = boot_auc(y_va, p_va, rng)
    cal = calibration(y_va, p_va)
    sw = sweep(va, p_va, "learned_v2")
    n_tok = va["question"].str.split().str.len().to_numpy().astype(float)
    sw_len = sweep(va, -n_tok, "length")
    refs = {"strong_only": outcome(va, np.zeros(len(va))),
            "small_only": outcome(va, np.ones(len(va))),
            "oracle": outcome(va, (va["em_s"] == 1).to_numpy())}
    chosen = select(sw, refs["strong_only"]["EM"])
    k = int(round(chosen["share_small"] * len(va)))
    draws = []
    for _ in range(N_BOOT):
        u = np.zeros(len(va))
        u[rng.choice(len(va), k, replace=False)] = 1
        draws.append(outcome(va, u))
    refs["random_same_share"] = {m: float(np.mean([d[m] for d in draws])) for m in draws[0]}
    rnd = []
    for share in np.linspace(0, 1, 21):
        kk = int(round(share * len(va)))
        ds = []
        for _ in range(200):
            u = np.zeros(len(va))
            u[rng.choice(len(va), kk, replace=False)] = 1
            ds.append(outcome(va, u))
        rnd.append({m: float(np.mean([d[m] for d in ds])) for m in ds[0]})
    rnd = pd.DataFrame(rnd)

    # overhead per question at inference: features (spaCy + one search) + embed + predict
    t = []
    for q in va["question"].tolist()[:50]:
        t0 = time.perf_counter()
        h = fx([q])
        x = h if variant == "A" else np.hstack([embed([q]), h])
        model.predict_proba(x)
        t.append((time.perf_counter() - t0) * 1000)

    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    with open(res / "routers" / f"router_{args.dataset}_v2.pkl", "wb") as f:
        pickle.dump({"model": model, "variant": variant, "C": C, "features": FEATURE_NAMES,
                     "comparison_words": sorted(COMPARISON_WORDS),
                     "uses_embedding": variant == "B", "calibration": "sigmoid, 5-fold CV",
                     "label": "small model EM == 1",
                     "embedding_model": cfg["retrieval"]["embedding_model"],
                     "embedding_revision": cfg["retrieval"]["embedding_revision"],
                     "trained_on": tr["qid"].tolist(), "date": str(date.today())}, f)
    pd.concat([g, pd.DataFrame(ref)]).to_csv(res / f"router_{args.dataset}_v2_cv.csv", index=False)
    sw.to_csv(res / f"router_{args.dataset}_v2_val_sweep.csv", index=False)
    pd.DataFrame(np.vstack([H_tr, H_va]), columns=FEATURE_NAMES).assign(
        qid=list(tr["qid"]) + list(va["qid"]), split=["router_train"] * len(tr) + ["val"] * len(va)
    ).to_csv(res / f"router_{args.dataset}_v2_features.csv", index=False)
    summary = {
        "dataset": args.dataset, "test_split_read": False, "decision": "PLAN.md 20",
        "cv_grid": grid, "cv_reference_embedding_only": ref,
        "chosen": {"variant": variant, "C": C, "cv_auc_mean": float(best["cv_auc_mean"])},
        "val_AUC_CI": auc_va, "val_brier": float(brier_score_loss(y_va, p_va)),
        "val_p_hat_range": [float(p_va.min()), float(p_va.max())],
        "val_calibration": cal, "router_overhead_ms_mean": float(np.mean(t)),
        "chosen_tau": chosen.to_dict(), "references_val": refs,
    }
    (res / f"router_{args.dataset}_v2_summary.json").write_text(json.dumps(summary, indent=2),
                                                                 encoding="utf-8")
    plot_calibration(cal, f"{args.dataset} (v2)", auc_va,
                     figs / f"router_calibration_{args.dataset}_v2.png")
    plot_cost_em(sw, sw_len, rnd, refs, chosen, f"{args.dataset} (router v2)",
                 figs / f"router_cost_em_val_{args.dataset}_v2.png")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
