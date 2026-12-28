"""RACA-X section 2: how well do p_hat, s0, agreement and s1 predict that S is correct? (PLAN_RACAX.md)

    python -m src.analysis.racax_signals features <ds> <work dir>   # one process per dataset
    python -m src.analysis.racax_signals fit <work dir>             # agreement rule, s0/s1, AUC tables, examples
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import racax_lib as X
from src.config import ROOT, load_config
from src.metrics import f1_score, normalize_answer
from src.routing_p2 import fit_calibrated, lr_model, pair_spec

F0 = ["p_hat", "n_searches", "n_rejected", "log1p_answer_words", "log1p_reasoning_tokens", "n_cited_paragraphs",
      "answer_in_seen_text", "yes_no"]
F1 = F0 + ["agree", "answer_f1", "cited_jaccard"]


def docs(name):
    with open(ROOT / "data" / name / "corpus.jsonl", encoding="utf-8") as f:
        return {p["doc_id"]: p for p in map(json.loads, f)}


def feats(s, m, corpus):
    """Features from the two logged runs only; gold answer and gold paragraphs are not read here."""
    a = (s.get("answer") or "").strip()
    n = normalize_answer(a)
    yn = n in ("yes", "no")
    seen = any(f" {n} " in f" {normalize_answer(corpus[d]['title'] + ' ' + corpus[d]['text'][:1500])} "
               for d in s["seen_docs"]) if n and not yn else False
    cs, cm = set(s.get("supporting_doc_ids") or []), set(m.get("supporting_doc_ids") or [])
    b = (m.get("answer") or "").strip()
    return {"n_searches": s.get("n_searches") or 0, "n_rejected": s.get("n_rejected_calls") or 0,
            "log1p_answer_words": math.log1p(len(a.split())), "log1p_reasoning_tokens": math.log1p(s.get("reasoning_tokens") or 0),
            "n_cited_paragraphs": len(cs), "answer_in_seen_text": float(seen), "yes_no": float(yn),
            "answer_f1": f1_score(a, b)[0] if n and normalize_answer(b) else 0.0,
            "cited_jaccard": len(cs & cm) / len(cs | cm) if cs | cm else 0.0, "ans_S": a, "ans_M": b}


def latest(path, split):
    keep = ("answer", "seen_docs", "supporting_doc_ids", "n_searches", "n_rejected_calls", "reasoning_tokens", "question")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"split": "test"' in line or not line.strip():
                continue
            r = json.loads(line)
            if "cost_usd" in r and r["split"] == split:
                out[(r["qid"], r["model"])] = {**{k: r.get(k) for k in keep}, "em": (r.get("scores") or {}).get("em")}
    return out


def features(ds, work):
    cfg = load_config()
    S, L = cfg["models"]["small"], cfg["models"]["strong"]
    M = pair_spec("qwen4", ds, cfg)["small"]
    log = ROOT / "logs"
    rows = []
    for k in range(1, 7):
        c = docs(f"{ds}_p2t{k}")
        s = latest(log / f"p2_train_{ds}_p2t{k}.jsonl", "train")
        m = latest(log / f"p2_e1full_qwen4_train_{ds}_p2t{k}.jsonl", "train")
        rows += [{"split": "train", "qid": q, "y": int(r["em"] == 1), **feats(r, m[(q, M)], c)}
                 for (q, _), r in sorted(s.items())]
    F = pickle.loads((ROOT / "data" / "routing_p2" / f"{ds}_features.pkl").read_bytes())
    tr = pd.DataFrame(rows)
    assert list(tr.qid) == list(F["qid_tr"]) and len(tr) == 5000
    y = tr.y.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=X.SEED)
    from sklearn.calibration import CalibratedClassifierCV
    base = CalibratedClassifierCV(lr_model(X.SEED), method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=X.SEED))
    tr["p_hat"] = cross_val_predict(base, F["H1_tr"], y, cv=cv, method="predict_proba")[:, 1]   # out-of-fold R1
    del F
    c, recs = docs(f"{ds}_p2"), {}
    for n in ("p2_main", "p2_cache_eval", "p2_e1full_qwen4_main", "p2_e1full_qwen4_cache_eval"):
        recs.update(latest(log / f"{n}_{ds}_p2.jsonl", "val"))
    st = X.load_stream(ds, work)["stream"]
    va = pd.DataFrame([{"split": "val", "qid": i.id, "kind": i.kind, "question": i.text, "gold": i.gold,
                        "y": i.small.em, "y_L": i.strong.em, "ans_L": i.strong.answer, "p_hat": i.ph["R1"],
                        **feats(recs[(i.id, S)], recs[(i.id, M)], c)} for i in st])
    pd.concat([tr, va]).to_pickle(work / f"racax_features_{ds}.pkl")
    print(ds, len(tr), len(va), "S accuracy train", y.mean().round(4))


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=X.SEED))


def agree_rate(o, a, b, y, rule):
    g = np.array([X.agree(p, q, rule) for p, q in zip(o[a], o[b])])
    return {"agree_rate": g.mean(), "P_correct_agree": y[g].mean(), "P_correct_disagree": y[~g].mean(),
            "n_agree": int(g.sum()), "n": len(g)}


def fit(work):
    D = {ds: pd.read_pickle(work / f"racax_features_{ds}.pkl") for ds in X.DATASETS}
    rules = {r: {ds: roc_auc_score(d[d.split == "train"].y.astype(int),
                                   [X.agree(a, b, r) for a, b in zip(d[d.split == "train"].ans_S, d[d.split == "train"].ans_M)])
                 for ds, d in D.items()} for r in X.RULES}
    strict = ["exact", "f1_0.8", "f1_0.6"]
    rule = max(strict, key=lambda r: (round(np.mean(list(rules[r].values())), 12), -strict.index(r)))
    out, tab, ex = {"rule": rule, "train_auc_of_rules": rules, "agreement": {}, "coef": {}}, [], []
    for ds, d in D.items():
        d["agree"] = [float(X.agree(a, b, rule)) for a, b in zip(d.ans_S, d.ans_M)]
        tr, va = d[d.split == "train"], d[d.split == "val"].reset_index(drop=True)
        y = tr.y.astype(int).to_numpy()
        cv = StratifiedKFold(5, shuffle=True, random_state=X.SEED)
        p_tr = {"p_hat": tr.p_hat.to_numpy(), "agree": tr.agree.to_numpy()}
        p_va = {"p_hat": va.p_hat.to_numpy(), "agree": va.agree.to_numpy()}
        for n, cols in (("s0", F0), ("s1", F1)):
            A = tr[cols].to_numpy(float)
            assert np.isfinite(A).all() and np.isfinite(va[cols].to_numpy(float)).all()
            p_tr[n] = cross_val_predict(model(), A, y, cv=cv, method="predict_proba")[:, 1]
            f = model().fit(A, y)
            p_va[n] = f.predict_proba(va[cols].to_numpy(float))[:, 1]
            out["coef"][f"{ds}_{n}"] = dict(zip(cols, f[-1].coef_[0].round(3)))
        o = (va.kind == "original").to_numpy()
        yv = va.y[o].astype(int).to_numpy()
        rng = np.random.default_rng(X.SEED)
        idx = [i for i in (rng.integers(0, len(yv), len(yv)) for _ in range(X.N_BOOT)) if 0 < yv[i].sum() < len(i)]
        B = {n: np.array([roc_auc_score(yv[i], p_va[n][o][i]) for i in idx]) for n in p_va}
        ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        for n in ("p_hat", "s0", "agree", "s1"):
            v = roc_auc_score(yv, p_va[n][o])
            tab.append({"dataset": ds, "signal": n, "train_cv_auc": roc_auc_score(y, p_tr[n]), "val_auc": v,
                        "val_lo": ci(B[n])[0], "val_hi": ci(B[n])[1], "diff": v - roc_auc_score(yv, p_va["p_hat"][o]),
                        "diff_lo": ci(B[n] - B["p_hat"])[0], "diff_hi": ci(B[n] - B["p_hat"])[1], "n_val": len(yv)})
        vo = va[o]
        out["agreement"][ds] = {"S-M": agree_rate(vo, "ans_S", "ans_M", yv, rule),
                                "L-M": agree_rate(vo, "ans_L", "ans_M", vo.y_L.astype(int).to_numpy(), rule)}
        va[["qid"]].assign(s0=p_va["s0"], s1=p_va["s1"], agree=va.agree).to_csv(X.RES / f"racax_scores_{ds}_val.csv", index=False)
        ex.append(vo.assign(dataset=ds))
    pd.DataFrame(tab).to_csv(X.RES / "racax_signals.csv", index=False)
    (X.RES / "racax_signals.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    e = pd.concat(ex)
    sel = {"uyusan_dogru": (e.agree == 1) & (e.y == 1), "uyusan_yanlis": (e.agree == 1) & (e.y == 0), "uyusmayan": e.agree == 0}
    pd.concat([e[k].sample(10, random_state=X.SEED).assign(type=n) for n, k in sel.items()])[
        ["type", "dataset", "qid", "question", "gold", "ans_S", "ans_M", "ans_L", "y", "y_L"]].rename(
        columns={"y": "S_correct", "y_L": "L_correct"}).to_csv(X.RES / "racax_ornekler.csv", index=False)
    print(pd.DataFrame(tab).round(3).to_string())
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "features":
        features(sys.argv[2], Path(sys.argv[3]))
    else:
        fit(Path(sys.argv[2]))
