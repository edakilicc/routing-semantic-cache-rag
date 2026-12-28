"""Phase 2 data checks before any run (PLAN.md 6.1). No API call, no score.

  python -m src.analysis.p2_checks            # sample checks -> results/p2_data_checks.json
  python -m src.analysis.p2_checks --derived  # + derived items (after generation)

Checks per dataset: qid overlap with Phase 1 (questions + every logged qid); identical
normalised question text against Phase 1 questions / Phase 1 cache-eval items and between
the new val and test; MiniLM cosine between new questions and all Phase 1 texts and between
new val and test (pairs >= 0.95 listed); every gold supporting paragraph present in the new
corpus; paragraphs shared with the Phase 1 corpus (expected: same Wikipedia; not leakage,
the corpora are never merged). With --derived: each derived item in its original's split,
its original in the new sample, and derived-vs-other-split cosine.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np

from src.config import ROOT
from src.data import load_dataset
from src.data.prepare import used_qids
from src.logging_utils import read_jsonl
from src.retrieval import embed

COS = 0.95


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def cross(A, B, ids_a, ids_b, thr=COS, same=False):
    S = A @ B.T
    if same:
        S = np.triu(S, 1)
    idx = np.argwhere(S >= thr)
    return float(S.max()) if S.size else float("nan"), [
        {"a": ids_a[i], "b": ids_b[j], "cos": round(float(S[i, j]), 4)} for i, j in idx]


def check(base: str, derived: bool) -> dict:
    name = f"{base}_p2"
    qs, corpus = load_dataset(name)
    old_q, old_c = load_dataset(base)
    used = used_qids(base)
    out = {"dataset": name, "n_questions": len(qs),
           "splits": {s: sum(q.split == s for q in qs) for s in ("val", "test")}}
    out["qid_overlap_phase1"] = len({q.qid for q in qs} & used)
    old_texts = {norm(q.question): q.qid for q in old_q}
    old_ce = list(read_jsonl(ROOT / "data" / base / "cache_eval.jsonl"))
    old_texts.update({norm(c["question"]): c["id"] for c in old_ce})
    out["same_text_as_phase1"] = [q.qid for q in qs if norm(q.question) in old_texts]
    val = [q for q in qs if q.split == "val"]
    test = [q for q in qs if q.split == "test"]
    tv = {norm(q.question) for q in val}
    out["same_text_val_test"] = [q.qid for q in test if norm(q.question) in tv]
    E = embed([q.question for q in qs])
    ids = [q.qid for q in qs]
    P_texts = [q.question for q in old_q] + [c["question"] for c in old_ce]
    P_ids = [q.qid for q in old_q] + [c["id"] for c in old_ce]
    P = embed(P_texts)
    out["max_cos_to_phase1"], pairs = cross(E, P, ids, P_ids)
    out["pairs_cos_ge_0.95_phase1"] = pairs
    vi = [i for i, q in enumerate(qs) if q.split == "val"]
    ti = [i for i, q in enumerate(qs) if q.split == "test"]
    out["max_cos_val_test"], pairs = cross(E[vi], E[ti], [ids[i] for i in vi], [ids[i] for i in ti])
    out["pairs_cos_ge_0.95_val_test"] = pairs
    out["missing_gold_support_docs"] = sum(d not in corpus for q in qs for d in q.supporting_doc_ids)
    out["corpus_paragraphs"] = len(corpus)
    out["paragraphs_shared_with_phase1_corpus"] = len(set(corpus) & set(old_c))
    if derived:
        path = ROOT / "data" / name / "cache_eval.jsonl"
        items = list(read_jsonl(path))
        split = {q.qid: q.split for q in qs}
        out["derived_items"] = len(items)
        out["derived_orig_not_in_sample"] = sum(it["orig_id"] not in split for it in items)
        out["derived_split_mismatch"] = sum(split.get(it["orig_id"]) != it["split"] for it in items)
        D = embed([it["question"] for it in items])
        for sp, other in (("val", "test"), ("test", "val")):
            di = [i for i, it in enumerate(items) if it["split"] == sp]
            oi = [i for i, q in enumerate(qs) if q.split == other]
            if di and oi:
                m, pr = cross(D[di], E[oi], [items[i]["id"] for i in di], [ids[i] for i in oi])
                out[f"derived_{sp}_vs_{other}_questions_max_cos"] = m
                out[f"derived_{sp}_vs_{other}_pairs_ge_0.95"] = pr
        m, pr = cross(D, P, [it["id"] for it in items], P_ids)
        out["derived_vs_phase1_max_cos"], out["derived_vs_phase1_pairs_ge_0.95"] = m, pr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", action="store_true")
    args = ap.parse_args()
    res = {b: check(b, args.derived) for b in ("hotpotqa", "musique")}
    path = ROOT / "results" / ("p2_data_checks_derived.json" if args.derived else "p2_data_checks.json")
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for b, r in res.items():
        print(b, {k: (v if not isinstance(v, list) else f"{len(v)} item(s)") for k, v in r.items()})
    print("->", path)


if __name__ == "__main__":
    main()
