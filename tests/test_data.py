"""Checks on the prepared HotpotQA data (run after src.data.prepare)."""
import pytest

from src.data import load_corpus, load_dataset
from src.data.base import data_dir, make_doc_id

pytestmark = pytest.mark.skipif(
    not (data_dir() / "hotpotqa" / "questions.jsonl").exists(),
    reason="run python -m src.data.prepare hotpotqa first",
)


def test_doc_id_is_content_based():
    assert make_doc_id("A", "x  y") == make_doc_id("A", "x y")
    assert make_doc_id("A", "x") != make_doc_id("B", "x")


def test_questions_and_splits():
    qs, paras = load_dataset("hotpotqa")
    # rag-v1.1: extended 300 -> 500 (new 200 -> router_train 100 / test 100)
    assert len(qs) == 500 and len({q.qid for q in qs}) == 500
    counts = {s: sum(q.split == s for q in qs) for s in ("router_train", "val", "test")}
    assert counts == {"router_train": 220, "val": 90, "test": 190}
    first300 = {s: sum(q.split == s for q in qs[:300]) for s in ("router_train", "val", "test")}
    assert first300 == {"router_train": 120, "val": 90, "test": 90}
    for q in qs:
        assert set(q.supporting_doc_ids) <= set(q.context_doc_ids) <= set(paras)


def test_corpus_has_no_duplicates_and_covers_all_questions():
    corpus = load_corpus("hotpotqa")
    ids = [p.doc_id for p in corpus]
    assert len(ids) == len(set(ids))
    assert len({(p.title, p.text) for p in corpus}) == len(corpus)
    qs, _ = load_dataset("hotpotqa")
    assert {d for q in qs for d in q.context_doc_ids} <= set(ids)


def test_gold_scores_perfectly():
    from src.metrics import score_answer

    qs, _ = load_dataset("hotpotqa")
    for q in qs:
        s = score_answer(q.answer, q.answer, q.supporting_doc_ids, q.supporting_doc_ids)
        assert s["em"] == s["f1"] == s["sp_f1"] == s["sp_em"] == 1.0, q.qid


def test_quota_split_exact_and_stratified():
    import random
    from collections import Counter
    from src.data.base import RawExample
    from src.data.prepare import quota_split
    exs = [RawExample(f"q{i}", "q", "a", "bridge" if i < 171 else "comparison", None, [], [])
           for i in range(200)]
    a = quota_split(exs, {"router_train": 100, "test": 100}, random.Random(42))
    c = Counter(a.values())
    assert c == {"router_train": 100, "test": 100}
    by = Counter((("bridge" if int(q[1:]) < 171 else "comparison"), s) for q, s in a.items())
    assert abs(by[("bridge", "router_train")] - by[("bridge", "test")]) <= 1
    assert abs(by[("comparison", "router_train")] - by[("comparison", "test")]) <= 1
    assert a == quota_split(exs, {"router_train": 100, "test": 100}, random.Random(42))


def test_frozen_data_hashes_match():
    from src.data.base import check_frozen_data
    check_frozen_data("hotpotqa")
    check_frozen_data("musique")
