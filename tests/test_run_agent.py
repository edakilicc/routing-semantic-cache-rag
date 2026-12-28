import json

from src.data.base import Question
from src.run_agent import cache_eval_questions


def _q(qid, split="val"):
    return Question(qid=qid, dataset="d", question=f"orig {qid}?", answer="Paris", qtype="bridge",
                    level=None, split=split, context_doc_ids=["c1"], supporting_doc_ids=["s1", "s2"],
                    supporting_facts=[["s1", 0]], answer_aliases=["paris city"])


def test_cache_eval_questions(tmp_path):
    items = [
        {"id": "a__paraphrase1", "orig_id": "a", "type": "paraphrase", "split": "val",
         "question": "Which city?", "gold": "Paris", "gold_aliases": ["paris city"],
         "label": "OK", "cosine_to_orig": 0.95},
        {"id": "a__edit1", "orig_id": "a", "type": "near_miss_edit", "split": "val",
         "question": "Edited?", "gold": None, "gold_aliases": [], "label": "OK",
         "cosine_to_orig": 0.85},
        {"id": "b__pair_c", "orig_id": "b", "type": "near_miss_pair", "split": "test",
         "question": "orig c?", "gold": "Rome", "label": "OK", "cosine_to_orig": 0.6},
    ]
    p = tmp_path / "cache_eval.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    qs, meta = cache_eval_questions(p, [_q("a"), _q("b", "test"), _q("c", "test")])
    by = {q.qid: q for q in qs}
    assert set(by) == {"a__paraphrase1", "a__edit1"}          # pairs are skipped
    para, edit = by["a__paraphrase1"], by["a__edit1"]
    assert para.question == "Which city?" and para.answer == "Paris"
    assert para.supporting_doc_ids == ["s1", "s2"] and para.split == "val"
    assert para.answer_aliases == ["paris city"]
    assert edit.answer == "" and edit.supporting_doc_ids == [] and edit.answer_aliases == []
    assert meta["a__edit1"] == {"orig_id": "a", "type": "near_miss_edit", "label": "OK",
                                "cosine_to_orig": 0.85, "has_gold": False}
