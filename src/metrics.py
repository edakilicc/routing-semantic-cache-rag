"""Answer and evidence metrics.

Answer EM/F1 follow the official HotpotQA evaluation script (hotpot_evaluate_v1.py):
same normalization, and F1 = 0 when either side normalizes to yes/no/noanswer and the
two differ. Supporting evidence is scored at PARAGRAPH level (doc ids), not at the
sentence level of the official sp metric; precision is 0 when nothing is predicted.
"""
from __future__ import annotations

import re
import string
from collections import Counter

_SPECIAL = ("yes", "no", "noanswer")


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> tuple[float, float, float]:
    """Returns (f1, precision, recall), as in the official script."""
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if (p in _SPECIAL or g in _SPECIAL) and p != g:
        return 0.0, 0.0, 0.0
    p_tok, g_tok = p.split(), g.split()
    common = Counter(p_tok) & Counter(g_tok)
    same = sum(common.values())
    if same == 0:
        return 0.0, 0.0, 0.0
    precision, recall = same / len(p_tok), same / len(g_tok)
    return 2 * precision * recall / (precision + recall), precision, recall


def support_scores(predicted_ids, gold_ids) -> dict[str, float]:
    """Paragraph-level precision / recall / F1 / exact set match of supporting doc ids."""
    pred, gold = set(predicted_ids or []), set(gold_ids)
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"sp_precision": precision, "sp_recall": recall, "sp_f1": f1,
            "sp_em": float(pred == gold)}


def score_answer(prediction: str, gold: str, predicted_ids=None, gold_ids=(),
                 aliases=()) -> dict:
    """EM/F1 against the gold answer; with aliases (MuSiQue), the max over all accepted
    answers, as in the official MuSiQue evaluation."""
    golds = [gold, *[a for a in aliases if a]]
    pred = prediction or ""
    f1, prec, rec = max(f1_score(pred, g) for g in golds)
    return {"em": max(exact_match(pred, g) for g in golds), "f1": f1,
            "ans_precision": prec, "ans_recall": rec,
            **support_scores(predicted_ids, gold_ids)}
