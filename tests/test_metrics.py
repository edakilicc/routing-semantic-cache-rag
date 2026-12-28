import pytest

from src.metrics import exact_match, f1_score, normalize_answer, score_answer, support_scores


def test_normalize_matches_official_rules():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day.") == "apple day"
    assert normalize_answer("U.S.A.") == "usa"


def test_exact_match():
    assert exact_match("the Moscow State University", "Moscow State University") == 1.0
    assert exact_match("1755.", "1755") == 1.0
    assert exact_match("1756", "1755") == 0.0


def test_f1_partial_overlap():
    f1, p, r = f1_score("Moscow University", "Moscow State University")
    assert p == 1.0 and r == pytest.approx(2 / 3)
    assert f1 == pytest.approx(0.8)


def test_f1_yes_no_special_case():
    # official script: mismatched yes/no gets 0 even with token overlap
    assert f1_score("yes", "no")[0] == 0.0
    assert f1_score("no, it is not", "no")[0] == 0.0
    assert f1_score("Yes", "yes")[0] == 1.0


def test_f1_no_overlap_and_empty():
    assert f1_score("Paris", "London")[0] == 0.0
    assert f1_score("", "London")[0] == 0.0


def test_support_scores():
    s = support_scores(["a", "b", "c"], ["a", "b"])
    assert s["sp_precision"] == pytest.approx(2 / 3) and s["sp_recall"] == 1.0
    assert s["sp_f1"] == pytest.approx(0.8) and s["sp_em"] == 0.0
    assert support_scores(["a", "b"], ["b", "a"])["sp_em"] == 1.0
    empty = support_scores([], ["a", "b"])
    assert empty["sp_precision"] == 0.0 and empty["sp_recall"] == 0.0 and empty["sp_f1"] == 0.0


def test_score_answer_combines_everything():
    s = score_answer("Greyia", "Greyia", ["d1"], ["d1", "d2"])
    assert s["em"] == 1.0 and s["f1"] == 1.0 and s["sp_recall"] == 0.5
    assert score_answer(None, "x")["em"] == 0.0


def test_score_answer_with_aliases_takes_max():
    from src.metrics import score_answer
    s = score_answer("USA", "United States", aliases=["USA", "America"])
    assert s["em"] == 1.0 and s["f1"] == 1.0
    assert score_answer("USA", "United States")["em"] == 0.0
