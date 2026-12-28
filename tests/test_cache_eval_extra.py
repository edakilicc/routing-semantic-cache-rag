from src.cache_eval_p2 import eligible


def test_ordinal_eligibility():
    assert eligible("Who was the second wife of the king?", "ordinal")
    assert eligible("What is the largest city in the state?", "ordinal")
    assert eligible("Which film was released in the 3rd season?", "ordinal")
    assert eligible("Who has the most titles?", "ordinal")
    assert not eligible("Which forest is west of the contest venue?", "ordinal")
    assert not eligible("Who directed the film about Budapest?", "ordinal")


def test_number_date_eligibility():
    assert eligible("Who won the 1998 election?", "number_date")
    assert eligible("Which two bands toured in March?", "number_date")
    assert not eligible("Who directed the film about Budapest?", "number_date")
