from src.cache_eval import clean_single, parse_paraphrases


def test_parse_paraphrases():
    assert parse_paraphrases("1. Who wrote X?\n2) Which author wrote X?\n3. extra") == [
        "Who wrote X?", "Which author wrote X?"]
    assert parse_paraphrases('Here:\n1. "A?"\n\n2. B?') == ["A?", "B?"]
    assert parse_paraphrases(None) == []


def test_clean_single():
    assert clean_single("New question: Who directed Y?\n") == "Who directed Y?"
    assert clean_single('"Who directed Z?"') == "Who directed Z?"
    assert clean_single("") == ""


def test_parse_prelabel():
    from src.cache_eval import parse_prelabel
    assert parse_prelabel("LABEL: OK\nREASON: Same meaning.") == ("OK", "Same meaning.")
    assert parse_prelabel("label: **reject**\nreason: answer unchanged") == ("REJECT", "answer unchanged")
    assert parse_prelabel("I think it is fine.")[0] == "YOK"
    assert parse_prelabel(None) == ("YOK", "")


def test_cohen_kappa():
    from src.cache_eval import cohen_kappa
    assert cohen_kappa(["OK", "REJECT"] * 5, ["OK", "REJECT"] * 5) == 1.0
    # classic example: po=0.7, pe=0.5 -> 0.4
    a = ["Y"] * 5 + ["N"] * 5
    b = ["Y"] * 4 + ["N"] + ["Y"] * 2 + ["N"] * 3
    assert abs(cohen_kappa(a, b) - 0.4) < 1e-9
