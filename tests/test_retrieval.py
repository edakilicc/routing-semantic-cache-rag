from src.retrieval import rrf_fuse, tokenize


def test_rrf_rewards_agreement():
    # doc 1 is 2nd in both rankings; doc 0 is 1st in one and absent in the other
    s = rrf_fuse([[0, 1, 2], [3, 1, 4]], k=60)
    assert s[1] > s[0] and s[1] > s[3]
    assert abs(s[1] - 2 / 62) < 1e-12


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The University of Moscow, 1755!") == ["university", "moscow", "1755"]
