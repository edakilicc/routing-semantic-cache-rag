import numpy as np
import pytest

from src.cache import Entry, EntityExtractor, SemanticCache, entities_compatible


def unit(*v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def entry(q, emb, answer="A", model="strong", p_hat=None, group="public", docs=("d1",)):
    return Entry(question=q, embedding=emb, answer=answer, model_used=model, p_hat=p_hat,
                 supporting_doc_ids=list(docs), entities=EntityExtractor()(q), user_group=group)


Q = "Who directed the film Titanic released in 1997?"
PARA = "Which person was the director of the 1997 movie Titanic?"
EDIT = "Who directed the film Avatar released in 1997?"
NUM = "Who directed the film Titanic released in 1953?"


def test_paraphrase_hits():
    c = SemanticCache(tau_c=0.9)
    c.add(entry(Q, unit(1, 0, 0)))
    r = c.lookup(PARA, unit(1, 0.1, 0), EntityExtractor()(PARA))
    assert r.hit and r.entry.question == Q and r.sim > 0.9


def test_below_threshold_misses():
    c = SemanticCache(tau_c=0.95)
    c.add(entry(Q, unit(1, 0, 0)))
    assert not c.lookup(PARA, unit(1, 0.5, 0), EntityExtractor()(PARA)).hit


def test_entity_change_misses_and_check_can_be_off():
    for q in (EDIT, NUM):
        c = SemanticCache(tau_c=0.9)
        c.add(entry(Q, unit(1, 0, 0)))
        r = c.lookup(q, unit(1, 0.05, 0), EntityExtractor()(q))
        assert not r.hit and "entity" in r.rejected_by
        off = SemanticCache(tau_c=0.9, entity_check=False)
        off.add(entry(Q, unit(1, 0, 0)))
        assert off.lookup(q, unit(1, 0.05, 0), EntityExtractor()(q)).hit


def test_entity_compatible_paraphrase():
    ex = EntityExtractor()
    assert entities_compatible(PARA, ex(PARA), Q, ex(Q))
    assert not entities_compatible(EDIT, ex(EDIT), Q, ex(Q))


def test_version_bump_misses():
    versions = {"d1": 1}
    c = SemanticCache(tau_c=0.9, doc_versions=versions)
    c.add(entry(Q, unit(1, 0, 0)))
    assert c.lookup(Q, unit(1, 0, 0), EntityExtractor()(Q)).hit
    versions["d1"] = 2
    r = c.lookup(Q, unit(1, 0, 0), EntityExtractor()(Q))
    assert not r.hit and r.rejected_by == ["version"]


def test_other_group_misses():
    c = SemanticCache(tau_c=0.9)
    c.add(entry(Q, unit(1, 0, 0), group="staff"))
    r = c.lookup(Q, unit(1, 0, 0), EntityExtractor()(Q), user_group="public")
    assert not r.hit and r.rejected_by == ["group"]


def test_second_candidate_used_when_first_fails_check():
    c = SemanticCache(tau_c=0.9)
    c.add(entry(EDIT, unit(1, 0, 0), answer="Cameron?"))
    c.add(entry(Q, unit(1, 0.2, 0), answer="James Cameron"))
    r = c.lookup(Q, unit(1, 0.01, 0), EntityExtractor()(Q))
    assert r.hit and r.entry.answer == "James Cameron"


def test_empty_answer_not_admitted():
    c = SemanticCache(tau_c=0.9)
    assert c.add(entry(Q, unit(1, 0, 0), answer=" ")) == "refused" and len(c) == 0


def test_policies_admission():
    s = SemanticCache(tau_c=0.9, policy="cache_strong_only")
    assert s.add(entry(Q, unit(1, 0, 0), model="small", p_hat=0.9)) == "refused"
    assert s.add(entry(Q, unit(1, 0, 0), model="strong")) == "added"
    a = SemanticCache(tau_c=0.9, policy="cache_all")
    assert a.add(entry(Q, unit(1, 0, 0), model="small", p_hat=0.1)) == "added"
    with pytest.raises(ValueError):
        SemanticCache(tau_c=0.9, policy="raca")


def test_raca_admission_bypass_upgrade():
    c = SemanticCache(tau_c=0.9, policy="raca", tau_adm=0.6)
    assert c.add(entry(Q, unit(1, 0, 0), model="small", p_hat=0.5)) == "refused"   # < tau_adm
    assert c.add(entry(Q, unit(1, 0, 0), answer="small ans", model="small", p_hat=0.7)) == "added"
    hit = c.lookup(PARA, unit(1, 0.1, 0), EntityExtractor()(PARA))
    assert hit.hit and hit.entry.model_used == "small"
    assert SemanticCache.bypass(hit.entry, p_hat_q=0.3, tau_r=0.5)         # hard -> skip
    assert not SemanticCache.bypass(hit.entry, p_hat_q=0.8, tau_r=0.5)
    # the strong answer to the paraphrase replaces the small entry (upgrade)
    assert c.add(entry(PARA, unit(1, 0.1, 0), answer="strong ans", model="strong")) == "replaced"
    assert len(c) == 1 and c.entries[0].model_used == "strong"
    assert not SemanticCache.bypass(c.entries[0], p_hat_q=0.0, tau_r=0.5)


def test_ordinals_parsed():
    from src.cache import ordinals
    assert ordinals("the second largest city") == frozenset({2})
    assert ordinals("the 3rd and 21st seasons") == frozenset({3, 21})
    assert ordinals("Who directed Titanic?") == frozenset()


def test_ordinal_check_off_by_default_and_blocks_when_on():
    a = "What is the PBS station in the second largest city in the state?"
    b = "What is the PBS station in the third largest city in the state?"
    ex = EntityExtractor()
    off = SemanticCache(tau_c=0.9)
    off.add(entry(a, unit(1, 0, 0)))
    assert off.lookup(b, unit(1, 0.01, 0), ex(b)).hit          # default: ordinals ignored
    on = SemanticCache(tau_c=0.9, ordinal_check=True)
    on.add(entry(a, unit(1, 0, 0)))
    r = on.lookup(b, unit(1, 0.01, 0), ex(b))
    assert not r.hit and "ordinal" in r.rejected_by
    assert on.lookup(a, unit(1, 0.01, 0), ex(a)).hit             # same ordinal still hits


def test_verifier_rejects_and_costs_are_reported():
    calls = []

    def verifier(e, qid):
        calls.append((e.question, qid))
        return e.answer == "good", 0.001, 50.0

    c = SemanticCache(tau_c=0.9, verifier=verifier)
    c.add(entry(Q, unit(1, 0, 0), answer="bad"))
    c.add(entry(PARA, unit(1, 0.05, 0), answer="good"))
    r = c.lookup(Q, unit(1, 0.01, 0), EntityExtractor()(Q), query_id="q1")
    assert r.hit and r.entry.answer == "good" and r.rejected_by == ["verifier"]
    assert r.verifier_cost == pytest.approx(0.002) and r.verifier_ms == 100.0
    assert [q for _, q in calls] == ["q1", "q1"]
