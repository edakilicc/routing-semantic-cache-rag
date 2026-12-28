import math

import numpy as np
import pandas as pd
import pytest

from src.replay import (Item, Run, Setting, best_under_budget, decomposition, ece, pareto,
                        select, simulate, stream_order)


def run(answer, em, cost, lat, n_searches=2, rejected=0):
    return Run(answer, em, em, cost, cost * 1.1, lat, n_searches, rejected)


def item(id_, kind, orig, emb, small, strong, gold="x", p_hat=0.5, casc=0.5, text=None):
    group = orig if kind != "edit" else id_
    it = Item(id_, text or f"question {id_}", kind, orig, group, gold if kind != "edit" else None,
              [], small, strong, cosine_to_orig=0.95)
    it.emb = np.array(emb, dtype=np.float32) / np.linalg.norm(emb)
    it.ents = (frozenset(), frozenset())
    it.p_hat, it.casc = p_hat, casc
    return it


def toy():
    # a: small wrong, strong right; its paraphrase a1 is near-identical
    a = item("a", "original", "a", [1, 0, 0], run("y", 0, 1.0, 1.0), run("x", 1, 2.0, 2.0), p_hat=0.9)
    a1 = item("a1", "paraphrase", "a", [1, 0.01, 0], run("y", 0, 1.0, 1.0), run("x", 1, 2.0, 2.0),
              p_hat=0.3)
    # b: unrelated, both right
    b = item("b", "original", "b", [0, 1, 0], run("x", 1, 1.0, 1.0), run("x", 1, 2.0, 2.0), p_hat=0.9)
    # e: near-miss edit of b, no gold
    e = item("e", "edit", "b", [0, 1, 0.01], run("z", None, 1.0, 1.0), run("z", None, 2.0, 2.0))
    return [a, a1, b, e]


def test_stream_order_derived_after_original():
    items = toy()
    s = stream_order(items, 42)
    pos = {i.id: n for n, i in enumerate(s)}
    assert pos["a1"] > pos["a"] and pos["e"] > pos["b"]
    assert [i.id for i in stream_order(toy(), 42)] == [i.id for i in s]   # deterministic


def test_c3_propagates_small_error_and_c4_blocks_it():
    s = toy()   # fixed order a, a1, b, e
    c3 = simulate(s, Setting("C3", tau_r=0.5, tau_c=0.9, entity=False))
    r = {x["item"]: x for x in c3}
    assert r["a"]["served_by"] == "small" and r["a1"]["hit"] and r["a1"]["em"] == 0
    assert r["a1"]["category"] == "error_propagation"
    assert r["e"]["hit"] and r["e"]["false_hit"]                    # edit served b's answer
    d = decomposition(c3)
    assert d["routing"]["losses"] == 1 and d["error_propagation"]["losses"] == 1
    # RACA: small answer of a (p_hat 0.9) admitted with tau_adm 0.8; a1 is hard (0.3 < 0.5)
    c4 = {x["item"]: x for x in simulate(s, Setting("C4", tau_r=0.5, tau_adm=0.8, tau_c=0.9,
                                                       entity=False))}
    assert c4["a1"]["bypass"] and c4["a1"]["served_by"] == "strong" and c4["a1"]["em"] == 1
    # tau_adm above a's p_hat: small answer never enters the cache
    c4b = {x["item"]: x for x in simulate(s, Setting("C4", tau_r=0.5, tau_adm=0.95, tau_c=0.9,
                                                        entity=False))}
    assert not c4b["a1"]["hit"]


def test_costs_latency_and_cascade():
    s = toy()
    c0 = simulate(s, Setting("C0"))
    assert sum(x["cost"] for x in c0) == 8.0
    c5 = {x["item"]: x for x in simulate(s, Setting("C5", tau_casc=math.inf))}
    assert all(x["escalated"] for x in c5.values())
    assert c5["a"]["cost"] == 3.0 and math.isclose(c5["a"]["lat_s"], 3.0)
    assert c5["a"]["cost_nodisc"] == pytest.approx(1.0 + 2.2)
    c5n = {x["item"]: x for x in simulate(s, Setting("C5", tau_casc=0.0))}
    assert not any(x["escalated"] for x in c5n.values())


def test_decomposition_sums_to_net_change():
    s = toy()
    for st in (Setting("C1", tau_r=0.5), Setting("C2", tau_c=0.9, entity=False),
               Setting("C3", tau_r=0.5, tau_c=0.9, entity=False), Setting("oracle")):
        decomposition(simulate(s, st))       # asserts the sum internally


def test_select_rule_and_ties():
    df = pd.DataFrame([
        {"config": "C2", "EM": 0.60, "cost_usd": 5.0, "p95_lat_s": 3, "entity_check": False,
         "tau_c": 0.9, "tau_r": np.nan, "tau_adm": np.nan, "tau_casc": np.nan},
        {"config": "C2", "EM": 0.60, "cost_usd": 5.0, "p95_lat_s": 3, "entity_check": True,
         "tau_c": 0.9, "tau_r": np.nan, "tau_adm": np.nan, "tau_casc": np.nan},
        {"config": "C2", "EM": 0.55, "cost_usd": 1.0, "p95_lat_s": 3, "entity_check": True,
         "tau_c": 0.8, "tau_r": np.nan, "tau_adm": np.nan, "tau_casc": np.nan},
        {"config": "C2", "EM": 0.61, "cost_usd": 6.0, "p95_lat_s": 3, "entity_check": True,
         "tau_c": 0.99, "tau_r": np.nan, "tau_adm": np.nan, "tau_casc": np.nan}])
    best = select(df, em_c0=0.615)            # tolerance 0.595: 0.55 is out
    assert best.cost_usd == 5.0 and bool(best.entity_check) is True


def test_budget_mode():
    df = pd.DataFrame([{"config": "A", "EM": 0.5, "cost_per_q": 1.0, "p95_lat_s": 2.0},
                       {"config": "B", "EM": 0.7, "cost_per_q": 2.0, "p95_lat_s": 5.0},
                       {"config": "C", "EM": 0.7, "cost_per_q": 1.5, "p95_lat_s": 5.0}])
    assert best_under_budget(df, 2.0, 10).config == "C"
    assert best_under_budget(df, 2.0, 3).config == "A"
    assert best_under_budget(df, 0.5, 10) is None


def test_pareto_and_hull():
    pts = pd.DataFrame({"x": [1, 2, 3, 4, 2.5], "EM": [0.1, 0.5, 0.6, 0.9, 0.4]})
    f = pareto(pts, "x")
    assert list(f.x) == [1, 2, 3, 4]
    assert list(f[f.on_hull].x) == [1, 2, 4]   # (3, 0.6) lies below the chord 2 -> 4


def test_ece():
    assert ece(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.0
    assert ece(np.array([1, 1]), np.array([0.0, 0.0])) == 1.0


def test_select_false_hit_constraint():
    base = {"config": "C2", "p95_lat_s": 3, "tau_r": np.nan, "tau_adm": np.nan, "tau_casc": np.nan}
    df = pd.DataFrame([{**base, "EM": 0.60, "cost_usd": 1.0, "entity_check": False, "tau_c": 0.8,
                        "n_false_hits": 3},
                       {**base, "EM": 0.60, "cost_usd": 2.0, "entity_check": False, "tau_c": 0.9,
                        "n_false_hits": 0}])
    assert select(df, 0.6).tau_c == 0.8
    assert select(df, 0.6, max_false_hits=0).tau_c == 0.9
    with pytest.raises(ValueError):
        select(df[df.n_false_hits > 0], 0.6, max_false_hits=0)


def test_verifier_cost_and_latency_added():
    s = toy()
    no = {x["item"]: x for x in simulate(s, Setting("C2", tau_c=0.9, entity=False))}
    yes = {x["item"]: x for x in simulate(
        s, Setting("C2", tau_c=0.9, entity=False),
        verifier=lambda e, q: (e.meta["group"] == {"a": "a", "a1": "a", "b": "b", "e": "e"}[q],
                              0.5, 1000.0))}
    assert no["e"]["hit"] and not yes["e"]["hit"]                 # verifier blocks the edit
    assert yes["e"]["cost"] == pytest.approx(2.0 + 0.5)           # strong run + verifier
    assert yes["a1"]["hit"] and yes["a1"]["cost"] == pytest.approx(0.5)
    assert yes["a1"]["lat_s"] == pytest.approx(no["a1"]["lat_s"] + 1.0, abs=1e-3)


def test_parse_verdict():
    from src.analysis.explore_cache import parse_verdict
    assert parse_verdict("YES") and parse_verdict(" yes.") and not parse_verdict("NO")
    assert not parse_verdict("") and not parse_verdict(None) and not parse_verdict("maybe")


def test_cache_strong_only_policy_equals_raca_with_infinite_admission():
    s = toy()
    so = simulate(s, Setting("C3", tau_r=0.5, tau_c=0.9, entity=False, policy="cache_strong_only"))
    r = {x["item"]: x for x in so}
    assert r["a"]["served_by"] == "small" and r["a"]["admission"] == "refused"
    assert not r["a1"]["hit"]                                   # small answer never cached
    inf = simulate(s, Setting("C4", tau_r=0.5, tau_c=0.9, entity=False, tau_adm=math.inf))
    key = ["item", "hit", "served_by", "answer", "cost", "em"]
    assert [{k: str(x[k]) for k in key} for x in so] == [{k: str(x[k]) for k in key} for x in inf]


def test_policy_override_only_for_c3():
    with pytest.raises(AssertionError):
        simulate(toy(), Setting("C4", tau_r=0.5, tau_c=0.9, entity=False, tau_adm=0.8,
                                policy="cache_strong_only"))
