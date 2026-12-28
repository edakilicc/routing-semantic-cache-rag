"""Unit tests for RACA-X:  python -m pytest -q src/analysis/racax_tests.py"""
import numpy as np
import pytest

from src.analysis.racax_lib import Cfg, agree, decide, majority, metrics, simulate
from src.replay import Item, Run


def run(a, cost):
    return Run(a, None, None, cost, cost, cost, 1, 0)


def item(id_, s, l, m, emb=(1, 0), gold="x", p=0.9, s0=0.5, group=None, kind="original"):
    it = Item(id_, id_, kind, group or id_, group or id_, gold, [], run(s, 1.0), run(l, 4.0))
    it.runs = {"S": it.small, "L": it.strong, "M": run(m, 2.0)}
    it.emb = np.array(emb, np.float32) / np.linalg.norm(emb)
    it.p_hat, it.s0 = p, s0
    return it


def yes(entry, query_id):
    return True, 0.0, 0.0


def test_agreement():
    assert agree("The Beatles", "beatles", "exact") and not agree("John Smith", "Smith", "exact")
    assert agree("John Smith", "Smith", "f1_0.6") and not agree("John Smith", "Smith", "f1_0.8")
    assert not agree("yes", "no", "f1_0.6") and not agree("", "", "exact") and not agree("the", "a", "exact")


def test_majority():
    assert majority("a1", "b1", "a1", "exact") == "served"
    assert majority("a1", "b1", "b1", "exact") == "M"
    assert majority("a1", "b1", "c1", "exact") is None


@pytest.mark.parametrize("who,admit,ans,calls,stored", [
    ("S", "X1", ("x", "y", "x"), ["M"], "S"), ("S", "X1", ("x", "x", "y"), ["M"], None),
    ("S", "X2", ("x", "x", "y"), ["M", "L"], "S"), ("S", "X2", ("x", "y", "y"), ["M", "L"], "M"),
    ("S", "X2", ("x", "y", "z"), ["M", "L"], None), ("L", "X2", ("y", "x", "y"), ["M", "S"], "M"),
    ("L", "X4", ("y", "x", "y"), [], "L"), ("L", "X3", ("y", "x", "x"), ["M"], "L"),
    ("L", "X0", ("y", "x", "y"), [], "L"), ("S", "store_L", ("x", "y", "z"), ["L"], "L"),
    ("L", "store_L", ("x", "y", "z"), [], "L")])
def test_decide(who, admit, ans, calls, stored):
    c, src, *_ = decide(item("a", *ans), who, admit, 0.8, "exact")
    assert (c, src) == (calls, stored)


def test_s0_threshold():
    a = item("a", "x", "y", "z", s0=0.8)
    assert decide(a, "S", "X3", 0.8, "exact")[:2] == ([], "S")
    assert decide(a, "S", "X3", 0.9, "exact")[:2] == (["M", "L"], None)
    assert decide(a, "S", "X0", 0.9, "exact")[:2] == ([], None)


def test_cost_once_and_refusal_and_harm():
    a = item("a", "w", "x", "z")                              # three different answers: nothing stored
    b = item("b", "w", "x", "w", group="a", kind="paraphrase")
    d = simulate([a, b], Cfg("X2-R", admit="X2"), 0.5, yes, "exact")
    assert not d.hit.any() and list(d.cost) == [1 + 2 + 4, 1 + 2] and list(d.lat_s.round(3)) == [1.0, 1.0]
    c = item("c", "x", "x", "x", group="a", kind="paraphrase")
    d = simulate([b, c], Cfg("X2-R", admit="X2"), 0.5, yes, "exact")     # agreed wrong answer harms c
    m = metrics(d, 4.0)
    assert d.hit.tolist() == [False, True] and (m["harm_hits"], m["help_hits"], m["wrong_hits"], m["propagated"]) == (1, 0, 1, 1)


def test_delay():
    s = [item(f"i{k}", "x", "x", "x", group="g") for k in range(4)]
    hits = lambda dl: simulate(s, Cfg("X", admit="X1", delay=dl), 0.5, yes, "exact").hit.tolist()
    assert hits(0) == [False, True, True, True] and hits(2) == [False, False, False, True]
