"""Unit tests:  python -m pytest -q src/analysis/hizli_tests.py"""
import numpy as np

from src.analysis.hizli_lib import FCfg, grid, race, simulate
from src.analysis.hizli_run import Ledger
from src.replay import Item, Run


def item(id_, m_lat, group=None):
    r = lambda a, c, l: Run(a, None, None, c, c, l, 1, 0)
    it = Item(id_, id_, "original" if group is None else "paraphrase", group or id_, group or id_, "x", [], r("s", 1.0, 1.0), r("x", 4.0, 2.0))
    it.runs = {"S": it.small, "L": it.strong, "M": r("m", 0.5, m_lat)}
    it.emb = np.array([1, 0], np.float32)
    return it


def test_race():
    c = FCfg("", T=3, F="L")
    assert race(item("a", 3.0).runs, c) == ("M", 3.0, 0.5, False)           # in time: fallback never starts or costs
    assert race(item("a", 4.0).runs, c) == ("M", 4.0, 4.5, True)            # M late but before the fallback; both paid
    assert race(item("a", 9.0).runs, c) == ("L", 5.0, 4.5, True)
    assert race(item("a", 0.5).runs, FCfg("", T=0, F="S")) == ("M", 0.5, 1.5, True)
    assert race(item("a", 9.0).runs, FCfg("")) == ("M", 9.0, 0.5, False)
    assert len({c.name for c in grid("M")}) == 24


def test_store_and_free():
    yes = lambda e, q: (True, 0.0, 0.0)
    s = [item("a", 9.0), item("b", 9.0, "a")]
    d = simulate(s, FCfg("", T=3, F="L", store="M"), yes)
    assert d.answer.tolist() == ["x", "m"] and d.hit.tolist() == [False, True] and d.em_free.tolist() == [1, 1]
    d = simulate(s, FCfg("", T=3, F="L", store="V"), yes)
    assert d.answer.tolist() == ["x", "x"] and d.cost.tolist() == [4.5, 0.0]
    assert not simulate(s, FCfg("", T=3, F="L", delay=1), yes).hit.any()


def test_budget_guard(tmp_path):
    b = Ledger(tmp_path, cap=1.0, reserve=0.02)
    b.add(0.97)
    assert b.room() and not (b.add(0.02) or b.room())
