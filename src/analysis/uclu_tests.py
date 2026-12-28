"""Unit tests:  python -m pytest -q src/analysis/uclu_tests.py"""
import copy

import numpy as np
import pytest

from src.analysis import uclu_lib as U
from src.replay import Item, Run


def yes(e, q):
    return True, 0.01, 0.0


@pytest.fixture
def stream():
    rng, out = np.random.default_rng(0), []
    for n in range(60):
        v = rng.normal(size=12)
        for kind, sfx in (("original", ""), ("paraphrase", "p"), ("edit", "e")):
            gold = f"g{n}" if kind != "edit" else None
            ans = [f"g{n}" if rng.random() < p else f"w{n}" for p in (0.5, 0.6)]
            em = [float(a == gold) if gold else None for a in ans]
            i = Item(f"{n}{sfx}", f"{n}{sfx}", kind, f"{n}", f"{n}{sfx}" if kind == "edit" else f"{n}", gold, [],
                     Run(ans[0], em[0], em[0], 1.0, 1.0, 1.0, 1, 0), Run(ans[1], em[1], em[1], 4.0, 4.0, 2.0, 1, 0))
            i.runs, i.support = {"S": i.small, "L": i.strong}, {"S": ["d1"], "L": ["d2"]}
            e = v + 0.01 * rng.normal(size=12)
            i.emb = (e / np.linalg.norm(e)).astype(np.float32)
            i.p_hat, i.p_qwen, i.ds = float(rng.random()), float(rng.random()), "hotpotqa"
            i.r1 = "S" if i.p_hat >= 0.5 else "L"
            i.top_ids, i.top_text, i.t_qwen_ms, i.t_search_ms = ["d1"], [f" x g{n} y "], 0.0, 0.0
            out.append(i)
    U.folds(out)
    return out


def predictor(s):
    pairs = []
    b5 = U.simulate(s, U.rule_b("R1"), yes, pairs=pairs)
    return b5, U.Predictor({"hotpotqa": s}, pairs), pairs


def test_group_in_one_fold(stream):
    by = {}
    for i in stream:
        by.setdefault(i.orig_id, set()).add(i.fold)
    assert all(len(f) == 1 for f in by.values()) and {i.fold for i in stream} == set(range(5))


def test_gold_not_in_features(stream):
    _, _, pairs = predictor(stream)
    other = copy.deepcopy(pairs)
    for q, e, *_ in other:
        for i in (q, e):
            i.gold, i.aliases, i._memo = "changed", ["changed"], {}
            for r in i.runs.values():
                r.em = r.f1 = 1.0 - (r.em or 0.0)
    assert [U.x_c(q, e, s, sim, 0.5) + U.x_l(q) for q, e, s, sim in pairs] == [U.x_c(q, e, s, sim, 0.5) + U.x_l(q) for q, e, s, sim in other]


def test_prediction_ignores_own_fold_labels(stream):
    _, P, pairs = predictor(stream)
    q, e, s, sim = pairs[0]
    a = P.p_cache(q, e, s, sim), P.p_model(q, "L")
    for i in stream:
        if i.fold in (q.fold, e.fold) and i.has_gold:
            i.gold, i._memo, i.strong.em = "changed", {}, 1.0 - i.strong.em
    P2 = U.Predictor({"hotpotqa": stream}, pairs)
    assert (P2.p_cache(q, e, s, sim), P2.p_model(q, "L")) == a


def test_k1_with_pc_one_is_b5(stream):
    b5, P, _ = predictor(stream)
    k1 = U.simulate(stream, U.rule_k("K1", 0.1, P, p_cache=lambda *a: 1.0), yes)
    c = ["item", "hit", "served_by", "entry_item", "entry_src", "cost"]
    assert k1[c].equals(b5[c]) and k1.em.equals(b5.em) and b5.hit.any()


def test_cost_counted_once(stream):
    _, P, _ = predictor(stream)
    for r in ("K1", "K2", "K3", "K0"):
        d = U.simulate(stream, U.rule_k(r, 0.05, P), yes)
        v = 0.01 * d.cand                                         # each candidate was verified once
        want = d.served_by.map({"cache": 0.0, "S": 1.0, "L": 4.0}) + v
        assert np.allclose(d.cost, want)


def test_ceilings(stream):
    m = {n: U.simulate(stream, U.rule_t(n), yes) for n in ("T1", "T2", "T3")}
    d = m["T3"]
    byid = {i.id: i for i in stream}
    assert all(r.em == 1 for r in d.itertuples() if r.has_gold and any(x.em == 1 for x in byid[r.item].runs.values()))
    assert not d[d.kind == "edit"].hit.any() and not m["T1"][m["T1"].kind == "edit"].hit.any()
    t1 = m["T1"]
    assert not ((t1.hit) & (t1.em == 0) & (t1.em_r1 == 1)).any()
