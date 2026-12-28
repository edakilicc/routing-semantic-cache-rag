"""Three-way decision (cache / 20b / 120b), exploratory, validation only (PLAN_UCLU.md). No API calls."""
from __future__ import annotations

import math
import pickle
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import racax_lib as X
from src.cache import Entry, SemanticCache
from src.metrics import normalize_answer

LAMBDAS = (0.0, 0.05, 0.10, 0.20, 0.40)
K = 5


def load(ds, work):
    """Prepared val stream (src.analysis.uclu_prep) with folds."""
    z = pickle.loads((work / f"uclu_stream_{ds}.pkl").read_bytes())
    folds(z["stream"])
    for i in z["stream"]:
        i.ds, i.r1 = ds, "S" if i.p_hat >= z["tau_r"] else "L"
    return z


def folds(stream):
    g = sorted({i.orig_id for i in stream})
    random.Random(X.SEED).shuffle(g)
    f = {x: n % K for n, x in enumerate(g)}
    for i in stream:
        i.fold = f[i.orig_id]


# ---------------------------------------------------------------- features (no gold answer is read here)
def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def x_l(it):
    return [logit(it.p_hat), logit(it.p_qwen)]


def x_c(q, e, src, sim, p_src):
    """q: incoming item; e: owner item of the entry, answered by model src."""
    a = normalize_answer(e.runs[src].answer)
    seen = a and a not in ("yes", "no") and any(f" {a} " in t for t in q.top_text)
    return [sim, float(src == "L"), p_src, float(bool(seen)), float(bool(set(e.support[src]) & set(q.top_ids))), float(q.ds == "musique")]


def right(q, e, src):
    """Label of a candidate: EM for an entry of the same group, else 0."""
    return int(e.group == q.group and q.has_gold and q.score(e.runs[src].answer)[0] == 1)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=X.SEED))


class Fast:
    """A fitted scaler + logistic regression as plain arithmetic."""
    def __init__(self, x, y):
        m = lr().fit(np.asarray(x, float), np.asarray(y, int))
        self.w = m[-1].coef_[0] / m[0].scale_
        self.b = float(m[-1].intercept_[0] - (m[0].mean_ * self.w).sum())

    def __call__(self, x):
        return 1 / (1 + math.exp(-(self.b + float(np.dot(self.w, x)))))


class Predictor:
    """Cross-fitted pL and pC. A model for an excluded fold set never sees any item of those folds."""
    def __init__(self, streams, pairs):
        self.items = streams                                    # {ds: [items]}
        self.pairs = pairs                                      # [(q, e, src, sim)] from the B5 replay
        self._l, self._c, self._k, self._m = {}, {}, {}, {}

    def l_model(self, ds, ex):
        k = (ds, frozenset(ex))
        if k not in self._l:
            t = [i for i in self.items[ds] if i.has_gold and i.fold not in ex]
            self._l[k] = Fast([x_l(i) for i in t], [i.strong.em for i in t])
        return self._l[k]

    def p_model(self, it, src, ex=()):
        """P(src correct | question of it); pL excludes the item's own fold and ex."""
        return it.p_hat if src == "S" else self.l_model(it.ds, {it.fold, *ex})(x_l(it))

    def c_model(self, ex):
        k = frozenset(ex)
        if k not in self._c:
            t = [p for p in self.pairs if p[0].fold not in k and p[1].fold not in k]
            x = [x_c(q, e, s, sim, self.p_model(e, s, {q.fold, *k})) for q, e, s, sim in t]
            self._c[k] = Fast(x, [right(q, e, s) for q, e, s, _ in t])
        return self._c[k]

    def p_cache(self, q, e, src, sim):
        k = (q.ds, q.id, e.id, src)
        if k not in self._m:
            ex = {q.fold, e.fold}
            self._m[k] = self.c_model(ex)(x_c(q, e, src, sim, self.p_model(e, src, ex)))
        return self._m[k]

    def constant(self, q):
        """(mean cache correctness, S cost, L cost relative to C0) in the other folds of the dataset."""
        k = (q.ds, q.fold)
        if k not in self._k:
            y = [right(a, e, s) for a, e, s, _ in self.pairs if a.ds == q.ds and q.fold not in (a.fold, e.fold)]
            t = [i for i in self.items[q.ds] if i.fold != q.fold]
            l = np.mean([i.runs["L"].cost for i in t])
            self._k[k] = float(np.mean(y)), float(np.mean([i.runs["S"].cost for i in t]) / l), 1.0
        return self._k[k]


# ---------------------------------------------------------------- decisions: (choice, extra decision ms)
def rule_k(name, lam, P, t_lr=0.0, p_cache=None):
    """p_cache overrides the cache estimate (tests)."""
    pc = p_cache or P.p_cache

    def f(q, cand):
        base, cs, cl = P.constant(q)
        r1, full = q.t_router_ms, q.t_router_ms + q.t_qwen_ms + t_lr
        if name == "K2":
            if cand:
                return "cache", 0.0
        elif name == "K1" and not cand:
            return q.r1, r1
        u = {"S": q.p_hat - lam * cs, "L": P.p_model(q, "L") - lam * cl}
        ms = full
        if name == "K1":
            u = {q.r1: u[q.r1]}
        if cand:
            u = {"cache": base if name == "K0" else pc(q, *cand), **u}
            ms += 0.0 if name == "K0" else q.t_search_ms + t_lr
        return max(u, key=u.get), ms                            # ties: first = cheapest (cache, S, L)
    return f


def rule_t(name, edit_uses_cache=False):
    def f(q, cand):
        ok = lambda m: q.has_gold and q.runs[m].em == 1
        c = bool(cand) and right(q, *cand[:2]) == 1
        if not q.has_gold and name != "T2":
            return ("cache" if cand and edit_uses_cache else q.r1), q.t_router_ms
        if name == "T1":
            return ("cache" if cand and (c or not ok(q.r1)) else q.r1), q.t_router_ms
        if name == "T2":
            return ("cache" if cand else q.r1 if not q.has_gold else "L" if ok("L") and not ok("S") else "S"), 0.0
        return ("cache" if c else "S" if ok("S") else "L" if ok("L") else "cache" if cand else "S"), 0.0      # T3
    return f


def rule_b(route):
    """Today's rule: every candidate is served; a miss goes to R1's choice or to L."""
    return lambda q, cand: ("cache", 0.0) if cand else (q.r1, q.t_router_ms) if route == "R1" else ("L", 0.0)


def simulate(stream, decide, verifier, store=lambda q, src: True, pairs=None):
    cache, rows, by = SemanticCache(X.TAU_C, policy="cache_all", entity_check=False, verifier=verifier), [], {i.id: i for i in stream}
    for q in stream:
        lk = cache.lookup(q.text, q.emb, q.ents, query_id=q.id)
        cand = (by[lk.entry.item_id], lk.entry.meta["src"], lk.sim) if lk.hit else None
        if pairs is not None and cand:
            pairs.append((q, *cand))
        who, ms = decide(q, cand)
        over = (q.t_embed_ms + lk.lookup_ms + lk.verifier_ms + ms) / 1000
        row = {"item": q.id, "kind": q.kind, "group": q.group, "has_gold": q.has_gold, "hit": who == "cache", "cand": bool(cand),
               "false_hit": False, "entry_item": cand[0].id if cand else None, "entry_src": cand[1] if cand else None,
               "served_by": who, "decision_ms": ms}
        if who == "cache":
            ans = cand[0].runs[cand[1]].answer
            row |= {"false_hit": cand[0].group != q.group, "cost": lk.verifier_cost, "lat_s": over}
        else:
            r = q.runs[who]
            ans = r.answer
            row |= {"cost": r.cost + lk.verifier_cost, "lat_s": r.lat_s + over}
            if ans.strip() and store(q, who):
                cache.add(Entry(question=q.text, embedding=q.emb, answer=ans, model_used=X.PAPER_NAME[who], entities=q.ents,
                                item_id=q.id, meta={"src": who}))
        em = lambda a: q.score(a)[0] if q.has_gold else np.nan
        row["em"], row["f1"] = q.score(ans) if q.has_gold else (np.nan, np.nan)
        row["em_r1"], row["em_cand"] = em(q.runs[q.r1].answer), em(cand[0].runs[cand[1]].answer) if cand else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(d, c0):
    g, h, lat = d[d.has_gold], d[d.hit], d.lat_s.to_numpy(float)
    gh, sk = h[h.has_gold], d[d.cand & ~d.hit]
    harm = lambda x: int(((x.em_cand == 0) & (x.em_r1 == 1)).sum())
    help_ = lambda x: int(((x.em_cand == 1) & (x.em_r1 == 0)).sum())
    return {"EM": g.em.mean(), "F1": g.f1.mean(), "cost_pct_C0": 100 * d.cost.mean() / c0, "mean_lat_s": np.nanmean(lat),
            "p95_lat_s": np.nanpercentile(lat, 95), "hit_rate": d.hit.mean(), "share_S": (d.served_by == "S").mean(),
            "share_L": (d.served_by == "L").mean(), "n_hits": len(h), "n_gold_hits": len(gh), "n_gold": len(g),
            "wrong_hits": int((gh.em == 0).sum()), "wrong_rate": (gh.em == 0).mean() if len(gh) else np.nan,
            "harm_hits": harm(gh), "help_hits": help_(gh), "edit_false_hits": int((h.kind == "edit").sum()),
            "skipped": len(sk), "skipped_edit": int((sk.kind == "edit").sum()), "skipped_harm": harm(sk), "skipped_help": help_(sk),
            "decision_ms": d.decision_ms.mean() if "decision_ms" in d else np.nan}
