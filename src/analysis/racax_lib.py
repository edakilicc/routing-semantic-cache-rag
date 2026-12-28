"""RACA-X, exploratory, validation only (PLAN_RACAX.md). No API calls; test records are never parsed.

S = gpt-oss-20b, L = gpt-oss-120b, M = Qwen4-35B-A3B. Data loading, agreement rules, replay and metrics.
"""
from __future__ import annotations

import json
import pickle
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

import src.replay_p2 as RP
import src.routing_p2 as RT
from src.cache import Entry, SemanticCache
from src.config import ROOT
from src.metrics import f1_score, normalize_answer

DATASETS = ("hotpotqa", "musique")
TAU_C, SEED, N_BOOT = 0.90, 42, 2000
RES = ROOT / "results"
PAPER_NAME = {"S": "small", "M": "small", "L": "strong"}      # M is the small model of the Qwen4 pair


def read_val_jsonl(path):
    """read_jsonl that drops test lines before parsing them."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip() and '"split": "test"' not in x]


RP.read_jsonl = RT.read_jsonl = read_val_jsonl


# ---------------------------------------------------------------- agreement
RULES = {"exact": lambda a, b: normalize_answer(a) == normalize_answer(b),
         "f1_0.6": lambda a, b: f1_score(a, b)[0] >= 0.6,
         "f1_0.8": lambda a, b: f1_score(a, b)[0] >= 0.8}


def agree(a, b, rule) -> bool:
    """An empty (normalised) answer agrees with nothing."""
    if not normalize_answer(a or "") or not normalize_answer(b or ""):
        return False
    return bool(RULES[rule](a, b))


def majority(served, m, judge, rule):
    """2 of 3 after `served` and `m` disagreed. Returns the source whose answer is stored, or None:
    'served' if the judge confirms it, 'M' if the judge sides with M."""
    if agree(served, judge, rule):
        return "served"
    if agree(m, judge, rule):
        return "M"
    return None


# ---------------------------------------------------------------- settings
@dataclass(frozen=True)
class Cfg:
    name: str
    route: str = "R1"              # R1 | L | M : who answers a miss
    cache: bool = True
    admit: str = "all"             # all strong raca | X1 X2 X3 X4 X0 | store_M store_L | random
    t: float = float("nan")
    base: str = ""                 # random: the X rule whose candidates and calls are kept
    rate: float = float("nan")
    delay: int = 0


B_CFGS = [Cfg("B0", "L", False), Cfg("B1", "R1", False), Cfg("B2", "L"), Cfg("B3", admit="strong"),
          Cfg("B4", admit="raca"), Cfg("B5"), Cfg("B6", admit="store_M"), Cfg("B7", "M"),
          Cfg("B8", admit="store_L")]
X_CFGS = ([Cfg("X1-R", admit="X1"), Cfg("X1-L", "L", admit="X1"), Cfg("X2-R", admit="X2"),
           Cfg("X2-L", "L", admit="X2")]
          + [Cfg(f"X3({t})", admit="X3", t=t) for t in (0.6, 0.7, 0.8, 0.9)]
          + [Cfg(f"X4({t})", admit="X4", t=t) for t in (0.6, 0.7, 0.8, 0.9)]
          + [Cfg(f"X0({t})", admit="X0", t=t) for t in (0.5, 0.6, 0.7, 0.8)])


def decide(it, who, admit, t, rule):
    """(models called in the background, source of the stored answer or None, candidate source, approvals)."""
    A = it.runs[who].answer
    if admit == "all":
        return [], who, who, who
    if admit == "strong":
        return [], who if who == "L" else None, who, who
    if admit in ("store_M", "store_L"):
        z = admit[-1]
        return ([] if who == z else [z]), z, z, z
    if admit == "X0" or (admit in ("X3", "X4") and who == "S" and it.s0 >= t):
        ok = who == "L" or it.s0 >= t
        return [], who if ok else None, who, who
    if admit == "X4" and who == "L":
        return [], who, who, who
    calls = ["M"]                                               # X1, X2 and the checked part of X3/X4
    if agree(A, it.runs["M"].answer, rule):
        return calls, who, who, f"{who}+M"
    if admit == "X1":
        return calls, None, who, ""
    judge = "L" if who == "S" else "S"
    calls.append(judge)
    m = majority(A, it.runs["M"].answer, it.runs[judge].answer, rule)
    if m == "served":
        return calls, who, who, f"{who}+{judge}"
    if m == "M":
        return calls, "M", "M", f"M+{judge}"
    return calls, None, who, ""


def simulate(stream, c: Cfg, tau_r, verifier, rule, u=None):
    cache = None
    if c.cache:
        cache = SemanticCache(TAU_C, policy="raca" if c.admit == "raca" else "cache_all",
                              tau_adm=tau_r if c.admit == "raca" else None, entity_check=False,
                              verifier=verifier)
    pending, rows = deque(), []
    for n, it in enumerate(stream):
        while pending and pending[0][0] <= n:                   # entry of item k is visible from k + 1 + delay
            cache.add(pending.popleft()[1])
        r1 = "S" if it.p_hat >= tau_r else "L"
        free = {"R1": r1, "L": "L", "M": "M"}[c.route]          # answer without the cache
        row = {"item": it.id, "kind": it.kind, "group": it.group, "has_gold": it.has_gold, "hit": False,
               "false_hit": False, "entry_item": None, "entry_src": None, "approved": None, "bypass": False,
               "free": free, "bg_calls": "", "bg_cost": 0.0, "bg_lat_s": float("nan"), "stored": None}
        over = v_cost = 0.0
        hit, routed = None, False
        if cache is not None:
            lk = cache.lookup(it.text, it.emb, it.ents, query_id=it.id)
            over, v_cost, hit = it.t_embed_ms + lk.lookup_ms + lk.verifier_ms, lk.verifier_cost, lk.entry
            if hit is not None and c.admit == "raca" and hit.model_used == "small":
                over, routed = over + it.t_router_ms, True
                if SemanticCache.bypass(hit, it.p_hat, tau_r):
                    row["bypass"], hit = True, None
        if hit is not None:
            row.update(hit=True, served_by="cache", entry_item=hit.item_id, entry_src=hit.meta["src"],
                       approved=hit.meta["approved"], false_hit=hit.meta["group"] != it.group,
                       answer=hit.answer, cost=v_cost, lat_s=over / 1000)
        else:
            who = free
            if c.route == "R1" and not routed:
                over += it.t_router_ms
            run = it.runs[who]
            row.update(served_by=who, answer=run.answer, cost=run.cost + v_cost, lat_s=run.lat_s + over / 1000)
            if cache is not None:
                admit = c.base if c.admit == "random" else c.admit
                calls, src, cand, appr = decide(it, who, "all" if admit == "raca" else admit, c.t, rule)
                assert len({who, *calls}) == 1 + len(calls)     # no model is paid twice for one item
                if c.admit == "random":
                    src, appr = (cand, "random") if u[it.id] < c.rate else (None, "")
                if calls:
                    row["bg_calls"], row["bg_cost"] = "+".join(calls), sum(it.runs[m].cost for m in calls)
                    row["bg_lat_s"] = sum(it.runs[m].lat_s for m in calls)
                    row["cost"] += row["bg_cost"]
                if src is not None and it.runs[src].answer.strip():
                    row["stored"] = src
                    pending.append((n + 1 + c.delay, Entry(
                        question=it.text, embedding=it.emb, answer=it.runs[src].answer, model_used=PAPER_NAME[src],
                        p_hat=it.p_hat, entities=it.ents, item_id=it.id,
                        meta={"group": it.group, "src": src, "approved": appr})))
        row["em"], row["f1"] = it.score(row["answer"]) if it.has_gold else (np.nan, np.nan)
        row["em_free"] = it.score(it.runs[free].answer)[0] if it.has_gold else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(d, c0_cost):
    g, h = d[d.has_gold], d[d.hit]
    gh = h[h.has_gold]
    wrong = gh.em == 0
    miss, lat = d[~d.hit], d.lat_s.to_numpy(float)
    m = {"EM": g.em.mean(), "F1": g.f1.mean(), "cost_per_q": d.cost.mean(), "cost_pct_C0": 100 * d.cost.mean() / c0_cost,
         "mean_lat_s": np.nanmean(lat), "p95_lat_s": np.nanpercentile(lat, 95), "hit_rate": d.hit.mean(),
         "n_hits": len(h), "n_gold_hits": len(gh), "n_gold": len(g),
         "propagated": int((wrong & ~gh.false_hit.astype(bool) & gh.entry_src.isin(["S", "M"])).sum()),
         "wrong_hits": int(wrong.sum()), "wrong_rate": wrong.mean() if len(gh) else np.nan,
         "wrong_per_all_hits": wrong.sum() / len(h) if len(h) else np.nan,
         "false_hits": int(h.false_hit.sum()), "edit_false_hits": int((h.kind == "edit").sum()),
         "harm_hits": int((wrong & (gh.em_free == 1)).sum()), "help_hits": int(((gh.em == 1) & (gh.em_free == 0)).sum()),
         "EM_free": g.em_free.mean(), "admit_rate": miss.stored.notna().mean(),
         "bg_cost_pct_C0": 100 * d.bg_cost.mean() / c0_cost,
         "bg_mean_lat_s": miss.bg_lat_s.mean() if miss.bg_lat_s.notna().any() else 0.0,
         "bg_share_of_misses": (miss.bg_calls != "").mean()}
    assert abs((m["help_hits"] - m["harm_hits"]) / len(g) - (m["EM"] - m["EM_free"])) < 1e-9
    return m


# ---------------------------------------------------------------- cached val stream
def load_stream(ds, cache_dir):
    return pickle.loads((cache_dir / f"racax_stream_{ds}.pkl").read_bytes())
