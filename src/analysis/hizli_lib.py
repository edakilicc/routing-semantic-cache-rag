"""Fast Qwen4, exploratory, validation only (PLAN_HIZLI.md): fallback race and cache replay.

M = logged Qwen4 runs, H = new Qwen4 runs (logs/hizli_*), S = 20b, L = 120b. Uses the RACA-X loader (test lines
are dropped before parsing) and metrics unchanged.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analysis import racax_lib as X
from src.cache import Entry, SemanticCache


@dataclass(frozen=True)
class FCfg:
    name: str
    m: str = "M"                   # M | H
    T: float | None = None         # None: no fallback
    F: str = "L"
    store: str = "V"               # M: always the Qwen4 answer, V: the served answer
    cache: bool = True
    delay: int = 0


def grid(m):
    return [FCfg(f"{m} T={T} {F} {s}", m, T, F, s) for T in (0, 1, 2, 3, 4, 6) for F in "LS" for s in ("M", "V")]


def race(runs, c: FCfg):
    """(who serves, latency s, cost, fallback started)"""
    m = runs[c.m]
    if c.T is None or m.lat_s <= c.T:
        return c.m, m.lat_s, m.cost, False
    f = runs[c.F]
    end = c.T + f.lat_s
    who, lat = (c.m, m.lat_s) if m.lat_s <= end else (c.F, end)
    return who, lat, m.cost + f.cost, True


def simulate(stream, c: FCfg, verifier):
    cache = SemanticCache(X.TAU_C, policy="cache_all", entity_check=False, verifier=verifier) if c.cache else None
    pending, rows = deque(), []
    for n, it in enumerate(stream):
        while pending and pending[0][0] <= n:
            cache.add(pending.popleft()[1])
        free, lat, cost, started = race(it.runs, c)
        row = {"item": it.id, "kind": it.kind, "group": it.group, "has_gold": it.has_gold, "hit": False, "false_hit": False,
               "entry_item": None, "entry_src": None, "free": free, "bg_calls": "", "bg_cost": 0.0, "bg_lat_s": np.nan,
               "stored": None, "fallback": False}
        over = v_cost = 0.0
        hit = None
        if cache is not None:
            lk = cache.lookup(it.text, it.emb, it.ents, query_id=it.id)
            over, v_cost, hit = it.t_embed_ms + lk.lookup_ms + lk.verifier_ms, lk.verifier_cost, lk.entry
        if hit is not None:
            row.update(hit=True, served_by="cache", entry_item=hit.item_id, entry_src=hit.meta["src"],
                       false_hit=hit.meta["group"] != it.group, answer=hit.answer, cost=v_cost, lat_s=over / 1000)
        else:
            row.update(served_by=free, answer=it.runs[free].answer, cost=cost + v_cost, lat_s=lat + over / 1000, fallback=started)
            src = c.m if c.store == "M" else free
            if cache is not None and it.runs[src].answer.strip():
                row["stored"] = src
                pending.append((n + 1 + c.delay, Entry(
                    question=it.text, embedding=it.emb, answer=it.runs[src].answer, model_used=X.PAPER_NAME.get(src, "small"),
                    entities=it.ents, item_id=it.id, meta={"group": it.group, "src": "M" if src == "H" else src})))
        row["em"], row["f1"] = it.score(row["answer"]) if it.has_gold else (np.nan, np.nan)
        row["em_free"] = it.score(it.runs[free].answer)[0] if it.has_gold else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(d, c0):
    miss = d[~d.hit]
    return {**X.metrics(d, c0), "fallback_started": miss.fallback.mean() if "fallback" in d else np.nan,
            "served_by_M": miss.served_by.isin(["M", "H"]).mean()}
