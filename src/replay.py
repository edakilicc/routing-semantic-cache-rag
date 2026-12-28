"""Offline replay of question streams and threshold selection (steps 4.4 and 5.1,
PLAN.md decision 24). No API call.

  python -m src.replay hotpotqa            # val only: grid, selection, decomposition, plots
  python -m src.replay musique

The test split is locked (decision 16): `--split test` needs `--unlock-test`, which is used
only after the thresholds are fixed in PLAN.md and the user has approved.

A stream = the split's original questions + its cache-eval paraphrases and near-miss edits,
each derived item placed at a random point after its original (seed 42). When a
configuration sends an item to a model, that model's logged run is used (answer, EM/F1,
cost, latency). Embedding, entity extraction and routing are run for real once per item and
their measured time is added; cache lookups (src/cache.py) run for real in every replay.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.cache import EntityExtractor, Entry, SemanticCache
from src.config import ROOT, load_config
from src.data import load_dataset
from src.logging_utils import read_jsonl
from src.metrics import score_answer

EM_TOL = 0.02
TAU_C_GRID = [round(0.80 + 0.01 * i, 2) for i in range(20)]
N_BOOT = 2000
N_RANDOM = 1000
B_FACTORS = (0.50, 0.70, 0.85, 1.00)
L_FACTORS = (0.80, 1.00, math.inf)
CASCADE_FEATURES = ["n_searches", "log1p_answer_words", "rejected", "p_hat"]


# ---------------------------------------------------------------- data
@dataclass
class Run:
    answer: str
    em: float | None
    f1: float | None
    cost: float
    cost_nodisc: float           # cached input tokens at the full input price
    lat_s: float                 # NaN if invalid (decision 18)
    n_searches: int
    rejected: int


@dataclass
class Item:
    id: str
    text: str
    kind: str                    # original | paraphrase | edit
    orig_id: str
    group: str                   # intent group
    gold: str | None
    aliases: list[str]
    small: Run
    strong: Run
    cosine_to_orig: float | None = None
    key: float = 0.0
    emb: np.ndarray | None = None
    ents: tuple = ()
    p_hat: float = float("nan")
    casc: float = float("nan")
    t_embed_ms: float = 0.0
    t_router_ms: float = 0.0
    t_entity_ms: float = 0.0
    _memo: dict = field(default_factory=dict)

    @property
    def has_gold(self) -> bool:
        return bool(self.gold)

    def score(self, answer: str) -> tuple[float, float]:
        if answer not in self._memo:
            s = score_answer(answer, self.gold, aliases=self.aliases)
            self._memo[answer] = (s["em"], s["f1"])
        return self._memo[answer]


def _run(r: dict, cfg: dict) -> Run:
    model = r["model"]
    p = cfg["prices"]["groq"][model]
    nodisc = r["cost_usd"] + (r.get("cached_input_tokens") or 0) * (p["input"] - p["cached_input"]) / 1e6
    timeout = cfg["api"]["timeout_s"] * 1000
    valid = all((s.get("llm_latency_ms") or 0) <= timeout for s in r["steps"])
    sc = r.get("scores") or {}
    return Run(answer=(r.get("answer") or "").strip(), em=sc.get("em"), f1=sc.get("f1"),
               cost=r["cost_usd"], cost_nodisc=nodisc,
               lat_s=r["latency_ms"] / 1000 if valid else float("nan"),
               n_searches=r.get("n_searches") or 0, rejected=r.get("n_rejected_calls") or 0)


def _latest(path, split: str) -> dict:
    out = {}
    for r in read_jsonl(path):
        if r["split"] != split:          # other splits (incl. test when locked) are not kept
            continue
        out[(r["qid"], r["model"])] = r
    return out


def load_items(dataset: str, split: str, cfg: dict) -> list[Item]:
    small, strong = cfg["models"]["small"], cfg["models"]["strong"]
    qs = {q.qid: q for q in load_dataset(dataset)[0]}
    logs = _latest(ROOT / "logs" / f"main_{dataset}.jsonl", split)
    logs.update(_latest(ROOT / "logs" / f"cache_eval_{dataset}.jsonl", split))
    items = []
    for q in sorted((q for q in qs.values() if q.split == split), key=lambda q: q.qid):
        items.append(Item(q.qid, q.question, "original", q.qid, q.qid, q.answer,
                          list(q.answer_aliases), _run(logs[(q.qid, small)], cfg),
                          _run(logs[(q.qid, strong)], cfg)))
    for it in read_jsonl(ROOT / "data" / dataset / "cache_eval.jsonl"):
        if it["split"] != split or it["type"] == "near_miss_pair":   # pairs are originals
            continue
        kind = "paraphrase" if it["type"] == "paraphrase" else "edit"
        items.append(Item(it["id"], it["question"], kind, it["orig_id"],
                          it["orig_id"] if kind == "paraphrase" else it["id"],
                          it.get("gold") or None, list(it.get("gold_aliases") or []),
                          _run(logs[(it["id"], small)], cfg), _run(logs[(it["id"], strong)], cfg),
                          cosine_to_orig=it["cosine_to_orig"]))
    return items


def stream_order(items: list[Item], seed: int) -> list[Item]:
    """Originals in random order; each derived item at a random point after its original."""
    rng = random.Random(seed)
    orig = [i for i in items if i.kind == "original"]
    rng.shuffle(orig)
    key = {}
    for n, it in enumerate(orig):
        it.key = n / len(orig)
        key[it.id] = it.key
    for it in sorted((i for i in items if i.kind != "original"), key=lambda i: i.id):
        it.key = rng.uniform(key[it.orig_id], 1.0)
    return sorted(items, key=lambda i: (i.key, i.kind != "original", i.id))


# ---------------------------------------------------------------- per-item features
def load_router(dataset: str, cfg: dict):
    with open(ROOT / cfg["routing"][dataset]["router"], "rb") as f:
        return pickle.load(f)


def prepare(items: list[Item], dataset: str, cfg: dict) -> None:
    """Embedding, entities, router p_hat, each timed per item (real execution)."""
    from src.retrieval import embed
    from src.routing_v2 import FeatureExtractor
    router = load_router(dataset, cfg)
    assert router["variant"] == "A" and not router["uses_embedding"]
    fx, ex = FeatureExtractor(dataset), EntityExtractor()
    embed(["warm up"]); fx(["warm up"]); ex("warm up")
    for it in items:
        t0 = time.perf_counter(); it.emb = embed([it.text])[0]
        t1 = time.perf_counter(); h = fx([it.text]); it.p_hat = float(router["model"].predict_proba(h)[0, 1])
        t2 = time.perf_counter(); it.ents = ex(it.text)
        t3 = time.perf_counter()
        it.t_embed_ms, it.t_router_ms, it.t_entity_ms = ((t1 - t0) * 1e3, (t2 - t1) * 1e3,
                                                         (t3 - t2) * 1e3)


# ---------------------------------------------------------------- cascade confidence (C5)
def cascade_x(run: Run, p_hat: float) -> list[float]:
    return [run.n_searches, math.log1p(len(run.answer.split())), float(run.rejected > 0), p_hat]


def fit_cascade(dataset: str, cfg: dict):
    """LogisticRegression (C=1) on router_train 20b runs; router p_hat out-of-fold."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.routing_v2 import FEATURE_NAMES, make_model
    seed, small = cfg["seed"], cfg["models"]["small"]
    feats = pd.read_csv(ROOT / "results" / f"router_{dataset}_v2_features.csv")
    feats = feats[feats.split == "router_train"].reset_index(drop=True)
    logs = _latest(ROOT / "logs" / f"main_{dataset}.jsonl", "router_train")
    runs = [_run(logs[(q, small)], cfg) for q in feats.qid]
    y = np.array([int(r.em == 1) for r in runs])
    router = load_router(dataset, cfg)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    base = CalibratedClassifierCV(make_model("A", router["C"], 0, seed), method="sigmoid", cv=cv)
    p_oof = cross_val_predict(base, feats[FEATURE_NAMES].to_numpy(), y, cv=cv,
                              method="predict_proba")[:, 1]
    X = np.array([cascade_x(r, p) for r, p in zip(runs, p_oof)])
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=5000, random_state=seed)).fit(X, y)
    lr = model[-1]
    return model, {"n_train": len(y), "positive_rate": float(y.mean()),
                   "coef_standardised": dict(zip(CASCADE_FEATURES, map(float, lr.coef_[0]))),
                   "intercept": float(lr.intercept_[0])}


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).sum()
                     for b in range(n_bins) if (bins == b).any()) / len(y))


# ---------------------------------------------------------------- simulation
@dataclass
class Setting:
    config: str                       # C0 C1 C2 C3 C4 C5 small_only oracle
    tau_r: float = float("nan")
    tau_c: float = float("nan")
    entity: bool | None = None
    tau_adm: float = float("nan")
    tau_casc: float = float("nan")
    ordinal: bool = False             # post-hoc exploratory check, off in all main configs
    policy: str | None = None         # C3 only: "cache_strong_only" (decision 27 comparison)

    def as_dict(self):
        d = {"config": self.config, "tau_r": self.tau_r, "tau_c": self.tau_c,
             "entity_check": self.entity, "tau_adm": self.tau_adm, "tau_casc": self.tau_casc,
             "ordinal_check": self.ordinal}
        if self.policy is not None:
            d["policy"] = self.policy
        return d


def simulate(stream: list[Item], s: Setting, verifier=None) -> list[dict]:
    """verifier: optional (post-hoc, exploratory) callable for SemanticCache; its cost and
    latency are added to the query that triggered the calls."""
    cache = None
    if s.config in ("C2", "C3", "C4"):
        policy = "raca" if s.config == "C4" else "cache_all"
        if s.policy is not None:
            assert s.config == "C3" and s.policy in ("cache_all", "cache_strong_only")
            policy = s.policy
        cache = SemanticCache(s.tau_c, policy=policy,
                              tau_adm=s.tau_adm if s.config == "C4" else None,
                              entity_check=bool(s.entity), ordinal_check=s.ordinal,
                              verifier=verifier)
    rows = []
    for it in stream:
        row = {"item": it.id, "kind": it.kind, "group": it.group, "has_gold": it.has_gold,
               "hit": False, "false_hit": False, "bypass": False, "entry_model": None,
               "entry_item": None, "sim": float("nan"), "escalated": False,
               "admission": None, "lookup_ms": float("nan"), "bypassed_entry_item": None,
               "embed_ms": 0.0, "entity_ms": 0.0, "router_ms": 0.0, "rejected_by": ""}
        over = 0.0
        v_cost = 0.0
        hit = None
        if cache is not None:
            over += it.t_embed_ms + (it.t_entity_ms if s.entity else 0.0)
            row["embed_ms"], row["entity_ms"] = it.t_embed_ms, (it.t_entity_ms if s.entity else 0.0)
            lk = cache.lookup(it.text, it.emb, it.ents, query_id=it.id)
            over += lk.lookup_ms + lk.verifier_ms
            row["lookup_ms"] = lk.lookup_ms
            row["rejected_by"] = ",".join(lk.rejected_by)
            v_cost = lk.verifier_cost
            row["sim"] = lk.sim
            if lk.hit:
                hit = lk.entry
                if s.config == "C4" and hit.model_used == "small":
                    over += it.t_router_ms                     # p_hat needed for the reuse rule
                    row["router_ms"] += it.t_router_ms
                    if SemanticCache.bypass(hit, it.p_hat, s.tau_r):
                        row["bypass"], row["bypassed_entry_item"] = True, hit.item_id
                        row["bypassed_answer"] = hit.answer
                        hit = None
        if hit is not None:
            row.update(hit=True, served_by="cache", entry_model=hit.model_used,
                       entry_item=hit.item_id, false_hit=hit.meta["group"] != it.group,
                       answer=hit.answer, cost=0.0, cost_nodisc=0.0, lat_s=over / 1000)
        else:
            if s.config in ("C0", "C2"):
                who = "strong"
            elif s.config == "small_only":
                who = "small"
            elif s.config == "oracle":
                who = "small" if it.small.em == 1 else "strong"
            elif s.config == "C5":
                over += it.t_router_ms
                row["router_ms"] += it.t_router_ms
                esc = (not it.small.answer) or it.casc < s.tau_casc
                row["escalated"] = esc
                who = "strong" if esc else "small"
            else:                                            # C1 C3 C4: router on a miss
                if not (s.config == "C4" and row["bypass"]):
                    over += it.t_router_ms
                    row["router_ms"] += it.t_router_ms
                who = "small" if it.p_hat >= s.tau_r else "strong"
            run = it.small if who == "small" else it.strong
            cost, nod, lat = run.cost, run.cost_nodisc, run.lat_s
            if row["escalated"]:
                cost = it.small.cost + it.strong.cost
                nod = it.small.cost + it.strong.cost_nodisc
                lat = it.small.lat_s + it.strong.lat_s
            row.update(served_by=who, answer=run.answer, cost=cost, cost_nodisc=nod,
                       lat_s=lat + over / 1000)
            if cache is not None:
                row["admission"] = cache.add(Entry(
                    question=it.text, embedding=it.emb, answer=run.answer, model_used=who,
                    p_hat=it.p_hat, entities=it.ents, item_id=it.id, meta={"group": it.group}))
        row["cost"] += v_cost
        row["cost_nodisc"] += v_cost
        row["verifier_cost"] = v_cost
        row["overhead_ms"] = over
        if it.has_gold:
            row["em"], row["f1"] = it.score(row["answer"])
            row["em_c0"] = it.strong.em
        else:
            row["em"] = row["f1"] = row["em_c0"] = float("nan")
        row["category"] = category(row)
        rows.append(row)
    return rows


def category(r: dict) -> str | None:
    """Source of a difference from C0 on a gold item (decision 24 (8))."""
    if not r["has_gold"] or r["em"] == r["em_c0"]:
        return None
    if r["hit"]:
        if r["false_hit"]:
            return "cache_false_hit"
        return "error_propagation" if r["entry_model"] == "small" else "strong_entry_reuse"
    if r["served_by"] == "small":
        return "routing"
    raise AssertionError(f"strong model answered {r['item']} but EM differs from C0")


def summarise(rows: list[dict]) -> dict:
    d = pd.DataFrame(rows)
    g = d[d.has_gold]
    lat = d.lat_s.to_numpy(dtype=float)
    hits = d[d.hit]
    para = d[d.kind == "paraphrase"]
    edits = d[d.kind == "edit"]
    same_small_wrong = hits[(~hits.false_hit) & (hits.entry_model == "small") & hits.has_gold
                            & (hits.em == 0)]
    return {"n_items": len(d), "n_gold": len(g), "EM": g.em.mean(), "F1": g.f1.mean(),
            "cost_usd": d.cost.sum(), "cost_per_q": d.cost.mean(),
            "cost_nodisc_usd": d.cost_nodisc.sum(),
            "mean_lat_s": float(np.nanmean(lat)), "p95_lat_s": float(np.nanpercentile(lat, 95)),
            "n_lat_invalid": int(np.isnan(lat).sum()),
            "share_small": float((d.served_by == "small").mean()),
            "share_escalated": float(d.escalated.mean()),
            "hit_rate": float(d.hit.mean()), "n_hits": int(d.hit.sum()),
            "n_false_hits": int(hits.false_hit.sum()),
            "false_hit_rate": float(hits.false_hit.mean()) if len(hits) else 0.0,
            "propagated_errors": int(len(same_small_wrong)),
            "n_bypass": int(d.bypass.sum()),
            "para_hit_rate": float(para.hit.mean()) if len(para) else float("nan"),
            "edit_false_hits": int(edits.hit.sum()), "n_edits": len(edits),
            "false_hit_rate_ci95": wilson(int(hits.false_hit.sum()), len(hits)),
            "edit_false_hit_rate": float(edits.hit.mean()) if len(edits) else float("nan"),
            "edit_false_hit_ci95": wilson(int(edits.hit.sum()), len(edits)),
            "mean_overhead_ms": float(d.overhead_ms.mean())}


def decomposition(rows: list[dict]) -> dict:
    d = pd.DataFrame(rows)
    g = d[d.has_gold]
    n = len(g)
    out = {}
    for cat in ("routing", "cache_false_hit", "error_propagation", "strong_entry_reuse"):
        c = g[g.category == cat]
        loss, gain = int((c.em < c.em_c0).sum()), int((c.em > c.em_c0).sum())
        out[cat] = {"losses": loss, "gains": gain, "net_em_points": 100 * (gain - loss) / n}
    out["net_em_points_total"] = 100 * (g.em.mean() - g.em_c0.mean())
    assert abs(sum(v["net_em_points"] for k, v in out.items() if isinstance(v, dict))
               - out["net_em_points_total"]) < 1e-9
    return out


# ---------------------------------------------------------------- selection
CONSERVATIVE = ["entity_check", "tau_c", "tau_r", "tau_adm", "tau_casc"]


def select(df: pd.DataFrame, em_c0: float, max_false_hits: int | None = None) -> pd.Series:
    """Lowest cost with EM >= EM(C0) - 2 points (and, for cache configurations under
    decision 25, no false hit on the val stream: max_false_hits=0); ties: higher EM, lower P95 (0.1 s), then the more
    conservative setting (entity check on, higher tau_c, tau_r, tau_adm, tau_casc)."""
    ok = df[df.EM >= em_c0 - EM_TOL - 1e-12].copy()
    if max_false_hits is not None:
        ok = ok[ok.n_false_hits <= max_false_hits]
    if ok.empty:
        raise ValueError("no setting within the EM tolerance")
    for c in CONSERVATIVE:
        ok["_" + c] = ok[c].astype(float).fillna(-np.inf) if c != "entity_check" else \
            ok[c].map({True: 1.0, False: 0.0}).fillna(-1.0)
    # P95 is a tie-break only, at 0.1 s resolution: measured lookup times (microseconds)
    # vary between runs and must not decide between otherwise equal settings.
    ok["_p95"] = ok["p95_lat_s"].round(1)
    ok = ok.sort_values(["cost_usd", "EM", "_p95"] + ["_" + c for c in CONSERVATIVE],
                        ascending=[True, False, True] + [False] * len(CONSERVATIVE),
                        kind="mergesort")
    return ok.iloc[0].drop([c for c in ok.columns if c.startswith("_")])


def best_under_budget(df: pd.DataFrame, B: float, L: float) -> pd.Series | None:
    """Decision 24 (11): among all evaluated settings with cost per question <= B and
    P95 <= L, the highest EM; ties lower cost, then lower P95. The caller passes deployable
    settings only (the oracle router is excluded)."""
    ok = df[(df.cost_per_q <= B + 1e-15) & (df.p95_lat_s <= L + 1e-12)]
    if ok.empty:
        return None
    return ok.sort_values(["EM", "cost_per_q", "p95_lat_s"], ascending=[False, True, True],
                          kind="mergesort").iloc[0]


def pareto(points: pd.DataFrame, x: str) -> pd.DataFrame:
    """Non-dominated points (lower x, higher EM) and their upper-left convex hull."""
    p = points.sort_values([x, "EM"], ascending=[True, False])
    front, best = [], -np.inf
    for _, r in p.iterrows():
        if r.EM > best + 1e-12:
            front.append(r)
            best = r.EM
    front = pd.DataFrame(front)
    hull = []
    for _, r in front.iterrows():                 # upper hull (concave chain), monotone chain
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = (hull[-2][x], hull[-2].EM), (hull[-1][x], hull[-1].EM)
            if (x2 - x1) * (r.EM - y1) - (y2 - y1) * (r[x] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(r)
    return front.assign(on_hull=front.index.isin(pd.DataFrame(hull).index))


# ---------------------------------------------------------------- bootstrap
def cluster_boot(rows: list[dict], rows_c0: list[dict], seed: int) -> dict:
    d, d0 = pd.DataFrame(rows), pd.DataFrame(rows_c0)
    groups = d.group.unique()
    idx = {g: np.flatnonzero(d.group.to_numpy() == g) for g in groups}
    rng = np.random.default_rng(seed)
    em, cpq, p95, dem = [], [], [], []
    gold = d.has_gold.to_numpy()
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])
        gg = take[gold[take]]
        em.append(d.em.to_numpy()[gg].mean())
        dem.append(em[-1] - d0.em.to_numpy()[gg].mean())
        cpq.append(d.cost.to_numpy()[take].mean())
        p95.append(np.nanpercentile(d.lat_s.to_numpy(dtype=float)[take], 95))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"EM_ci95": ci(em), "dEM_vs_C0_ci95": ci(dem), "cost_per_q_ci95": ci(cpq),
            "p95_lat_s_ci95": ci(p95)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


BANDS = [("<0.90", -1, 0.90), ("0.90-0.95", 0.90, 0.95), (">=0.95", 0.95, 2)]


def bands(stream: list[Item], rows: list[dict]) -> list[dict]:
    """Decision 23: paraphrase hit rate (+ accuracy on hits) and edit false hits per band."""
    cos = {it.id: it.cosine_to_orig for it in stream}
    d = pd.DataFrame(rows)
    d["cos"] = d["item"].map(cos)
    out = []
    for name, lo, hi in BANDS:
        b = d[(d.cos >= lo) & (d.cos < hi)]
        p, e = b[b.kind == "paraphrase"], b[b.kind == "edit"]
        ph = p[p.hit]
        out.append({"band": name, "n_paraphrase": len(p), "para_hit_rate": p.hit.mean() if len(p) else float("nan"),
                    "para_hit_EM": ph.em.mean() if len(ph) else float("nan"),
                    "n_edit": len(e), "edit_false_hits": int(e.hit.sum()),
                    "edit_false_hit_ci95": wilson(int(e.hit.sum()), len(e))})
    return out


# ---------------------------------------------------------------- driver
def quantile_grid(p: np.ndarray, extra: list[float]) -> list[float]:
    vals = {float(np.percentile(p, q)) for q in range(0, 101, 10)} | set(extra) | {math.inf}
    return sorted(vals)


def run_grid(stream, settings) -> pd.DataFrame:
    out = []
    for s in settings:
        out.append({**s.as_dict(), **summarise(simulate(stream, s))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("test split is locked (PLAN.md decision 16)")
    if args.split == "test":
        raise SystemExit("test evaluation uses the locked thresholds, no grid: "
                         "python -m src.evaluate_test <dataset> --unlock-test (decision 27)")
    cfg = load_config()
    ds, seed = args.dataset, cfg["seed"]
    t_start = time.perf_counter()
    stream = stream_order(load_items(ds, "val", cfg), seed)
    assert all(it.kind == "original" or
               stream.index(it) > next(n for n, o in enumerate(stream) if o.id == it.orig_id)
               for it in stream)
    prepare(stream, ds, cfg)
    casc_model, casc_info = fit_cascade(ds, cfg)
    X = np.array([cascade_x(it.small, it.p_hat) for it in stream])
    for it, p in zip(stream, casc_model.predict_proba(X)[:, 1]):
        it.casc = float(p)

    origs = np.array([it.p_hat for it in stream if it.kind == "original"])
    tau_r_c1 = cfg["routing"][ds]["tau_r_c1"]
    R = quantile_grid(origs, [tau_r_c1])
    settings = {"C0": [Setting("C0")], "small_only": [Setting("small_only")],
                "oracle": [Setting("oracle")], "C1": [Setting("C1", tau_r=tau_r_c1)],
                "C2": [Setting("C2", tau_c=t, entity=e) for t in TAU_C_GRID for e in (False, True)],
                "C3": [Setting("C3", tau_r=r, tau_c=t, entity=e)
                       for r in R for t in TAU_C_GRID for e in (False, True)],
                "C4": [Setting("C4", tau_r=r, tau_adm=a, tau_c=t, entity=e)
                       for r in R for a in R if a >= r for t in TAU_C_GRID for e in (False, True)],
                "C5": [Setting("C5", tau_casc=t) for t in
                       sorted({it.casc for it in stream} | {math.inf})]}
    grids = {k: run_grid(stream, v) for k, v in settings.items()}
    # C1 sweep over the same tau_r grid (reference curve for the Pareto plot only)
    grids["C1_sweep"] = run_grid(stream, [Setting("C1", tau_r=r) for r in R])
    allg = pd.concat(grids.values(), ignore_index=True)
    em_c0 = grids["C0"].EM.iloc[0]

    chosen = {k: grids[k].iloc[0] for k in ("C0", "small_only", "oracle", "C1")}
    chosen["C5"] = select(grids["C5"], em_c0)
    cache_grids = {"C2": grids["C2"], "C3": grids["C3"], "C4": grids["C4"],
                   "C4_strong_admission": grids["C4"][np.isinf(grids["C4"].tau_adm)]}
    # decision 25: cache configurations need zero false hits on the val stream. If no
    # setting meets it (with the EM rule), the configuration is reported as infeasible and
    # left to the user; the minimum-false-hit alternative is computed for that report.
    infeasible = []
    for k, g in cache_grids.items():
        try:
            chosen[k] = select(g, em_c0, max_false_hits=0)
        except ValueError:
            # decision 25 addendum (user, 16.12.2026): fewest false hits among settings
            # within the EM tolerance, then the EM rule
            infeasible.append(k)
            within = g[g.EM >= em_c0 - EM_TOL - 1e-12]
            chosen[k] = select(g, em_c0, max_false_hits=int(within.n_false_hits.min()))
        # sensitivity: decision-24 rule (no constraint), entity check required, and the
        # fewest false hits among settings within the EM tolerance
        chosen[f"{k}__rule_v1"] = select(g, em_c0)
        chosen[f"{k}__entity_required"] = select(g[g.entity_check == True], em_c0)  # noqa: E712
        within = g[g.EM >= em_c0 - EM_TOL - 1e-12]
        chosen[f"{k}__min_false_hits"] = select(g, em_c0,
                                                max_false_hits=int(within.n_false_hits.min()))
    if True:   # C2 is always chosen (decision 25 or its addendum)
        c2 = chosen["C2"]
        sep3 = grids["C3"][(grids["C3"].tau_r == tau_r_c1) & (grids["C3"].tau_c == c2.tau_c)
                           & (grids["C3"].entity_check == c2.entity_check)]
        chosen["C3_separate"] = sep3.iloc[0]
        sep4 = grids["C4"][(grids["C4"].tau_r == tau_r_c1) & (grids["C4"].tau_c == c2.tau_c)
                           & (grids["C4"].entity_check == c2.entity_check)]
        try:
            chosen["C4_separate"] = select(sep4, em_c0, max_false_hits=0)
        except ValueError:
            infeasible.append("C4_separate")
            w4 = sep4[sep4.EM >= em_c0 - EM_TOL - 1e-12]
            if len(w4):
                chosen["C4_separate"] = select(sep4, em_c0,
                                               max_false_hits=int(w4.n_false_hits.min()))

    def setting_of(r) -> Setting:
        f = lambda v: float(v) if v is not None and not pd.isna(v) else float("nan")
        e = r.entity_check
        return Setting(r.config, f(r.tau_r), f(r.tau_c),
                       None if e is None or (isinstance(e, float) and np.isnan(e)) else bool(e),
                       f(r.tau_adm), f(r.tau_casc))

    rows = {k: simulate(stream, setting_of(r)) for k, r in chosen.items()}
    # random router at C1's share
    k_small = int(round(chosen["C1"].share_small * len(stream)))
    rng = np.random.default_rng(seed)
    gold = np.array([it.has_gold for it in stream])
    em_s = np.array([it.small.em if it.has_gold else np.nan for it in stream], dtype=float)
    em_b = np.array([it.strong.em if it.has_gold else np.nan for it in stream], dtype=float)
    c_s, c_b = np.array([it.small.cost for it in stream]), np.array([it.strong.cost for it in stream])
    l_s = np.array([it.small.lat_s + it.t_router_ms / 1e3 for it in stream])
    l_b = np.array([it.strong.lat_s + it.t_router_ms / 1e3 for it in stream])
    draws = []
    for _ in range(N_RANDOM):
        u = np.zeros(len(stream), bool)
        u[rng.choice(len(stream), k_small, replace=False)] = True
        draws.append({"EM": np.where(u, em_s, em_b)[gold].mean(), "cost_usd": np.where(u, c_s, c_b).sum(),
                      "p95_lat_s": np.nanpercentile(np.where(u, l_s, l_b), 95),
                      "mean_lat_s": np.nanmean(np.where(u, l_s, l_b))})
    rnd = {m: float(np.mean([d[m] for d in draws])) for m in draws[0]}
    rnd.update(config="random", share_small=k_small / len(stream),
               cost_per_q=rnd["cost_usd"] / len(stream))

    # ---- reports
    summ = {}
    for k, r in chosen.items():
        summ[k] = {**{c: _plain(v) for c, v in r.items()},
                   "decomposition_vs_C0": decomposition(rows[k]),
                   "ci95": cluster_boot(rows[k], rows["C0"], seed)}
        if k.split("__")[0] in ("C2", "C3", "C4", "C4_strong_admission", "C3_separate",
                                "C4_separate"):
            summ[k]["cosine_bands"] = bands(stream, rows[k])
    summ["random_same_share_as_C1"] = rnd
    # cascade report
    c5 = pd.DataFrame(rows["C5"])
    esc = c5.escalated.to_numpy()
    yg = np.array([it.small.em for it in stream if it.has_gold], dtype=float)
    summ["C5"]["cascade"] = {
        **casc_info,
        "wasted_small_cost_usd": float(sum(it.small.cost for it, e in zip(stream, esc) if e)),
        "cached_token_loss_usd": float(sum(it.strong.cost_nodisc - it.strong.cost
                                           for it, e in zip(stream, esc) if e)),
        "ECE_cascade_score": ece(yg, np.array([it.casc for it in stream if it.has_gold])),
        "ECE_router_p_hat": ece(yg, np.array([it.p_hat for it in stream if it.has_gold])),
        "n_gold": int(len(yg))}
    # budget mode
    c0 = chosen["C0"]
    budget = []
    for bf in B_FACTORS:
        for lf in L_FACTORS:
            B, L = bf * c0.cost_per_q, lf * c0.p95_lat_s
            b = best_under_budget(allg[allg.config != "oracle"], B, L)   # deployable only
            budget.append({"B_factor": bf, "L_factor": lf, "B_usd_per_q": B, "L_s": L,
                           **({} if b is None else {k: b[k] for k in
                              ["config", "tau_r", "tau_c", "entity_check", "tau_adm", "tau_casc",
                               "EM", "cost_per_q", "p95_lat_s", "share_small", "hit_rate",
                               "n_false_hits"]})})
    budget = pd.DataFrame(budget)

    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    allg.to_csv(res / f"replay_{ds}_val_grid.csv", index=False)
    budget.to_csv(res / f"replay_{ds}_val_budget.csv", index=False)
    pd.concat([pd.DataFrame(v).assign(config=k) for k, v in rows.items()]).drop(
        columns=["answer"]).to_csv(res / f"replay_{ds}_val_items.csv", index=False)
    meta = {"dataset": ds, "split": "val", "test_read": False,
            "decision": "PLAN.md 24 + 25 (C2-C4: zero false hits on val)",
            "n_stream": len(stream), "by_kind": pd.Series([i.kind for i in stream]).value_counts().to_dict(),
            "EM_C0": float(em_c0), "tau_r_grid": R, "tau_c_grid": TAU_C_GRID,
            "overhead_ms_mean": {"embed": float(np.mean([i.t_embed_ms for i in stream])),
                                 "router": float(np.mean([i.t_router_ms for i in stream])),
                                 "entity": float(np.mean([i.t_entity_ms for i in stream]))},
            "grid_sizes": {k: len(v) for k, v in grids.items()},
            "zero_false_hits_infeasible_min_rule_used": infeasible,
            "runtime_s": time.perf_counter() - t_start}
    (res / f"replay_{ds}_val_selected.json").write_text(
        json.dumps({"meta": meta, "selected": summ}, indent=2, default=_json), encoding="utf-8")
    plot_pareto(allg, chosen, rnd, ds, figs / f"pareto_{ds}_val.png")
    print_report(meta, summ, budget)


def _plain(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.number)):
        return float(v)
    return v


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def print_report(meta, summ, budget):
    print(json.dumps(meta, indent=1, default=_json))
    cols = ["EM", "F1", "cost_per_q", "p95_lat_s", "share_small", "hit_rate", "n_false_hits",
            "propagated_errors", "tau_r", "tau_c", "entity_check", "tau_adm", "tau_casc"]
    t = pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in summ.items()}).T
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(t)
        print(pd.DataFrame({k: {c: d["net_em_points"] if isinstance(d, dict) else d
                                for c, d in v["decomposition_vs_C0"].items()}
                            for k, v in summ.items() if "decomposition_vs_C0" in v}).T)
        print(budget)


# ---------------------------------------------------------------- plot
def plot_pareto(allg: pd.DataFrame, chosen: dict, rnd: dict, ds: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRIDC, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    pts = pd.DataFrame([{"label": k, "EM": float(r.EM), "cost_per_q": float(r.cost_per_q),
                         "p95_lat_s": float(r.p95_lat_s)} for k, r in chosen.items()
                        if k not in ("C3_separate", "C4_separate") and "__" not in k]
                       + [{"label": "random", "EM": rnd["EM"], "cost_per_q": rnd["cost_per_q"],
                           "p95_lat_s": rnd["p95_lat_s"]}])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, x, xl in ((axes[0], "cost_per_q", "Cost per question (USD)"),
                      (axes[1], "p95_lat_s", "P95 latency (s)")):
        ax.scatter(allg[x], allg.EM, s=6, color="#c9c9c9", label="grid settings", zorder=1)
        everything = pd.concat([allg[[x, "EM"]], pts[[x, "EM"]]], ignore_index=True)
        fr = pareto(everything, x)
        ax.plot(fr[x], fr.EM, color=BLUE, lw=2, marker="o", ms=4, label="Pareto frontier", zorder=2)
        h = fr[fr.on_hull]
        ax.plot(h[x], h.EM, color=ORANGE, lw=1.5, ls="--", label="convex hull", zorder=2)
        ax.scatter(pts[x], pts.EM, s=40, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
        for _, r in pts.iterrows():
            ax.annotate(r.label, (r[x], r.EM), xytext=(4, 4), textcoords="offset points",
                        fontsize=7, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(xl, color=INK2, fontsize=9)
        ax.set_ylabel("EM (val stream)", color=INK2, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{ds}: cost/latency vs. EM on the validation stream", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
