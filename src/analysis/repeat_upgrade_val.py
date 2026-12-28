"""EXPLORATORY, VALIDATION ONLY: RACA + "repeat upgrade" (PLAN.md 6.7, pre-registered in 667d7b4).

Offline replay of the existing val records; no API calls; the test stream is never loaded; the
locked routers and thresholds_p2 are used unchanged.

Rule (C4RU): as RACA (C4), except that a hit on a small-model entry is not served. The query goes
to the strong model regardless of p_hat (no router consultation, so no router latency and no R2
prefix); the strong run's logged cost and latency are charged; the strong answer (with the new
query's text, embedding and group) is written in place of the hit entry, or the entry is deleted
if the strong answer is empty. The request does not count as a hit; it is counted in n_upgrades.

Fixed grid: 2 datasets x 2 pairs x 3 routers x tau_c in {locked C4_Rn tau_c, 0.90}; five systems
per cell at the locked C4_Rn tau_r / entity check: C1 (no cache), C3 admit-all, C4 strong-only
admission (tau_adm = inf), C4 RACA (locked tau_adm), C4RU (locked tau_adm).

    python -m src.analysis.repeat_upgrade_val
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from src.cache import Entry, SemanticCache
from src.config import ROOT, load_config
from src.replay import summarise
from src import replay_p2 as RP
from src.replay_p2 import ROUTERS, SettingP2, category, load_items, prepare, stream_order, use_router
from src.routing_p2 import pair_spec

LABEL = "Exploratory, validation only (PLAN.md 6.7, pre-registered 667d7b4; not a main result)"
N_BOOT, TAU_C_ALT = 2000, 0.90
SYSTEMS = ("C1", "C3_admit_all", "C4_strong_only", "C4_RACA", "C4RU")


def simulate_ru(stream, s: SettingP2, repeat_upgrade: bool) -> list[dict]:
    """Copy of src.replay_p2.simulate for C1/C3/C4 with the optional repeat-upgrade branch.
    With repeat_upgrade=False it must reproduce src.replay_p2.simulate (checked in main)."""
    cache = None
    is_c4 = s.config == "C4"
    if s.config in ("C3", "C4"):
        cache = SemanticCache(s.tau_c, policy="raca" if is_c4 else "cache_all",
                              tau_adm=s.tau_adm if is_c4 else None, entity_check=bool(s.entity))
    rows = []
    for it in stream:
        row = {"item": it.id, "kind": it.kind, "group": it.group, "orig_id": it.orig_id,
               "has_gold": it.has_gold, "hit": False, "false_hit": False, "bypass": False,
               "upgrade": False, "entry_model": None, "entry_item": None, "escalated": False,
               "admission": None}
        over, consulted, hit, forced = 0.0, False, None, None
        r_ms = it.t_router_cached_ms if cache is not None else it.t_router_ms
        if cache is not None:
            over += it.t_embed_ms + (it.t_entity_ms if s.entity else 0.0)
            lk = cache.lookup(it.text, it.emb, it.ents, query_id=it.id)
            over += lk.lookup_ms + lk.verifier_ms
            if lk.hit:
                hit = lk.entry
                if is_c4 and hit.model_used == "small":
                    if repeat_upgrade:
                        forced = next(i for i, e in enumerate(cache.entries) if e is hit)
                        row["upgrade"], row["entry_item"] = True, hit.item_id
                        row["upgraded_false_hit"] = hit.meta["group"] != it.group
                        hit = None
                    else:
                        over += r_ms
                        consulted = True
                        if SemanticCache.bypass(hit, it.p_hat, s.tau_r):
                            row["bypass"] = True
                            hit = None
        if hit is not None:
            row.update(hit=True, served_by="cache", entry_model=hit.model_used, entry_item=hit.item_id,
                       false_hit=hit.meta["group"] != it.group, answer=hit.answer, cost=0.0, cost_nodisc=0.0,
                       lat_s=over / 1000)
        else:
            if forced is not None:
                who = "strong"
            else:
                if not consulted:
                    over += r_ms
                    consulted = True
                who = "small" if it.p_hat >= s.tau_r else "strong"
            run = it.small if who == "small" else it.strong
            row.update(served_by=who, answer=run.answer, cost=run.cost, cost_nodisc=run.cost_nodisc,
                       lat_s=run.lat_s + over / 1000)
            if cache is not None:
                e = Entry(question=it.text, embedding=it.emb, answer=run.answer, model_used=who,
                          p_hat=it.p_hat, entities=it.ents, item_id=it.id, meta={"group": it.group})
                if forced is not None:
                    if (run.answer or "").strip():
                        e.doc_versions = {d: cache.doc_versions.get(d, 1) for d in e.supporting_doc_ids}
                        cache.entries[forced] = e
                        cache._emb[forced] = it.emb.astype(np.float32)
                        row["admission"] = "upgraded"
                    else:
                        del cache.entries[forced]
                        cache._emb = np.delete(cache._emb, forced, axis=0)
                        row["admission"] = "upgrade_deleted"
                else:
                    row["admission"] = cache.add(e)
        if consulted and it.r2 and row["served_by"] != "small":
            row["cost"] += it.small.pre_cost
            row["cost_nodisc"] += it.small.pre_cost
            row["lat_s"] += it.small.pre_lat
        row["overhead_ms"] = over
        if it.has_gold:
            row["em"], row["f1"] = it.score(row["answer"])
            row["em_c0"] = it.strong.em
        else:
            row["em"] = row["f1"] = row["em_c0"] = float("nan")
        row["category"] = category(row)
        rows.append(row)
    return rows


def metrics(d: pd.DataFrame, c0_cost_per_q: float) -> dict:
    s = summarise(d.to_dict("records"))
    return {"EM": s["EM"], "cost_pct_C0": 100 * s["cost_per_q"] / c0_cost_per_q, "p95_lat_s": s["p95_lat_s"],
            "hit_rate": s["hit_rate"], "n_hits": s["n_hits"], "propagated_errors": s["propagated_errors"],
            "prop_per_hit": s["propagated_errors"] / s["n_hits"] if s["n_hits"] else float("nan"),
            "n_false_hits": s["n_false_hits"], "n_bypass": s["n_bypass"],
            "n_upgrades": int(d.upgrade.sum()), "share_small": s["share_small"]}


class Boot:
    """Paired cluster bootstrap over orig_id clusters (original + paraphrases + edits)."""

    def __init__(self, orig_ids, seed):
        g = np.asarray(orig_ids)
        self.groups = np.unique(g)
        self.idx = {x: np.flatnonzero(g == x) for x in self.groups}
        rng = np.random.default_rng(seed)
        self.takes = [np.concatenate([self.idx[x] for x in rng.choice(self.groups, len(self.groups))])
                      for _ in range(N_BOOT)]

    @staticmethod
    def arrays(d):
        hit = d.hit.to_numpy(bool)
        prop = hit & ~d.false_hit.to_numpy(bool) & (d.entry_model.to_numpy() == "small") \
            & d.has_gold.to_numpy(bool) & (d.em.to_numpy(float) == 0)
        return {"gold": d.has_gold.to_numpy(bool), "em": d.em.to_numpy(float), "cost": d.cost.to_numpy(float),
                "lat": d.lat_s.to_numpy(float), "hit": hit, "prop": prop,
                "fh": hit & d.false_hit.to_numpy(bool)}

    def diff(self, a, b, c0):
        A, B, C = self.arrays(a), self.arrays(b), self.arrays(c0)
        out = {k: [] for k in ("EM_pts", "cost_pct_C0_pts", "p95_lat_s", "n_hits", "propagated_errors",
                               "prop_per_hit", "n_false_hits")}
        for t in self.takes:
            gt = t[A["gold"][t]]
            cc = C["cost"][t].mean()
            out["EM_pts"].append(100 * (A["em"][gt].mean() - B["em"][gt].mean()))
            out["cost_pct_C0_pts"].append(100 * (A["cost"][t].mean() - B["cost"][t].mean()) / cc)
            out["p95_lat_s"].append(np.nanpercentile(A["lat"][t], 95) - np.nanpercentile(B["lat"][t], 95))
            ha, hb = A["hit"][t].sum(), B["hit"][t].sum()
            pa, pb = A["prop"][t].sum(), B["prop"][t].sum()
            out["n_hits"].append(ha - hb)
            out["propagated_errors"].append(pa - pb)
            out["prop_per_hit"].append((pa / ha if ha else np.nan) - (pb / hb if hb else np.nan))
            out["n_false_hits"].append(A["fh"][t].sum() - B["fh"][t].sum())
        res = {}
        for k, v in out.items():
            v = np.asarray(v, float)
            ok = v[~np.isnan(v)]
            res[f"{k}_ci_lo"], res[f"{k}_ci_hi"] = ((float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5)))
                                                    if len(ok) else (math.nan, math.nan))
            res[f"{k}_n_boot_defined"] = int(len(ok))
        return res


def check_against_grid(ds, pair, summ_rows, res):
    """Our C3/C4 numbers at the locked tau_c must equal the stored val grid (same simulator)."""
    g = pd.read_csv(res / f"p2_replay_{ds}_{pair}_val_grid.csv", low_memory=False)
    n = 0
    for r in summ_rows:
        if r["system"] not in ("C3_admit_all", "C4_strong_only", "C4_RACA") or not r["tau_c_is_locked"]:
            continue
        cfgname = "C3" if r["system"] == "C3_admit_all" else "C4"
        m = g[(g.config == cfgname) & (g.router == r["router"]) & np.isclose(g.tau_r, r["tau_r"])
              & np.isclose(g.tau_c, r["tau_c"]) & (g.entity_check.astype(str) == str(r["entity_check"]))]
        if cfgname == "C4":
            ta = r["tau_adm"]
            m = m[np.isinf(m.tau_adm)] if math.isinf(ta) else m[np.isclose(m.tau_adm, ta)]
        if m.empty:
            continue
        x = m.iloc[0]
        for a, b in (("EM", "EM"), ("n_hits", "n_hits"), ("propagated_errors", "propagated_errors"),
                     ("n_false_hits", "n_false_hits")):
            assert abs(float(x[b]) - float(r[a])) < 1e-9, (ds, pair, r["router"], r["system"], a, x[b], r[a])
        n += 1
    return n


def main():
    cfg = load_config()
    res = ROOT / cfg["paths"]["results"]
    seed = cfg["seed"]
    summ_rows, diff_rows, notes, t0 = [], [], {}, time.perf_counter()
    for ds in ("hotpotqa", "musique"):
        for pair in ("20b", "qwen4"):
            ps = pair_spec(pair, ds, cfg)
            th = cfg["thresholds_p2"][ds][pair]
            assert th["status"] == "LOCKED"
            stream = stream_order(load_items(ds, cfg, ps, split="val"), seed)
            assert all(it.small.rec["split"] == "val" and it.strong.rec["split"] == "val" for it in stream)
            _, uses_emb, *_ = prepare(stream, ds, cfg, ps)
            boot = Boot([it.orig_id for it in stream], seed)
            c0 = pd.DataFrame(RP.simulate(stream, SettingP2("C0")))
            c0_cpq = c0.cost.mean()
            for rn in ROUTERS:
                use_router(stream, rn, uses_emb)
                L = th[f"C4_{rn}"]
                tau_r, ent, tau_adm = float(L["tau_r"]), bool(L["entity_check"]), float(L["tau_adm"])
                for tau_c in (float(L["tau_c"]), TAU_C_ALT):
                    sets = {"C1": (SettingP2("C1", tau_r=tau_r, router=rn), False),
                            "C3_admit_all": (SettingP2("C3", tau_r=tau_r, tau_c=tau_c, entity=ent, router=rn), False),
                            "C4_strong_only": (SettingP2("C4", tau_r=tau_r, tau_c=tau_c, entity=ent,
                                                         tau_adm=math.inf, router=rn), False),
                            "C4_RACA": (SettingP2("C4", tau_r=tau_r, tau_c=tau_c, entity=ent, tau_adm=tau_adm,
                                                  router=rn), False),
                            "C4RU": (SettingP2("C4", tau_r=tau_r, tau_c=tau_c, entity=ent, tau_adm=tau_adm,
                                               router=rn), True)}
                    rows = {}
                    for name, (s, ru) in sets.items():
                        d = pd.DataFrame(simulate_ru(stream, s, ru))
                        if not ru:   # our copy must match the pipeline's simulator
                            ref = summarise(RP.simulate(stream, s))
                            mine = summarise(d.to_dict("records"))
                            for k in ("EM", "cost_per_q", "n_hits", "propagated_errors", "n_false_hits",
                                      "n_bypass", "share_small"):
                                assert abs(ref[k] - mine[k]) < 1e-12, (ds, pair, rn, name, k, ref[k], mine[k])
                        rows[name] = d
                        summ_rows.append({"dataset": ds, "pair": pair, "router": rn, "tau_c": tau_c,
                                          "tau_c_is_locked": tau_c == float(L["tau_c"]), "tau_r": tau_r,
                                          "entity_check": ent,
                                          "tau_adm": math.inf if name == "C4_strong_only" else
                                          (tau_adm if name.startswith("C4") else math.nan),
                                          "system": name, **metrics(d, c0_cpq)})
                    for other in ("C4_RACA", "C4_strong_only"):
                        diff_rows.append({"dataset": ds, "pair": pair, "router": rn, "tau_c": tau_c,
                                          "tau_c_is_locked": tau_c == float(L["tau_c"]),
                                          "tau_adm_locked": tau_adm, "comparison": f"C4RU - {other}",
                                          **{f"{k}_diff": v for k, v in
                                             _point(rows["C4RU"], rows[other], c0_cpq).items()},
                                          **boot.diff(rows["C4RU"], rows[other], c0)})
                    u = rows["C4RU"]
                    notes[f"{ds}_{pair}_{rn}_{tau_c}"] = {
                        "n_upgrades": int(u.upgrade.sum()),
                        "n_upgrades_on_false_hit": int(u.get("upgraded_false_hit", pd.Series(dtype=bool)).fillna(False).sum()),
                        "n_upgrade_deleted": int((u.admission == "upgrade_deleted").sum()),
                        "n_small_admitted": int(((u.served_by == "small")
                                                 & u.admission.isin(["added", "replaced"])).sum())}
            n_chk = check_against_grid(ds, pair, [r for r in summ_rows if r["dataset"] == ds and r["pair"] == pair], res)
            notes[f"{ds}_{pair}_grid_rows_matched"] = n_chk
            print(f"{ds} {pair} done ({n_chk} rows matched to stored val grid), {time.perf_counter() - t0:.0f}s", flush=True)
    S, D = pd.DataFrame(summ_rows), pd.DataFrame(diff_rows)
    S.insert(0, "label", LABEL)
    D.insert(0, "label", LABEL)
    S.to_csv(res / "p2_explore_repeat_upgrade_val_summary.csv", index=False)
    D.to_csv(res / "p2_explore_repeat_upgrade_val_diffs.csv", index=False)
    (res / "p2_explore_repeat_upgrade_val_meta.json").write_text(json.dumps({
        "label": LABEL, "split": "val", "api_calls": 0, "test_stream_loaded": False,
        "thresholds": "config.yaml thresholds_p2 (LOCKED), C4_Rn tau_r / entity_check / tau_adm",
        "grid": {"tau_c": "locked C4_Rn tau_c and 0.90", "routers": list(ROUTERS),
                 "pairs": ["20b", "qwen4"], "datasets": ["hotpotqa", "musique"], "systems": list(SYSTEMS)},
        "bootstrap": f"paired cluster bootstrap over orig_id clusters, {N_BOOT} resamples, seed {seed}, "
                     "2.5/97.5 percentiles; prop_per_hit undefined in resamples with no hits (count given)",
        "cost_pct_C0": "cost per query / C0 (strong only) cost per query on the same val stream, %",
        "per_cell": notes}, indent=2, default=str), encoding="utf-8")


def _point(a, b, c0_cpq):
    ma, mb = metrics(a, c0_cpq), metrics(b, c0_cpq)
    return {"EM_pts": 100 * (ma["EM"] - mb["EM"]), "cost_pct_C0_pts": ma["cost_pct_C0"] - mb["cost_pct_C0"],
            "p95_lat_s": ma["p95_lat_s"] - mb["p95_lat_s"], "n_hits": ma["n_hits"] - mb["n_hits"],
            "propagated_errors": ma["propagated_errors"] - mb["propagated_errors"],
            "prop_per_hit": ma["prop_per_hit"] - mb["prop_per_hit"],
            "n_false_hits": ma["n_false_hits"] - mb["n_false_hits"]}


def report(res):
    """Markdown view of the two CSVs (no new computation); every cell, no selection."""
    S = pd.read_csv(res / "p2_explore_repeat_upgrade_val_summary.csv")
    D = pd.read_csv(res / "p2_explore_repeat_upgrade_val_diffs.csv")
    key = ["dataset", "pair", "router", "tau_c"]
    out = [f"# RACA + repeat upgrade: {LABEL}", "",
           "Source: `python -m src.analysis.repeat_upgrade_val` (PLAN.md 6.7). Val stream only, locked "
           "`thresholds_p2` (C4_Rn tau_r, entity check, tau_adm), tau_c in {locked, 0.90}. "
           "SO = strong-only admission (tau_adm = inf), RU = RACA + repeat upgrade. Cost = % of C0. "
           "CIs: paired cluster bootstrap over orig_id clusters, 2,000 resamples, seed 42.", "",
           "## Per system", "",
           "| data | pair | router | tau_c | system | EM | cost %C0 | P95 s | hits | propagated | prop/hit | false hits | upgrades |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        ph = "" if pd.isna(r.prop_per_hit) else f"{r.prop_per_hit:.3f}"
        out.append(f"| {r.dataset} | {r.pair} | {r.router} | {r.tau_c:g}{' (locked)' if r.tau_c_is_locked else ''} "
                   f"| {r.system} | {r.EM:.3f} | {r.cost_pct_C0:.1f} | {r.p95_lat_s:.2f} | {int(r.n_hits)} "
                   f"| {int(r.propagated_errors)} | {ph} | {int(r.n_false_hits)} | {int(r.n_upgrades)} |")
    out += ["", "## Paired differences (RU minus other), point [95% CI]", "",
            "| data | pair | router | tau_c | comparison | EM pts | cost pts of C0 | P95 s | hits | propagated | prop/hit | false hits |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda r, k, nd: (f"{r[k + '_diff']:+.{nd}f} [{r[k + '_ci_lo']:+.{nd}f}, {r[k + '_ci_hi']:+.{nd}f}]"
                          if not pd.isna(r[k + "_diff"]) and not pd.isna(r[k + "_ci_lo"]) else "undefined")
    for _, r in D.iterrows():
        out.append(f"| {r.dataset} | {r.pair} | {r.router} | {r.tau_c:g} | {r.comparison} | {f(r, 'EM_pts', 1)} "
                   f"| {f(r, 'cost_pct_C0_pts', 2)} | {f(r, 'p95_lat_s', 2)} | {f(r, 'n_hits', 0)} "
                   f"| {f(r, 'propagated_errors', 0)} | {f(r, 'prop_per_hit', 3)} | {f(r, 'n_false_hits', 0)} |")
    same = S.pivot_table(index=key, columns="system", values=["EM", "cost_pct_C0", "n_hits"]).reset_index()
    ident = sum(all(abs(same[(m, "C4RU")].iloc[i] - same[(m, o)].iloc[i]) < 1e-12
                    for m in ("EM", "cost_pct_C0", "n_hits") for o in ("C4_RACA", "C4_strong_only"))
                for i in range(len(same)))
    out += ["", f"Cells where RU, RACA and SO give identical results: {ident} of {len(same)} "
            "(no small-model entry is ever admitted: locked tau_adm = inf, or no small answer reaches tau_adm).", ""]
    (res / "p2_explore_repeat_upgrade_val.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--report-only" not in sys.argv:
        main()
    report(ROOT / load_config()["paths"]["results"])
