"""RACA-X sections 3-4: val replay of B0-B9 and the 16 X settings, selection and locked decision (PLAN_RACAX.md).

    python -m src.analysis.racax_replay <work dir>     # results/racax_val_table.csv, _diffs.csv, _decision.json, _items.csv
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import racax_lib as X
from src.analysis.posthoc_p2 import load_verifier

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else None
N_RAND = 200


def load(ds, work):
    z = X.load_stream(ds, work)
    s0 = pd.read_csv(X.RES / f"racax_scores_{ds}_val.csv").set_index("qid").s0
    for i in z["stream"]:
        i.s0 = float(s0.loc[i.id])
    ver, info = load_verifier(ds, "val")
    return z["stream"], z["tau_r"], ver, info


def stage1(a):
    ds, work, rule = a
    st, tau, ver, info = load(ds, work)
    rows = {c.name: X.simulate(st, c, tau, ver, rule) for c in X.B_CFGS + X.X_CFGS}
    return ds, rows, info["missing_lookups"]


def stage2(a):
    ds, work, rule, c, rate, c0 = a
    st, tau, ver, info = load(ds, work)
    late = {d: X.metrics(X.simulate(st, replace(c, delay=d), tau, ver, rule), c0) for d in (5, 20)}
    rng, out = np.random.default_rng(X.SEED), []
    b9 = replace(c, name="B9", admit="random", base=c.admit, rate=rate)
    for _ in range(N_RAND):
        u = {i.id: r for i, r in zip(st, rng.random(len(st)))}
        out.append(X.metrics(X.simulate(st, b9, tau, ver, rule, u), c0))
    return ds, late, pd.DataFrame(out), info["missing_lookups"]


def arrays(d):
    g = d.has_gold.to_numpy(bool)
    h = g & d.hit.to_numpy(bool)
    em = np.nan_to_num(d.em.to_numpy(float))
    return {"g": g, "em": em * g, "h": h, "w": h & (em == 0), "cost": d.cost.to_numpy(float)}


def stat(A, w):
    """w: per-item weights (bootstrap counts); A: arrays of one or two pooled datasets."""
    s = lambda k: (A[k] * w).sum()
    return 100 * s("em") / s("g"), 100 * s("w") / s("h") if s("h") else np.nan


def boots(rows, a, others, c0):
    """Paired cluster bootstrap a - other per dataset and pooled (groups resampled inside each dataset)."""
    rng = np.random.default_rng(X.SEED)
    W = {}
    for ds in X.DATASETS:
        g = pd.factorize(rows[ds][a].group)[0]
        k = g.max() + 1
        W[ds] = np.array([np.bincount(rng.integers(0, k, k), minlength=k)[g] for _ in range(X.N_BOOT)])
    out = []
    for sc in (*X.DATASETS, "birlesik"):
        dss = X.DATASETS if sc == "birlesik" else (sc,)
        w = np.concatenate([W[d] for d in dss], axis=1)
        one = np.ones(w.shape[1])
        P = {n: {k: np.concatenate([v[k] for v in (arrays(rows[d][n]) for d in dss)]) for k in ("g", "em", "h", "w")}
             for n in (a, *others)}
        cost = {n: np.concatenate([100 * rows[d][n].cost.to_numpy() / c0[d] for d in dss]) for n in (a, *others)}
        for o in others:
            pt = np.subtract(stat(P[a], one), stat(P[o], one))
            bs = np.array([np.subtract(stat(P[a], x), stat(P[o], x)) for x in w])
            dc = cost[a] - cost[o]
            bc = (w * dc).sum(1) / w.sum(1)                         # approximation: C0 mean cost fixed
            r = {"scope": sc, "comparison": f"{a} - {o}"}
            for n, p, b in (("EM", pt[0], bs[:, 0]), ("wrong_rate", pt[1], bs[:, 1]), ("cost", dc.mean(), bc)):
                b = b[np.isfinite(b)]
                r |= {n: p, f"{n}_lo": np.percentile(b, 2.5) if len(b) else np.nan,
                      f"{n}_hi": np.percentile(b, 97.5) if len(b) else np.nan}
            out.append(r)
    return pd.DataFrame(out)


def select(T, names, p0):
    """T: {ds: DataFrame indexed by name}. One setting for both datasets."""
    ok = [n for n in names if all(T[d].cost_pct_C0[n] <= 100 + 1e-9 and T[d].p95_lat_s[n] <= 1.5 * p0[d] for d in T)]
    if not ok:
        return None, ok
    em = {n: 100 * np.mean([T[d].EM[n] for d in T]) for n in ok}
    near = [n for n in ok if em[n] >= max(em.values()) - 0.3 - 1e-9]
    return min(near, key=lambda n: np.mean([T[d].cost_pct_C0[n] for d in T])), ok


def main():
    sig = json.loads((X.RES / "racax_signals.json").read_text(encoding="utf-8"))
    rule = sig["rule"]
    with ProcessPoolExecutor(2) as ex:
        s1 = list(ex.map(stage1, [(d, WORK, rule) for d in X.DATASETS]))
        rows = {d: r for d, r, _ in s1}
        assert not any(m for *_, m in s1), "verifier verdict missing"
        c0 = {d: rows[d]["B0"].cost.mean() for d in rows}
        T = {d: pd.DataFrame({n: X.metrics(r, c0[d]) for n, r in rows[d].items()}).T.astype(float) for d in rows}
        p0 = {d: T[d].p95_lat_s["B0"] for d in T}
        names = [c.name for c in X.X_CFGS]
        sel, ok = select(T, names, p0)
        print("eligible", ok, "selected", sel)
        if sel is None:
            raise SystemExit("no eligible setting: DUR")
        c = next(c for c in X.X_CFGS if c.name == sel)
        s2 = list(ex.map(stage2, [(d, WORK, rule, c, T[d].admit_rate[sel], c0[d]) for d in X.DATASETS]))
    assert not any(m for *_, m in s2), "verifier verdict missing"
    late, B9 = {d: l for d, l, *_ in s2}, {d: b for d, _, b, _ in s2}
    others = [b.name for b in X.B_CFGS]
    D = boots(rows, sel, others, c0)
    pooled = lambda n: 100 * sum(T[d].EM[n] * T[d].n_gold[n] for d in T) / sum(T[d].n_gold[n] for d in T)
    pw = lambda n, den="n_gold_hits": 100 * sum(T[d].wrong_hits[n] for d in T) / max(sum(T[d][den][n] for d in T), 1)
    b9r = 100 * sum(B9[d].wrong_hits for d in T) / sum(B9[d].n_gold_hits for d in T)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    dd = D.set_index(["scope", "comparison"])
    vs = lambda o, col: float(dd.loc[("birlesik", f"{sel} - {o}"), col])
    G = pd.read_csv(X.RES / "racax_signals.csv").set_index(["signal", "dataset"])
    k1 = {s: all(G.val_auc[s, d] >= 0.70 and G.diff_lo[s, d] > 0 for d in T) for s in ("s1", "agree")}
    k2a = all(T[d].wrong_rate[sel] < T[d].wrong_rate[b] for d in T for b in ("B2", "B3"))
    k2b = all(vs(b, "wrong_rate_hi") < 0 for b in ("B2", "B3"))
    k2_alt = all(T[d].wrong_per_all_hits[sel] < T[d].wrong_per_all_hits[b] for d in T for b in ("B2", "B3"))
    k3a = all(T[d].EM[sel] >= T[d].EM[b] - 1e-12 for d in T for b in ("B2", "B3"))
    k3b = vs("B2", "EM_lo") > 0
    k4a = all(pooled(sel) > pooled(b) for b in ("B6", "B8"))
    k4b = pw(sel) < q(b9r)[0]
    K = {"K1": any(k1.values()), "K2": k2a and k2b, "K3": k3a and k3b, "K4": k4a and k4b}
    dec = "DEVAM" if all(K.values()) else "ŞARTLI" if K["K1"] and K["K2"] and K["K4"] and k3a else "DUR"
    J = {"selected": sel, "eligible": ok, "rule": rule, "decision": dec, "K": K,
         "parts": {"K1_s1": k1["s1"], "K1_agree": k1["agree"], "K2_each": k2a, "K2_ci": k2b, "K2_each_all_hits_denominator": k2_alt,
                   "K3_each": k3a, "K3_ci": k3b, "K4_em": k4a, "K4_random": k4b},
         "pooled_EM": {n: pooled(n) for n in [sel, *others]}, "pooled_wrong_rate": {n: pw(n) for n in [sel, *others[2:]]},
         "B9_pooled_wrong_rate": {"mean": float(b9r.mean()), "ci95": q(b9r)},
         "cheaper_B_with_EM_at_least_selected": [b for b in others if all(T[d].EM[b] >= T[d].EM[sel] - 1e-12 and
                                                 T[d].cost_pct_C0[b] <= T[d].cost_pct_C0[sel] for d in T)],
         "cheaper_B_with_pooled_EM_at_least_selected": [b for b in others if pooled(b) >= pooled(sel) - 1e-12 and
                                                 np.mean([T[d].cost_pct_C0[b] - T[d].cost_pct_C0[sel] for d in T]) <= 0],
         "max_mean_EM_any_X": max((100 * np.mean([T[d].EM[n] for d in T]), n) for n in names)}
    tab = []
    for d in T:
        t = T[d].copy()
        t.loc["B9"] = B9[d].mean()
        t.loc[["B0", "B1"], ["harm_hits", "help_hits"]] = np.nan         # no cache, no hits
        t.insert(0, "dataset", d)
        t["selected"] = t.index == sel
        for k in ("EM", "wrong_hits", "wrong_rate"):
            t[f"{k}_lo"], t[f"{k}_hi"] = np.nan, np.nan
            t.loc["B9", [f"{k}_lo", f"{k}_hi"]] = q(B9[d][k])
        for g, m in late[d].items():
            t.loc[f"{sel} gecikme {g}", list(m)] = pd.Series(m)
            t.loc[f"{sel} gecikme {g}", "dataset"] = d
        tab.append(t.rename_axis("system").reset_index())
        for n in ("B0", "B1", "B2", "B3", "B4", "B5"):                   # section 5: same numbers as the pre-check
            pre = json.loads((X.RES / f"racax_precheck_{d}.json").read_text(encoding="utf-8"))["rows"][n]
            assert round(T[d].EM[n], 4) == pre["EM"] and round(T[d].cost_pct_C0[n], 1) == pre["cost_pct"] and T[d].propagated[n] == pre["propagated"]
    tab = pd.concat(tab)
    tab.to_csv(X.RES / "racax_val_table.csv", index=False)
    D.to_csv(X.RES / "racax_val_diffs.csv", index=False)
    pd.concat([r.assign(dataset=d, system=n) for d in rows for n, r in rows[d].items() if n in (sel, *others)])[
        ["dataset", "system", "item", "kind", "hit", "false_hit", "entry_item", "entry_src", "approved", "served_by", "free",
         "bg_calls", "stored", "em", "em_free", "cost", "lat_s"]].to_csv(X.RES / "racax_val_items.csv", index=False)
    (X.RES / "racax_decision.json").write_text(json.dumps(J, indent=2, default=lambda o: o.item(), ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 260)
    show = ["dataset", "system", "EM", "cost_pct_C0", "p95_lat_s", "hit_rate", "n_gold_hits", "propagated", "wrong_hits", "wrong_rate",
            "edit_false_hits", "harm_hits", "help_hits", "admit_rate", "bg_cost_pct_C0", "bg_mean_lat_s"]
    print(tab[show].astype({c: float for c in show[2:]}).round(3).to_string())
    print(D.round(2).to_string())
    print(json.dumps(J, indent=1, default=lambda o: o.item(), ensure_ascii=False))


if __name__ == "__main__":
    main()
