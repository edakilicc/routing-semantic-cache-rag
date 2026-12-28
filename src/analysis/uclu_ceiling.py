"""PLAN_UCLU: reproduction of the (f) val rows and section A (ceilings, stop rule).

    python -m src.analysis.uclu_ceiling <work dir>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import racax_lib as X, uclu_lib as U
from src.analysis.posthoc_p2 import load_verifier

STORED = {"C0": "C0", "router": "router_only", "B2": "cache_verifier_no_router", "B3": "strong_only", "B4": "raca", "B5": "admit_all"}


def add(d, stream):
    """Columns the metrics need, for rows of the RACA-X simulator (B3, B4, C0, router)."""
    by = {i.id: i for i in stream}
    d = d.assign(cand=d.hit | d.bypass, em_r1=[by[i].score(by[i].runs[by[i].r1].answer)[0] if by[i].has_gold else np.nan for i in d["item"]])
    return d.assign(em_cand=d.em.where(d.hit))


def baselines(st, tau, ver):
    """{name: rows}; B2 and B5 come from the new simulator and must equal the old one."""
    old = {k: X.simulate(st, next(c for c in X.B_CFGS if c.name == b), tau, ver, "exact")
           for k, b in (("C0", "B0"), ("router", "B1"), ("B2", "B2"), ("B3", "B3"), ("B4", "B4"), ("B5", "B5"))}
    pairs = []
    new = {"B2": U.simulate(st, U.rule_b("L"), ver), "B5": U.simulate(st, U.rule_b("R1"), ver, pairs=pairs)}
    for k, d in new.items():
        assert d.hit.equals(old[k].hit) and d.em.equals(old[k].em) and np.allclose(d.cost, old[k].cost), k
    return {k: new.get(k, add(v, st)) for k, v in old.items()}, old, pairs


def run(a):
    ds, work = a
    z = U.load(ds, work)
    st, (ver, info) = z["stream"], load_verifier(ds, "val")
    R, old, _ = baselines(st, z["tau_r"], ver)
    c0 = R["C0"].cost.mean()
    s = pd.read_csv(X.RES / "p2_posthoc_vrc_val.csv")
    s = s[(s.dataset == ds) & (s.pair == "20b")].set_index("system")
    for k, n in STORED.items():
        m = X.metrics(old[k], c0)
        ok = (abs(m["EM"] - s.EM[n]) < 1e-12 and abs(m["cost_per_q"] - s.cost_per_q[n]) < 1e-12 and m["n_hits"] == s.n_hits[n]
              and m["propagated"] == s.propagated_errors[n] and abs(m["p95_lat_s"] - s.p95_lat_s[n]) < 0.02)
        if not ok:
            raise SystemExit(f"STOP: stored val row not reproduced: {ds} {n}")
    for t in ("T1", "T2", "T3"):
        R[t] = U.simulate(st, U.rule_t(t), ver)
    R["T4"] = U.simulate(st, U.rule_b("R1"), ver, store=lambda q, m: q.has_gold and q.runs[m].em == 1)
    for t in ("T1", "T3"):
        R[f"{t} (edit cache kullanır)"] = U.simulate(st, U.rule_t(t, True), ver)
    assert info["missing_lookups"] == 0
    return pd.DataFrame({k: U.metrics(d, c0) for k, d in R.items()}).T.assign(dataset=ds)


def main():
    work = Path(sys.argv[1])
    with ProcessPoolExecutor(2) as ex:
        T = pd.concat(ex.map(run, [(d, work) for d in X.DATASETS])).rename_axis("system").reset_index()
    T.to_csv(X.RES / "uclu_tavan.csv", index=False)
    num = [c for c in T if c not in ("system", "dataset")]
    m = T.astype({c: float for c in num}).groupby("system")[["EM", "cost_pct_C0"]].mean()
    gain = lambda a, b: (100 * (m.EM[a] - m.EM[b]), m.cost_pct_C0[b] - m.cost_pct_C0[a])
    stop = lambda t: bool(gain(t, "B2")[0] < 2 and gain(t, "B2")[1] < 10)
    J = {"T3_vs_B2_EM_pts_and_cost_saving": gain("T3", "B2"), "stop": stop("T3"), "stop_if_edits_use_cache": stop("T3 (edit cache kullanır)"),
         "T1_vs_B5": gain("T1", "B5"), "T2_vs_B5": gain("T2", "B5"), "T4_vs_B5": gain("T4", "B5"),
         "T1_vs_B2": gain("T1", "B2"), "T2_vs_B2": gain("T2", "B2"),
         "unimportant_alone": {t: bool(gain(t, "B5")[0] < 1 and gain(t, "B5")[1] < 5) for t in ("T1", "T2")}}
    (X.RES / "uclu_tavan.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(T[["dataset", "system", "EM", "F1", "cost_pct_C0", "p95_lat_s", "hit_rate", "share_S", "share_L", "wrong_hits", "harm_hits", "help_hits",
             "edit_false_hits"]].to_string(float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
