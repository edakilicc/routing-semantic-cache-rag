"""POST-HOC (reporting only): paired cluster bootstrap of C4 (tau_adm = tau_r) minus C3 at tau_c = 0.90,
20b pair, test stream (PH1 settings of src.evaluate_test_p2, unchanged).

With tau_adm = tau_r the admission rule equals C3's, so the difference isolates RACA's reuse rule
(bypass + upgrade). The PH1 item rows were not stored, so the same deterministic offline replay of the
logged runs is repeated (no API calls, no threshold or setting changes); its totals are asserted to
equal results/p2_test_<ds>_20b_posthoc.csv before anything is written.

Quantities: propagated errors (count) and propagated errors per cache hit (share). Clusters = question
groups (`group`, as in the paper's other cluster bootstraps), 2,000 resamples, seed 42, percentiles.

    python -m src.analysis.ph1_bypass_boot
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test_p2 import build, locked, ph1_settings, sim
from src.replay import summarise
from src.replay_p2 import ROUTERS

N_BOOT = 2000
LABEL = ("POST-HOC (reporting only): paired cluster bootstrap over question groups, C4 (tau_adm = tau_r) "
         "- C3 at tau_c = 0.90, 20b pair, test stream; PH1 settings unchanged")


def arrays(rows):
    d = pd.DataFrame(rows)
    hit = d.hit.to_numpy(bool)
    prop = (hit & ~d.false_hit.to_numpy(bool) & (d.entry_model.to_numpy() == "small")
            & d.has_gold.to_numpy(bool) & (d.em.to_numpy(float) == 0))
    return d.group.to_numpy(), d.item.to_numpy(), hit.astype(int), prop.astype(int)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    res = ROOT / cfg["paths"]["results"]
    out = {}
    for ds in ("hotpotqa", "musique"):
        S, _ = locked(ds, "20b", cfg)
        ph1 = ph1_settings(S)
        stored = pd.read_csv(res / f"p2_test_{ds}_20b_posthoc.csv")
        stored = stored[(stored.split == "test") & stored.analysis.str.startswith("PH1")].set_index("key")
        stream, uses_emb, *_ = build(ds, "20b", "test", cfg)
        for tag in ("noent", "ent"):
            for n in ROUTERS:
                k3, k4 = f"C3_{n}_tc0.90_{tag}", f"C4_{n}_tc0.90_{tag}_adm=tau_r"
                r3, r4 = sim(stream, ph1[k3], uses_emb), sim(stream, ph1[k4], uses_emb)
                for k, r in ((k3, r3), (k4, r4)):
                    s = summarise(r)
                    assert s["propagated_errors"] == stored.loc[k, "propagated_errors"], (ds, k)
                    assert s["n_hits"] == stored.loc[k, "n_hits"], (ds, k)
                g, i3, h3, p3 = arrays(r3)
                _, i4, h4, p4 = arrays(r4)
                assert (i3 == i4).all()
                groups = np.unique(g)
                idx = {x: np.flatnonzero(g == x) for x in groups}
                rng = np.random.default_rng(seed)
                dc, dr = [], []
                for _ in range(N_BOOT):
                    t = np.concatenate([idx[x] for x in rng.choice(groups, len(groups))])
                    dc.append(p4[t].sum() - p3[t].sum())
                    dr.append(p4[t].sum() / h4[t].sum() - p3[t].sum() / h3[t].sum())
                ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                rc, rr = ci(dc), ci(dr)
                out[f"{ds}_{n}_{tag}"] = {
                    "C3_prop": int(p3.sum()), "C3_hits": int(h3.sum()), "C4_prop": int(p4.sum()),
                    "C4_hits": int(h4.sum()), "diff_prop": int(p4.sum() - p3.sum()), "diff_prop_ci95": rc,
                    "C3_share": p3.sum() / h3.sum(), "C4_share": p4.sum() / h4.sum(),
                    "diff_share": p4.sum() / h4.sum() - p3.sum() / h3.sum(), "diff_share_ci95": rr,
                    "share_ci_excludes_0": bool(rr[1] < 0 or rr[0] > 0),
                    "count_ci_excludes_0": bool(rc[1] < 0 or rc[0] > 0),
                    "n_items": len(g), "n_groups": len(groups)}
                print(ds, n, tag, out[f"{ds}_{n}_{tag}"], flush=True)
    (res / "p2_posthoc_ph1_bypass_boot.json").write_text(json.dumps(
        {"label": LABEL, "n_boot": N_BOOT, "seed": seed,
         "share": "propagated errors / cache hits", "results": out}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
