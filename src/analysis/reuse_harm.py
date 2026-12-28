"""POST-HOC: effect of reused wrong answers (PLAN.md 6.9, pre-registered f80c138). No API calls.

For every cache hit with a gold answer, the EM of the served answer is compared with the EM of the logged
answer the same system would give without the cache (router systems: small model if p_hat >= tau_r, else
strong; C2: strong). The deterministic offline replay of the logged runs is repeated; its totals must equal
the stored results, and net / n_gold must equal EM(system) - EM(cache-free system), otherwise the script stops.
wrongS / harmS count correct matches only (= propagated errors); false hits that serve a small-model answer are
counted separately (wrongS_fh, harmS_fh) and enter net (deviation noted in PLAN.md 6.9).

    python -m src.analysis.reuse_harm            # results/p2_posthoc_harm_counts.csv, ..._hits.csv
"""
from __future__ import annotations

import math
from multiprocessing import Pool

import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test_p2 import build, locked, ph1_settings, sim
from src.replay import summarise
from src.replay_p2 import ROUTERS, SettingP2

RES = ROOT / "results"
LABEL = "POST-HOC (test seen before; PLAN.md 6.9, pre-registered f80c138)"


def settings(ds, pair, S):
    """[(part, config label, setting, cache-free setting, stored result file, stored key)]"""
    ph1 = ph1_settings(S)
    out = []

    def a(label, key, router="R1"):
        s = ph1[key]
        base = SettingP2("C0") if s.config == "C2" else SettingP2("C1", tau_r=s.tau_r, router=router)
        out.append(("a", label, s, base, "posthoc", key))
    if pair == "20b":                                  # C2 does not depend on the pair
        a("C2", "C2_tc0.90_noent")
    a("C3R1", "C3_R1_tc0.90_noent")
    if pair == "20b":
        a("C4R1", "C4_R1_tc0.90_noent_adm=tau_r")
    a("C4sR1", "C4_R1_tc0.90_noent_adm=inf")
    if (ds, pair) == ("musique", "qwen4"):
        for n in ROUTERS:
            c4 = S[f"C4_{n}"]
            s = SettingP2("C4", c4.tau_r, c4.tau_c, c4.entity, c4.tau_r, router=n)
            out.append(("b", f"curve{n}", s, SettingP2("C1", tau_r=c4.tau_r, router=n), "tau_adm_curve", n))
    return out


def stored_row(ds, pair, kind, key):
    d = pd.read_csv(RES / f"p2_test_{ds}_{pair}_{kind}.csv")
    d = d[d.split == "test"]
    if kind == "posthoc":
        d = d[d.key == key]
    else:                                              # admit-all end of the curve: lowest tau_adm = tau_r
        d = d[(d.policy == "raca") & (d.router == key)].sort_values("tau_adm").iloc[:1]
        assert abs(d.tau_adm.iloc[0] - d.tau_r.iloc[0]) < 1e-12
    assert len(d) == 1, (kind, key, len(d))
    return d.iloc[0]


def check(ok, msg):
    if not ok:
        raise SystemExit(f"STOP: {msg}")


def run(ds):
    cfg = load_config()
    counts, hits = [], []
    for pair in ("20b", "qwen4"):
        S, _ = locked(ds, pair, cfg)
        stream, uses_emb, *_ = build(ds, pair, "test", cfg)
        for part, label, s, base, kind, key in settings(ds, pair, S):
            where = f"{ds} {pair} {label}"
            rows, free = sim(stream, s, uses_emb), sim(stream, base, uses_emb)
            m, m0, st = summarise(rows), summarise(free), stored_row(ds, pair, kind, key)
            for c in ("propagated_errors", "n_hits", "n_gold", "n_false_hits"):
                check(int(m[c]) == int(st[c]), f"{where}: {c} {m[c]} != stored {st[c]}")
            check(abs(m["EM"] - st.EM) < 1e-12, f"{where}: EM {m['EM']} != stored {st.EM}")
            d, f = pd.DataFrame(rows), pd.DataFrame(free)
            assert (d["item"] == f["item"]).all()
            check(d[d.has_gold & ~d.hit].em.equals(f[d.has_gold & ~d.hit].em), f"{where}: a miss differs from cache-free")
            h = d[d.has_gold & d.hit][["item", "group", "entry_item", "entry_model", "false_hit", "em"]].copy()
            h["em_free"], h["model_free"] = f.em[h.index], f.served_by[h.index]
            wrong, small, fh = h.em == 0, h.entry_model == "small", h.false_hit.astype(bool)
            harm = wrong & (h.em_free == 1)
            r = {"n_gold_hits": len(h), "n_gold_false_hits": int(h.false_hit.sum()),
                 "wrongS": int((wrong & small & ~fh).sum()), "wrongS_fh": int((wrong & small & fh).sum()),
                 "wrongL_fh": int((wrong & ~small & fh).sum()), "wrongL": int((wrong & ~small).sum()),
                 "harmS": int((harm & small & ~fh).sum()), "harmS_fh": int((harm & small & fh).sum()), "harmL": int((harm & ~small).sum()),
                 "help": int(((h.em == 1) & (h.em_free == 0)).sum())}
            r["anyway"] = r["wrongS"] - r["harmS"]
            r["net"] = r["help"] - r["harmS"] - r["harmL"] - r["harmS_fh"]
            check(r["wrongS"] == int(st.propagated_errors), f"{where}: wrongS {r['wrongS']} != propagated {st.propagated_errors}")
            dem = m["EM"] - m0["EM"]
            check(abs(r["net"] / m["n_gold"] - dem) < 1e-9, f"{where}: net/n {r['net'] / m['n_gold']} != dEM {dem}")
            counts.append({"label": LABEL, "part": part, "dataset": ds, "pair": pair, "config": label,
                           "tau_r": s.tau_r, "tau_c": s.tau_c, "entity_check": s.entity,
                           "tau_adm": s.tau_adm if not math.isnan(s.tau_adm) else None, "n_gold": m["n_gold"],
                           **r, "EM": m["EM"], "EM_cache_free": m0["EM"], "net_over_n_gold": r["net"] / m["n_gold"]})
            hits.append(h.assign(part=part, dataset=ds, pair=pair, config=label))
            print(where, r, f"dEM {100 * dem:+.3f} pts OK", flush=True)
        del stream
    return counts, hits


def main():
    with Pool(2) as p:                                 # one process per dataset
        out = p.map(run, ("hotpotqa", "musique"), chunksize=1)
    counts, hits = [c for o in out for c in o[0]], [h for o in out for h in o[1]]
    pd.DataFrame(counts).to_csv(RES / "p2_posthoc_harm_counts.csv", index=False)
    pd.concat(hits).to_csv(RES / "p2_posthoc_harm_hits.csv", index=False)


if __name__ == "__main__":
    main()
