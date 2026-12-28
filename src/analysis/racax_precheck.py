"""RACA-X section 0: record coverage, common train questions, reproduction of the stored val rows.

    python -m src.analysis.racax_precheck <hotpotqa|musique> <directory for the prepared val stream>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

from src.analysis import racax_lib as X
from src.analysis.posthoc_p2 import load_verifier
from src.analysis.verified_routed_cache import settings, stored_timings
from src.config import load_config
from src.evaluate_test_p2 import build, locked
from src.replay import summarise
from src.replay_p2 import _latest, simulate as old_simulate, use_router
from src.routing_p2 import load_train, pair_spec

NAMES = {"C0": "B0", "router_only": "B1", "cache_verifier_no_router": "B2", "strong_only": "B3", "raca": "B4",
         "admit_all": "B5"}


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    cfg = load_config()
    S, _ = locked(ds, "20b", cfg)
    stream, uses_emb, *_ = build(ds, "20b", "val", cfg)
    stored_timings(stream, ds, "20b", "val")
    use_router(stream, "R1", uses_emb)
    q = {i.id: i for i in X.RP.load_items(ds, cfg, pair_spec("qwen4", ds, cfg), "val")}
    rep = {"dataset": ds, "val_items": {k: sum(i.kind == k for i in stream) for k in ("original", "paraphrase", "edit")},
           "missing_M": sum(i.id not in q for i in stream)}
    for i in stream:                                        # load_items fails on a missing S/L/M record
        i.runs = {"S": i.small, "L": i.strong, "M": q[i.id].small}
        assert q[i.id].strong.answer == i.strong.answer and q[i.id].text == i.text
    rep["empty_answers"] = {m: sum(not i.runs[m].answer for i in stream) for m in "SLM"}
    rep["invalid_latency"] = {m: sum(i.runs[m].lat_s != i.runs[m].lat_s for i in stream) for m in "SLM"}
    tr = {p: {x["qid"] for x in load_train(ds, cfg, pair_spec(p, ds, cfg))} for p in ("20b", "qwen4")}
    rep["train"] = {"S": len(tr["20b"]), "M": len(tr["qwen4"]), "common": len(tr["20b"] & tr["qwen4"])}
    ver, info = load_verifier(ds, "val")
    tau_r = S["C1_R1"].tau_r
    st = pd.read_csv(X.RES / "p2_posthoc_vrc_val.csv")
    st = st[(st.dataset == ds) & (st.pair == "20b")].set_index("system")
    c0 = None
    rep["rows"], ok = {}, True
    for k, (s, v) in settings(S).items():
        o = summarise(old_simulate(stream, s, verifier=ver if v else None))
        d = X.simulate(stream, next(c for c in X.B_CFGS if c.name == NAMES[k]), tau_r, ver, "exact")
        c0 = c0 or d.cost.mean()
        m, r = X.metrics(d, c0), st.loc[k]
        same = (abs(m["EM"] - r.EM) < 1e-12 and abs(m["cost_per_q"] - r.cost_per_q) < 1e-12
                and m["n_hits"] == r.n_hits and m["edit_false_hits"] == r.edit_false_hits
                and m["propagated"] == r.propagated_errors and abs(o["EM"] - r.EM) < 1e-12
                and abs(o["cost_per_q"] - r.cost_per_q) < 1e-12 and o["propagated_errors"] == r.propagated_errors
                and abs(m["p95_lat_s"] - r.p95_lat_s) < 0.02)
        ok &= bool(same)
        rep["rows"][NAMES[k]] = {"EM": round(m["EM"], 4), "cost_pct": round(m["cost_pct_C0"], 1),
                                 "propagated": m["propagated"], "equals_stored": bool(same)}
    rep["verifier_missing"] = info["missing_lookups"]
    rep["all_rows_reproduced"] = ok
    X.RES.joinpath(f"racax_precheck_{ds}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    if not ok or info["missing_lookups"]:
        raise SystemExit("STOP: stored val rows not reproduced")
    for i in stream:
        i._memo = {}
    (out / f"racax_stream_{ds}.pkl").write_bytes(pickle.dumps({"stream": stream, "tau_r": tau_r}))


if __name__ == "__main__":
    main()
