"""POST-HOC: "verified routed cache" (PLAN.md 6.8, pre-registered 1b86cbb). No API calls.

Router R1 at its locked tau_r, tau_c = 0.90, entity check off, 20b verifier on (stored verdicts).
Admission rules: admit-all (C3), RACA (C4, tau_adm = tau_r, bypass + upgrade), strong-only (C4, tau_adm = inf).
Comparisons: C0, router only (C1 R1), cache + verifier without router (C2).

    python -m src.analysis.verified_routed_cache val    # val table + selection (commit before test)
    python -m src.analysis.verified_routed_cache test   # test once, with bootstrap CIs
"""
from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd

from src.analysis.posthoc_p2 import load_verifier
from src.config import ROOT, load_config
from src.evaluate_test_p2 import build, locked
from src.replay import summarise
from src.replay_p2 import SettingP2, simulate, use_router

TAU_C, EM_TOL, N_BOOT = 0.90, 0.02, 2000
LABEL = "POST-HOC (test seen before; PLAN.md 6.8, pre-registered 1b86cbb)"
RULES = ("admit_all", "raca", "strong_only")
RES = ROOT / "results"
SEL = RES / "p2_posthoc_vrc_selection.json"


def settings(S):
    tr = S["C1_R1"].tau_r
    return {"C0": (SettingP2("C0"), False),
            "router_only": (SettingP2("C1", tau_r=tr, router="R1"), False),
            "cache_verifier_no_router": (SettingP2("C2", tau_c=TAU_C, entity=False), True),
            "admit_all": (SettingP2("C3", tau_r=tr, tau_c=TAU_C, entity=False, router="R1"), True),
            "raca": (SettingP2("C4", tau_r=tr, tau_c=TAU_C, entity=False, tau_adm=tr, router="R1"), True),
            "strong_only": (SettingP2("C4", tau_r=tr, tau_c=TAU_C, entity=False, tau_adm=math.inf,
                                      router="R1"), True)}


def metrics(rows, c0_cpq):
    s = summarise(rows)
    return {"EM": s["EM"], "cost_per_q": s["cost_per_q"], "cost_pct_C0": 100 * s["cost_per_q"] / c0_cpq,
            "verifier_cost_usd": float(sum(r["verifier_cost"] for r in rows)),
            "mean_lat_s": s["mean_lat_s"], "p95_lat_s": s["p95_lat_s"], "hit_rate": s["hit_rate"],
            "n_hits": s["n_hits"], "edit_false_hits": s["edit_false_hits"], "n_edits": s["n_edits"],
            "n_false_hits": s["n_false_hits"], "propagated_errors": s["propagated_errors"],
            "share_small": s["share_small"], "n_bypass": s["n_bypass"]}


def stored_timings(stream, ds, pair, split):
    """Per-item router (R1) and embedding times recorded by the main run of this split
    (test: src.evaluate_test_p2 items; val: src.replay_p2 items), so that latencies match the main
    tables. Lookup times depend on the cache state of each configuration and stay re-measured."""
    f = RES / (f"p2_test_{ds}_{pair}_items.csv" if split == "test" else f"p2_replay_{ds}_{pair}_val_items.csv")
    d = pd.read_csv(f, low_memory=False, usecols=["item", "config_key", "router_ms", "embed_ms"])
    r = d[d.config_key == "C1_R1"].set_index("item").router_ms
    e = d[d.config_key == "C2"].set_index("item").embed_ms
    for it in stream:
        it.t_noemb["R1"] = float(r.loc[it.id])       # R1 does not use the embedding
        it.t_embed_ms = float(e.loc[it.id])
    return {"source": f.name, "router_R1_mean_ms": float(r.mean()), "embed_mean_ms": float(e.mean())}


def run_split(ds, pair, split, cfg):
    S, _ = locked(ds, pair, cfg)
    stream, uses_emb, *_ = build(ds, pair, split, cfg)
    timing = stored_timings(stream, ds, pair, split)
    use_router(stream, "R1", uses_emb)
    ver, info = load_verifier(ds, split)
    assert ver is not None, f"no verifier verdicts for {ds} {split}"
    rows = {k: simulate(stream, s, verifier=ver if v else None) for k, (s, v) in settings(S).items()}
    if info["missing_lookups"]:
        raise SystemExit(f"STOP: {info['missing_lookups']} verifier lookups without a stored verdict ({ds} {pair} {split})")
    c0 = summarise(rows["C0"])["cost_per_q"]
    return {k: metrics(r, c0) for k, r in rows.items()}, rows, {**info, "timings": timing}


def boot(a, b, c0, seed):
    """Paired cluster bootstrap over question groups: a - b."""
    A, B, C = (pd.DataFrame(x) for x in (a, b, c0))
    assert (A.item == B.item).all() and (A.item == C.item).all()
    g = A.group.to_numpy()
    groups = np.unique(g)
    idx = {x: np.flatnonzero(g == x) for x in groups}
    rng = np.random.default_rng(seed)

    def arr(d):
        hit = d.hit.to_numpy(bool)
        return {"gold": d.has_gold.to_numpy(bool), "em": d.em.to_numpy(float), "cost": d.cost.to_numpy(float),
                "lat": d.lat_s.to_numpy(float), "hit": hit,
                "efh": hit & (d.kind.to_numpy() == "edit"),
                "prop": hit & ~d.false_hit.to_numpy(bool) & (d.entry_model.to_numpy() == "small")
                & d.has_gold.to_numpy(bool) & (d.em.to_numpy(float) == 0)}
    X, Y, Z = arr(A), arr(B), arr(C)
    out = {k: [] for k in ("EM_pts", "cost_pct_C0_pts", "mean_lat_s", "p95_lat_s", "hit_rate_pts",
                           "edit_false_hits", "propagated_errors")}
    for _ in range(N_BOOT):
        t = np.concatenate([idx[x] for x in rng.choice(groups, len(groups))])
        gt = t[X["gold"][t]]
        out["EM_pts"].append(100 * (X["em"][gt].mean() - Y["em"][gt].mean()))
        out["cost_pct_C0_pts"].append(100 * (X["cost"][t].mean() - Y["cost"][t].mean()) / Z["cost"][t].mean())
        out["mean_lat_s"].append(np.nanmean(X["lat"][t]) - np.nanmean(Y["lat"][t]))
        out["p95_lat_s"].append(np.nanpercentile(X["lat"][t], 95) - np.nanpercentile(Y["lat"][t], 95))
        out["hit_rate_pts"].append(100 * (X["hit"][t].mean() - Y["hit"][t].mean()))
        out["edit_false_hits"].append(X["efh"][t].sum() - Y["efh"][t].sum())
        out["propagated_errors"].append(X["prop"][t].sum() - Y["prop"][t].sum())
    c0cpq = Z["cost"].mean()
    point = {"EM_pts": 100 * (X["em"][X["gold"]].mean() - Y["em"][Y["gold"]].mean()),
             "cost_pct_C0_pts": 100 * (X["cost"].mean() - Y["cost"].mean()) / c0cpq,
             "mean_lat_s": np.nanmean(X["lat"]) - np.nanmean(Y["lat"]),
             "p95_lat_s": np.nanpercentile(X["lat"], 95) - np.nanpercentile(Y["lat"], 95),
             "hit_rate_pts": 100 * (X["hit"].mean() - Y["hit"].mean()),
             "edit_false_hits": int(X["efh"].sum() - Y["efh"].sum()),
             "propagated_errors": int(X["prop"].sum() - Y["prop"].sum())}
    return {k: {"diff": float(point[k]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for k, v in out.items()}


def select(m):
    c0 = m["C0"]["EM"]
    ok = [r for r in RULES if m[r]["EM"] >= c0 - EM_TOL - 1e-12]
    if not ok:
        return None
    return min(ok, key=lambda r: (m[r]["propagated_errors"], m[r]["cost_per_q"]))


def table(rows_out, split):
    df = pd.DataFrame(rows_out)
    df.insert(0, "label", LABEL)
    df.to_csv(RES / f"p2_posthoc_vrc_{split}.csv", index=False)
    return df


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    cfg = load_config()
    seed = cfg["seed"]
    if split == "val":
        out, sel, infos = [], {}, {}
        for ds in ("hotpotqa", "musique"):
            for pair in ("20b", "qwen4"):
                m, _, info = run_split(ds, pair, "val", cfg)
                infos[f"{ds}_{pair}"] = info
                sel[f"{ds}_{pair}"] = select(m)
                out += [{"dataset": ds, "pair": pair, "split": "val", "system": k, **v} for k, v in m.items()]
                print(ds, pair, "selected:", sel[f"{ds}_{pair}"], flush=True)
        table(out, "val")
        SEL.write_text(json.dumps({"label": LABEL, "rule": "EM >= C0 - 2 pts on val; fewest propagated errors; "
                                   "ties: lowest cost per question", "selected": sel, "verifier_val": infos},
                                  indent=2), encoding="utf-8")
        return
    assert split == "test"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(SEL)], cwd=ROOT, capture_output=True)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(SEL)], cwd=ROOT)
    if tracked.returncode or dirty.returncode:
        raise SystemExit("selection must be committed before the test stream is evaluated")
    sel = json.loads(SEL.read_text(encoding="utf-8"))["selected"]
    out, diffs, infos = [], [], {}
    for ds in ("hotpotqa", "musique"):
        for pair in ("20b", "qwen4"):
            m, rows, info = run_split(ds, pair, "test", cfg)
            infos[f"{ds}_{pair}"] = info
            out += [{"dataset": ds, "pair": pair, "split": "test", "system": k,
                     "selected_on_val": k == sel[f"{ds}_{pair}"], **v} for k, v in m.items()]
            s = sel[f"{ds}_{pair}"]
            if s is None:
                continue
            for other in ("C0", "router_only", "cache_verifier_no_router"):
                b = boot(rows[s], rows[other], rows["C0"], seed)
                diffs.append({"dataset": ds, "pair": pair, "selected": s, "comparison": f"{s} - {other}",
                              **{f"{k}_{x}": (v["diff"] if x == "diff" else v["ci95"]) for k, v in b.items()
                                 for x in ("diff", "ci95")}})
            print(ds, pair, "done", flush=True)
    table(out, "test")
    d = pd.DataFrame(diffs)
    d.insert(0, "label", LABEL)
    d.to_csv(RES / "p2_posthoc_vrc_test_diffs.csv", index=False)
    (RES / "p2_posthoc_vrc_meta.json").write_text(json.dumps({
        "label": LABEL, "bootstrap": f"paired cluster bootstrap over question groups, {N_BOOT}, seed {seed}",
        "verifier_test": infos}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
