"""POST-HOC analyses (a)-(e) on Phase 2 (PLAN.md 6.2, pre-registered 18.12.2026, commit ed30d66).

  python -m src.analysis.posthoc_p2 run hotpotqa --pair 20b --unlock-test [--parts c,d,e]
  python -m src.analysis.posthoc_p2 verify hotpotqa --max-cost-usd 0.09      # API, (e) only
  python -m src.analysis.posthoc_p2 summary                                   # (a)/(b) table, (c) figure

Locked routers and thresholds (config.yaml thresholds_p2) are used unchanged; nothing is selected.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test import row_summary
from src.evaluate_test_p2 import ROUTERS, build, locked, sim
from src.logging_utils import append_jsonl, read_jsonl
from src.replay import ece
from src.replay_p2 import SettingP2

SEED_BOOT, N_BOOT = 42, 2000
MIN_COS_VERIFY = 0.835      # >= 0.84 (smallest tau_c used) with a margin for float differences
COLS = ["n_items", "n_gold", "EM", "dEM_vs_C0", "cost_per_q", "p95_lat_s", "hit_rate", "n_hits",
        "n_false_hits", "edit_false_hits", "n_edits", "propagated_errors", "share_small"]


def res_dir(cfg):
    return ROOT / cfg["paths"]["results"]


# ---------------------------------------------------------------- (c) calibration
def calib_rows(stream, split):
    rows, pts = [], []
    o = [it for it in stream if it.kind == "original"]
    g = [it for it in stream if it.has_gold]
    sets = {n: (np.array([it.ph[n] for it in o]), np.array([it.small.em for it in o], float)) for n in ROUTERS}
    sets["C5_cascade"] = (np.array([it.casc for it in g]), np.array([it.small.em for it in g], float))
    rng = np.random.default_rng(SEED_BOOT)
    for name, (p, y) in sets.items():
        idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
        e_b = [ece(y[i], p[i]) for i in idx]
        b_b = [float(np.mean((p[i] - y[i]) ** 2)) for i in idx]
        rows.append({"split": split, "score": name, "n": len(y), "positive_rate": float(y.mean()),
                     "mean_p": float(p.mean()), "mean_p_minus_rate": float(p.mean() - y.mean()),
                     "ECE": ece(y, p), "ECE_ci95": [float(np.percentile(e_b, 2.5)), float(np.percentile(e_b, 97.5))],
                     "Brier": float(np.mean((p - y) ** 2)),
                     "Brier_ci95": [float(np.percentile(b_b, 2.5)), float(np.percentile(b_b, 97.5))]})
        pts += [{"split": split, "score": name, "p": float(a), "y": float(b)} for a, b in zip(p, y)]
    return rows, pts


# ---------------------------------------------------------------- (d)/(e) settings
def cache_settings(S):
    out = {}
    for k in ["C2"] + [f"{c}_{n}" for c in ("C3", "C4") for n in ROUTERS]:
        out[f"locked {k}"] = S[k]
    out["tc0.90 C2"] = SettingP2("C2", tau_c=0.90, entity=False)
    for n in ROUTERS:
        tr = S[f"C1_{n}"].tau_r
        out[f"tc0.90 C3_{n}"] = SettingP2("C3", tau_r=tr, tau_c=0.90, entity=False, router=n)
        out[f"tc0.90 C4_{n}"] = SettingP2("C4", tau_r=tr, tau_c=0.90, entity=False, tau_adm=tr, router=n)
    return out


def with_ordinal(s):
    d = dict(s.__dict__)
    d["ordinal"] = True
    return SettingP2(**d)


def verdict_path(ds, split):
    return ROOT / "data" / "cache_eval" / f"verifier_{ds}_p2_{split}.jsonl"


def load_verifier(ds, split):
    p = verdict_path(ds, split)
    if not p.exists():
        return None, {}
    v = {(r["a"], r["b"]): r for r in read_jsonl(p)}
    info = {"n_verdicts": len(v), "said_same": int(sum(r["same"] for r in v.values())),
            "errors": int(sum(1 for r in v.values() if r.get("error_code"))), "missing_lookups": 0}

    def verifier(entry, query_id):
        r = v.get((entry.item_id, query_id))
        if r is None:                       # pair not verified: treated as 'different'
            info["missing_lookups"] += 1
            return False, 0.0, 0.0
        return bool(r["same"]) and not r.get("error_code"), r["cost_usd"], r["latency_ms"] or 0.0
    return verifier, info


def run(ds, pair, cfg, parts):
    S, _ = locked(ds, pair, cfg)
    res = res_dir(cfg)
    calib, pts, cache_rows, meta = [], [], [], {"dataset": ds, "pair": pair, "label": "POST-HOC", "parts": parts}
    for split in ("val", "test"):
        stream, uses_emb, *_ = build(ds, pair, split, cfg)
        if "c" in parts:
            r, p = calib_rows(stream, split)
            calib += r
            pts += p
        if "d" in parts or "e" in parts:
            c0 = sim(stream, S["C0"], uses_emb)
            ver, vinfo = load_verifier(ds, split) if "e" in parts else (None, {})
            if "e" in parts:
                meta[f"verifier_{split}"] = vinfo or "no verdict file: (e) not replayed"
            for name, s in cache_settings(S).items():
                base = row_summary(sim(stream, s, uses_emb), c0, SEED_BOOT)
                cache_rows.append({"analysis": "baseline (no extra check)", "split": split, "setting": name,
                                   **s.as_dict(), "router": s.router, **{c: base[c] for c in COLS}})
                if "d" in parts:
                    r = row_summary(sim(stream, with_ordinal(s), uses_emb), c0, SEED_BOOT)
                    cache_rows.append({"analysis": "(d) ordinal check (post-hoc)", "split": split, "setting": name,
                                       **s.as_dict(), "router": s.router, **{c: r[c] for c in COLS},
                                       "dEM_vs_baseline": r["EM"] - base["EM"]})
                if ver is not None:
                    from src.replay_p2 import use_router, simulate
                    use_router(stream, s.router if s.router in ROUTERS else "R1", uses_emb)
                    rows = simulate(stream, s, verifier=ver)
                    r = row_summary(rows, c0, SEED_BOOT)
                    cache_rows.append({"analysis": "(e) 20b verifier (post-hoc)", "split": split, "setting": name,
                                       **s.as_dict(), "router": s.router, **{c: r[c] for c in COLS},
                                       "dEM_vs_baseline": r["EM"] - base["EM"],
                                       "verifier_cost_usd": float(sum(x["verifier_cost"] for x in rows))})
        del stream
    tag = f"p2_posthoc_{ds}_{pair}"
    if calib:
        pd.DataFrame(calib).to_csv(res / f"{tag}_calibration.csv", index=False)
        pd.DataFrame(pts).to_csv(res / f"{tag}_calibration_points.csv", index=False)
    if cache_rows:
        suffix = "cache_checks" if "e" not in parts else "cache_checks_verifier"
        pd.DataFrame(cache_rows).to_csv(res / f"{tag}_{suffix}.csv", index=False)
    (res / f"{tag}_meta_{''.join(parts)}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- (e) API
def verify(ds, cfg, max_cost):
    from src.analysis.explore_cache import VERIFIER_PROMPT_VERSION, VERIFIER_SYSTEM, VERIFIER_USER, parse_verdict
    from src.cost import call_cost
    from src.llm import LLMClient
    from src.replay import stream_order
    from src.replay_p2 import load_items
    from src.retrieval import embed
    from src.routing_p2 import pair_spec
    small = cfg["models"]["small"]
    client, spent, n = LLMClient(cfg), 0.0, 0
    for split in ("val", "test"):
        stream = stream_order(load_items(ds, cfg, pair_spec("20b", ds, cfg), split), cfg["seed"])
        E = embed([it.text for it in stream])
        Sm = E @ E.T
        pairs = [(stream[i].id, stream[j].id, float(Sm[i, j])) for j in range(len(stream))
                 for i in range(j) if Sm[i, j] >= MIN_COS_VERIFY]
        text = {it.id: it.text for it in stream}
        path = verdict_path(ds, split)
        done = {(r["a"], r["b"]) for r in read_jsonl(path)} if path.exists() else set()
        todo = [p for p in pairs if (p[0], p[1]) not in done]
        print(f"{ds} {split}: {len(pairs)} pairs with cosine >= {MIN_COS_VERIFY}, {len(todo)} to verify", flush=True)
        for a, b, cos in todo:
            if spent >= max_cost:
                print(f"STOP: spent {spent:.4f} USD >= {max_cost}")
                return
            msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                    {"role": "user", "content": VERIFIER_USER.format(a=text[a], b=text[b])}]
            r = client.chat(small, msgs, log_path=ROOT / "logs" / f"p2_cache_verifier_{ds}.jsonl",
                            log_extra={"task": "cache_verifier_p2", "split": split, "a": a, "b": b,
                                       "prompt_version": VERIFIER_PROMPT_VERSION})
            c = call_cost(small, r.input_tokens, r.output_tokens, r.reasoning_tokens, r.cached_input_tokens or 0, cfg)
            spent += c
            append_jsonl(path, {"a": a, "b": b, "cos": cos, "same": parse_verdict(r.content), "raw": r.content,
                                "error_code": r.error_code, "cost_usd": c, "latency_ms": r.latency_ms,
                                "model": small, "prompt_version": VERIFIER_PROMPT_VERSION})
            n += 1
    print(f"verified {n} pairs now, spend {spent:.4f} USD")


# ---------------------------------------------------------------- summary
def summary(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, figs = res_dir(cfg), ROOT / cfg["paths"]["figures"]
    rows = []
    for ds in ("hotpotqa", "musique"):
        for pair in ("20b", "qwen4"):
            d = json.loads((res / f"p2_test_{ds}_{pair}_results.json").read_text(encoding="utf-8"))
            vsel = json.loads((res / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["selected"]
            m, R = d["meta"], d["results"]
            for n in ROUTERS:
                for split, src in (("val", vsel), ("test", R)):
                    for c in ("C1", "C3", "C4"):
                        k = f"{c}_{n}"
                        rows.append({"dataset": ds, "pair": pair, "router": n, "split": split, "config": c,
                                     "AUC": m["router_AUC"][split][n]["AUC"],
                                     "AUC_ci95": m["router_AUC"][split][n]["AUC_ci95"],
                                     "EM": src[k]["EM"], "cost_per_q": src[k]["cost_per_q"],
                                     "p95_lat_s": src[k]["p95_lat_s"], "share_small": src[k]["share_small"],
                                     "propagated_errors": src[k]["propagated_errors"],
                                     "prefix_cost_usd": src[k].get("prefix_cost_usd"),
                                     "random_EM": (src.get("random_same_share_as_C1") or {}).get(n, {}).get("EM")
                                     if c == "C1" else None})
    pd.DataFrame(rows).to_csv(res / "p2_posthoc_routers_ab_summary.csv", index=False)
    plot_calibration(cfg)
    print("->", res / "p2_posthoc_routers_ab_summary.csv")


def plot_calibration(cfg):
    """Reliability diagrams (one figure per pair) from the stored calibration points; drawn at the printed
    size (\\textwidth = 7.14 in), so font sizes are the sizes on the page (all >= 7 pt)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, figs = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    ds_name = {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}
    sc_name = {"C5_cascade": "Cascade (C5)"}
    split_name = {"val": "validation", "test": "test"}
    for pair in ("20b", "qwen4"):
        fig, axes = plt.subplots(2, 4, figsize=(7.14, 4.5), sharex=True, sharey=True)
        for r_, ds in enumerate(("hotpotqa", "musique")):
            p = res / f"p2_posthoc_{ds}_{pair}_calibration_points.csv"
            if not p.exists():
                continue
            P = pd.read_csv(p)
            C = pd.read_csv(res / f"p2_posthoc_{ds}_{pair}_calibration.csv")
            for c_, sc in enumerate(list(ROUTERS) + ["C5_cascade"]):
                ax = axes[r_, c_]
                ax.plot([0, 1], [0, 1], color="#9e9e9e", lw=0.9, ls="--")
                ece = []
                for split, col in (("val", "#9a9a9a"), ("test", "#257de0")):
                    q = P[(P.score == sc) & (P.split == split)]
                    b = np.clip((q.p * 10).astype(int), 0, 9)
                    g = q.groupby(b).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
                    ece.append(C[(C.score == sc) & (C.split == split)].ECE.iloc[0])
                    ax.plot(g.p, g.y, marker="o", ms=3.2, lw=1.4, color=col)
                ax.set_title(f"{ds_name[ds]} · {sc_name.get(sc, sc)}", fontsize=9, color="#191919")
                ax.text(0.03, 0.97, f"ECE val {ece[0]:.3f}\nECE test {ece[1]:.3f}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=8, color="#191919", linespacing=1.15)
                ax.set_ylim(-0.04, 1.36)                 # free band above 1 for the ECE values
                ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax.set_xticks([0, 0.5, 1.0])
                ax.grid(True, color="#e7e7e7", lw=0.5)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                ax.tick_params(labelsize=8, colors="#666666")
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color="#9a9a9a", lw=1.4, marker="o", ms=3.2, label="validation"),
             Line2D([], [], color="#257de0", lw=1.4, marker="o", ms=3.2, label="test"),
             Line2D([], [], color="#9e9e9e", lw=0.9, ls="--", label="perfect calibration (diagonal)")]
        fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=8.5,
                   columnspacing=1.8, handletextpad=0.5)
        fig.supxlabel("Predicted probability that the small model is correct", fontsize=9, color="#666666", y=0.012)
        fig.supylabel("Observed share answered correctly", fontsize=9, color="#666666", x=0.008)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.12, hspace=0.30, wspace=0.10)
        fig.savefig(figs / f"p2_calibration_{pair}.png", dpi=300)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "verify", "summary"])
    ap.add_argument("dataset", nargs="?", choices=["hotpotqa", "musique"])
    ap.add_argument("--pair", default="20b", choices=["20b", "qwen4"])
    ap.add_argument("--parts", default="c,d")
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=0.0)
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "summary":
        return summary(cfg)
    if a.cmd == "verify":
        if a.max_cost_usd <= 0:
            raise SystemExit("--max-cost-usd required (user approval)")
        return verify(a.dataset, cfg, a.max_cost_usd)
    if not a.unlock_test:
        raise SystemExit("includes the test split: --unlock-test (thresholds_p2 LOCKED)")
    run(a.dataset, a.pair, cfg, a.parts.split(","))


if __name__ == "__main__":
    main()
