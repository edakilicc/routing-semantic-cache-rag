"""Step 4.1 router + tau_r for routing-only (C1), chosen on val only.

  python -m src.routing hotpotqa
  python -m src.routing musique

Test rule (PLAN.md decision 16): records of the test split are skipped while reading
the log; no test score is computed here.

Router (PAPER_DRAFT III-B): p_hat(q) = P(small model answers q correctly | e(q)), e = MiniLM
embedding of the question, logistic regression trained on router_train. Label: the small
model's logged run is correct = EM 1 (same definition as the oracle router and the EM-based
selection rule). Regularisation C: 5-fold stratified CV on router_train (log-loss), seed 42.

tau_r (PLAN.md 5.1): route to the small model if p_hat >= tau_r. On val, sweep tau_r over
the observed p_hat values and pick the LOWEST-COST setting whose EM is at most 2 points
below strong-only on val; ties -> higher EM, then higher tau_r. The length-based router
(shorter question -> small model) gets its threshold by the same rule. Random (same share
of small-model questions as the learned router, expectation over 2000 draws) and oracle
(small iff its EM = 1) are references. A routed question's EM/F1/cost/latency are those
of the chosen model's logged run (offline replay). Latency follows decision 18 (a job with
any single LLM call > api.timeout_s has invalid latency and is left out of latency means).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl
from src.retrieval import embed, tokenize

ALLOWED_SPLITS = ("router_train", "val")   # never "test" (decision 16)
N_BOOT = 2000
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
EM_TOLERANCE = 0.02


def latency_valid(r: dict, timeout_s: float) -> bool:
    return all((s.get("llm_latency_ms") or 0) <= timeout_s * 1000 for s in r["steps"])


def load_pairs(dataset: str, cfg: dict) -> pd.DataFrame:
    small, strong = cfg["models"]["small"], cfg["models"]["strong"]
    timeout = cfg["api"]["timeout_s"]
    latest = {}
    for r in read_jsonl(ROOT / "logs" / f"main_{dataset}.jsonl"):
        if r["split"] not in ALLOWED_SPLITS:      # test records are not even kept
            continue
        latest[(r["qid"], r["model"])] = r
    rows = []
    for qid in sorted({q for q, _ in latest}):
        s, b = latest.get((qid, small)), latest.get((qid, strong))
        if s is None or b is None:
            raise SystemExit(f"{qid}: missing a model's run")
        rows.append({
            "qid": qid, "split": s["split"], "qtype": s["qtype"], "question": s["question"],
            "em_s": s["scores"]["em"], "f1_s": s["scores"]["f1"],
            "em_b": b["scores"]["em"], "f1_b": b["scores"]["f1"],
            "cost_s": s["cost_usd"], "cost_b": b["cost_usd"],
            "lat_s": s["latency_ms"] / 1000 if latency_valid(s, timeout) else np.nan,
            "lat_b": b["latency_ms"] / 1000 if latency_valid(b, timeout) else np.nan,
        })
    df = pd.DataFrame(rows)
    assert set(df["split"]) <= set(ALLOWED_SPLITS)
    return df


def outcome(df: pd.DataFrame, use_small: np.ndarray) -> dict:
    u = use_small.astype(bool)
    pick = lambda a, b: np.where(u, df[a].to_numpy(), df[b].to_numpy())
    return {"share_small": float(u.mean()), "EM": float(pick("em_s", "em_b").mean()),
            "F1": float(pick("f1_s", "f1_b").mean()),
            "cost_usd": float(pick("cost_s", "cost_b").sum()),
            "mean_latency_s": float(np.nanmean(pick("lat_s", "lat_b")))}


def sweep(df: pd.DataFrame, score: np.ndarray, name: str) -> pd.DataFrame:
    """Route small if score >= tau, for tau over all observed scores and +inf."""
    taus = np.concatenate([np.unique(score)[::-1], [np.inf]])
    return pd.DataFrame([{"router": name, "tau": float(t), **outcome(df, score >= t)}
                         for t in taus])


def select(sw: pd.DataFrame, em_strong: float) -> pd.Series:
    ok = sw[sw["EM"] >= em_strong - EM_TOLERANCE - 1e-12]
    ok = ok.sort_values(["cost_usd", "EM", "tau"], ascending=[True, False, False])
    return ok.iloc[0]


def boot_auc(y: np.ndarray, p: np.ndarray, rng) -> list[float]:
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(roc_auc_score(y, p)), float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5))]


def calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> list[dict]:
    """Equal-count (quantile) bins: p_hat is concentrated in a narrow range, so equal-width
    bins would put almost every question into one bin."""
    order = np.argsort(p, kind="stable")
    out = []
    for idx in np.array_split(order, n_bins):
        out.append({"bin": f"{p[idx].min():.3f}-{p[idx].max():.3f}", "n": int(len(idx)),
                    "mean_p_hat": float(p[idx].mean()), "frac_small_correct": float(y[idx].mean())})
    return out


INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_calibration(cal: list[dict], dataset: str, auc: list[float], path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=200)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--", zorder=1)
    x = [c["mean_p_hat"] for c in cal]
    y = [c["frac_small_correct"] for c in cal]
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"mean predicted p̂ per quintile (val, n={cal[0]['n']} each)", fontsize=8,
                  color=INK2)
    ax.set_ylabel("small model correct (EM), share", fontsize=8, color=INK2)
    ax.set_title(f"Router calibration, {dataset} val (AUC {auc[0]:.2f})", fontsize=8.5,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost_em(sw_learned, sw_len, rnd, refs: dict, chosen, dataset: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=200)
    _style(ax)
    base = refs["strong_only"]["cost_usd"]
    rel = lambda c: 100 * np.asarray(c) / base
    floor = refs["strong_only"]["EM"] - EM_TOLERANCE
    ax.axhline(floor, color=AXIS, linewidth=1, linestyle="--", zorder=1,
               label="selection floor: strong-only EM − 2 pt")
    for sw, col, lab in ((sw_learned, BLUE, "learned router (p̂ ≥ τ)"),
                         (sw_len, ORANGE, "length-based router")):
        s_ = sw.sort_values("cost_usd")
        ax.step(rel(s_["cost_usd"]), s_["EM"], where="post", color=col, linewidth=2,
                zorder=3, label=lab)
    ax.plot(rel(rnd["cost_usd"]), rnd["EM"], color=AQUA, linewidth=2, zorder=2,
            label="random router (expected)")
    for k, lab, off in (("strong_only", "strong-only", (-8, 6)), ("small_only", "small-only", (6, -2)),
                        ("oracle", "oracle", (6, -3))):
        ax.plot(rel(refs[k]["cost_usd"]), refs[k]["EM"], marker="o", markersize=6, color=INK,
                markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        ax.annotate(lab, (rel(refs[k]["cost_usd"]), refs[k]["EM"]), textcoords="offset points",
                    xytext=off, fontsize=7, color=INK, ha="right" if off[0] < 0 else "left")
    ax.plot(rel(chosen["cost_usd"]), chosen["EM"], marker="D", markersize=7, color=BLUE,
            markeredgecolor="white", markeredgewidth=1.5, zorder=5, linestyle="none",
            label=f"chosen τ_r = {chosen['tau']:.3f} (learned)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.5,
              frameon=False, labelcolor=INK2)
    ax.set_xlabel("cost, % of strong-only (val)", fontsize=8, color=INK2)
    ax.set_ylabel("EM (val)", fontsize=8, color=INK2)
    ax.set_title(f"Routing on {dataset} val: cost vs EM", fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    df = load_pairs(args.dataset, cfg)
    tr, va = df[df.split == "router_train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)

    X_tr, X_va = embed(tr["question"].tolist()), embed(va["question"].tolist())
    y_tr, y_va = (tr["em_s"] == 1).astype(int).to_numpy(), (va["em_s"] == 1).astype(int).to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    cv_loss = {C: float(-cross_val_score(
        LogisticRegression(C=C, max_iter=5000, random_state=seed), X_tr, y_tr,
        cv=cv, scoring="neg_log_loss").mean()) for C in C_GRID}
    C = min(cv_loss, key=cv_loss.get)
    clf = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]

    # router overhead per question: embed + predict, one question at a time
    t = []
    for q in va["question"].tolist()[:50]:
        t0 = time.perf_counter()
        clf.predict_proba(embed([q]))
        t.append((time.perf_counter() - t0) * 1000)

    auc = boot_auc(y_va, p_va, rng)
    cal = calibration(y_va, p_va)
    n_tok = np.array([len(tokenize(q)) for q in va["question"]])
    sw_l = sweep(va, p_va, "learned")
    sw_len = sweep(va, -n_tok.astype(float), "length")
    refs = {"strong_only": outcome(va, np.zeros(len(va))),
            "small_only": outcome(va, np.ones(len(va))),
            "oracle": outcome(va, (va["em_s"] == 1).to_numpy())}
    chosen = select(sw_l, refs["strong_only"]["EM"])
    chosen_len = select(sw_len, refs["strong_only"]["EM"])
    k = int(round(chosen["share_small"] * len(va)))
    draws = []
    for _ in range(N_BOOT):
        u = np.zeros(len(va))
        u[rng.choice(len(va), k, replace=False)] = 1
        draws.append(outcome(va, u))
    refs["random_same_share"] = {m: float(np.mean([d[m] for d in draws])) for m in draws[0]}
    rnd = []
    for share in np.linspace(0, 1, 21):
        kk = int(round(share * len(va)))
        ds = []
        for _ in range(200):
            u = np.zeros(len(va))
            u[rng.choice(len(va), kk, replace=False)] = 1
            ds.append(outcome(va, u))
        rnd.append({m: float(np.mean([d[m] for d in ds])) for m in ds[0]})
    rnd = pd.DataFrame(rnd)

    res = ROOT / cfg["paths"]["results"]
    figs = ROOT / cfg["paths"]["figures"]
    (res / "routers").mkdir(parents=True, exist_ok=True)
    figs.mkdir(exist_ok=True)
    with open(res / "routers" / f"router_{args.dataset}.pkl", "wb") as f:
        pickle.dump({"model": clf, "C": C, "label": "small model EM == 1",
                     "embedding_model": cfg["retrieval"]["embedding_model"],
                     "embedding_revision": cfg["retrieval"]["embedding_revision"],
                     "trained_on": tr["qid"].tolist(), "date": str(date.today())}, f)
    pd.concat([sw_l, sw_len]).to_csv(res / f"router_{args.dataset}_val_sweep.csv", index=False)
    summary = {
        "dataset": args.dataset, "test_split_read": False,
        "n_router_train": len(tr), "n_val": len(va),
        "label_positive_rate": {"router_train": float(y_tr.mean()), "val": float(y_va.mean())},
        "C_cv_logloss": cv_loss, "C": C,
        "val_AUC_CI": auc, "val_brier": float(brier_score_loss(y_va, p_va)),
        "val_calibration": cal,
        "router_overhead_ms_mean": float(np.mean(t)),
        "rule": "lowest cost with EM >= strong-only EM - 2 points (val); ties: higher EM, higher tau",
        "chosen_learned": chosen.to_dict(), "chosen_length": chosen_len.to_dict(),
        "references_val": refs,
    }
    (res / f"router_{args.dataset}_summary.json").write_text(json.dumps(summary, indent=2),
                                                              encoding="utf-8")
    plot_calibration(cal, args.dataset, auc, figs / f"router_calibration_{args.dataset}.png")
    plot_cost_em(sw_l, sw_len, rnd, refs, chosen, args.dataset,
                 figs / f"router_cost_em_val_{args.dataset}.png")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
