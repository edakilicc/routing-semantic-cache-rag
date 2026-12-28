"""PLAN_UCLU sections B (estimates), C (20 settings) and D (selection, locked decision).

    python -m src.analysis.uclu_run <work dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis import racax_lib as X, uclu_lib as U
from src.analysis.posthoc_p2 import load_verifier
from src.analysis.racax_replay import boots
from src.analysis.uclu_ceiling import baselines

DS = X.DATASETS


def quality(name, scope, y, p, cl):
    y, p, cl = np.asarray(y, int), np.asarray(p, float), pd.factorize(np.asarray(cl))[0]
    ix = [np.flatnonzero(cl == c) for c in range(cl.max() + 1)]
    rng, A, B = np.random.default_rng(X.SEED), [], []
    for _ in range(X.N_BOOT):
        t = np.concatenate([ix[c] for c in rng.integers(0, len(ix), len(ix))])
        if 0 < y[t].sum() < len(t):
            A.append(roc_auc_score(y[t], p[t])); B.append(np.mean((p[t] - y[t]) ** 2))
    b = np.minimum((p * 5).astype(int), 4) if p.min() >= 0 else None
    r = {"estimate": name, "dataset": scope, "n": len(y), "positives": int(y.sum()), "AUC": roc_auc_score(y, p),
         "AUC_lo": np.percentile(A, 2.5), "AUC_hi": np.percentile(A, 97.5)}
    if b is None:
        return r, []
    r |= {"Brier": np.mean((p - y) ** 2), "Brier_lo": np.percentile(B, 2.5), "Brier_hi": np.percentile(B, 97.5),
          "Brier_base_rate": y.mean() * (1 - y.mean())}
    return r, [{"estimate": name, "dataset": scope, "bin": f"{k / 5:.1f}-{(k + 1) / 5:.1f}", "n": int((b == k).sum()),
                "mean_p": p[b == k].mean(), "observed": y[b == k].mean()} for k in range(5) if (b == k).any()]


def main():
    work = Path(sys.argv[1])
    Z = {d: U.load(d, work) for d in DS}
    st = {d: Z[d]["stream"] for d in DS}
    ver = {d: load_verifier(d, "val") for d in DS}
    base = {d: baselines(st[d], Z[d]["tau_r"], ver[d][0]) for d in DS}
    P = U.Predictor(st, [p for d in DS for p in base[d][2]])
    # ---- B
    Q, cal, D = [], [], {}
    for d in DS:
        g = [i for i in st[d] if i.has_gold]
        l = [P.p_model(i, "L") for i in g]
        cl = [f"{d}{i.orig_id}" for i in g]
        c = base[d][2]
        D[d] = {"pS": ([i.small.em for i in g], [i.p_hat for i in g], cl), "pL": ([i.strong.em for i in g], l, cl),
                "pC": ([U.right(q, e, s) for q, e, s, _ in c], [P.p_cache(*x) for x in c], [f"{d}{q.orig_id}" for q, *_ in c]),
                "pL-pS (L doğru, S yanlış)": ([int(i.strong.em == 1 and i.small.em == 0) for i in g], [a - i.p_hat for a, i in zip(l, g)], cl)}
    for n in D[DS[0]]:
        for sc in (*DS, "birlesik"):
            v = D[sc][n] if sc in D else tuple(sum((list(D[d][n][k]) for d in DS), []) for k in range(3))
            r, b = quality(n, sc, *v)
            Q.append(r); cal += b
    Q = pd.DataFrame(Q)
    Q.to_csv(X.RES / "uclu_tahmin.csv", index=False)
    pd.DataFrame(cal).to_csv(X.RES / "uclu_kalibrasyon.csv", index=False)
    # ---- C
    i0 = st[DS[0]][0]
    m = P.l_model(i0.ds, {i0.fold})
    t0 = time.perf_counter()
    for _ in range(2000):
        m(U.x_l(i0))
    t_lr = (time.perf_counter() - t0) / 2000 * 1e3
    names = {f"{r}({l})": (r, l) for r in ("K1", "K2", "K3", "K0") for l in U.LAMBDAS}
    R = {d: {**base[d][0], **{n: U.simulate(st[d], U.rule_k(r, l, P, t_lr), ver[d][0]) for n, (r, l) in names.items()}} for d in DS}
    assert not any(ver[d][1]["missing_lookups"] for d in DS), "verifier verdict missing"
    c0 = {d: R[d]["C0"].cost.mean() for d in DS}
    T = {d: pd.DataFrame({n: U.metrics(r, c0[d]) for n, r in R[d].items()}).T.astype(float) for d in DS}
    # ---- D
    cand = [n for n in names if not n.startswith("K0")]
    ok = [n for n in cand if all(T[d].cost_pct_C0[n] <= 100 + 1e-9 and T[d].p95_lat_s[n] <= 1.5 * T[d].p95_lat_s["C0"]
                                 and T[d].EM[n] >= T[d].EM["C0"] - 0.02 - 1e-12 for d in DS)]
    em = {n: 100 * np.mean([T[d].EM[n] for d in DS]) for n in T[DS[0]].index}
    co = {n: np.mean([T[d].cost_pct_C0[n] for d in DS]) for n in em}
    sel = min((n for n in ok if em[n] >= max(em[k] for k in ok) - 0.3 - 1e-9), key=lambda n: co[n]) if ok else None
    J = {"selected": sel, "eligible": ok, "decision": "DUR", "mean_EM": em, "mean_cost": co, "lr_ms": t_lr}
    if sel:
        r, lam = names[sel]
        others = ["C0", "router", "B2", "B3", "B4", "B5"] + ([f"K0({lam})"] if r == "K3" else [])
        B = boots(R, sel, others, c0)
        B.to_csv(X.RES / "uclu_val_diffs.csv", index=False)
        v = B.set_index(["scope", "comparison"]).loc[("birlesik", f"{sel} - B2")]
        parts = {"acc_EM_each_vs_B2_B5": all(T[d].EM[sel] >= T[d].EM[b] - 1e-12 for d in DS for b in ("B2", "B5")),
                 "acc_ci_above_0": bool(v.EM_lo > 0), "acc_cost_each": all(T[d].cost_pct_C0[sel] <= T[d].cost_pct_C0["B2"] + 1e-12 for d in DS),
                 "cost_ci_above_-2": bool(v.EM_lo > -2), "cost_10pts_cheaper": bool(co["B2"] - co[sel] >= 10 - 1e-9),
                 "cost_EM_vs_B5_plus1": bool(em[sel] >= em["B5"] + 1 - 1e-9),
                 "beats_K0": bool(em[sel] > em[f"K0({lam})"]) if r == "K3" else None}
        acc = parts["acc_EM_each_vs_B2_B5"] and parts["acc_ci_above_0"] and parts["acc_cost_each"]
        cst = parts["cost_ci_above_-2"] and parts["cost_10pts_cheaper"] and parts["cost_EM_vs_B5_plus1"]
        dec = "DEVAM (doğruluk)" if acc else "DEVAM (maliyet)" if cst else "DUR"
        J |= {"parts": parts, "decision": "DUR" if parts["beats_K0"] is False else dec}
        # examples of skipped candidates
        ex_n = sel if r != "K2" else f"K3({lam})"
        E = []
        for d in DS:
            by = {i.id: i for i in st[d]}
            x = R[d][ex_n]
            for w in x[x.cand & ~x.hit & x.has_gold].itertuples():
                q, e = by[w.item], by[w.entry_item]
                y = U.right(q, e, w.entry_src)
                E.append({"type": "yanlis_atlanan" if y else "dogru_atlanan", "setting": ex_n, "dataset": d, "item": q.id, "question": q.text,
                          "gold": q.gold, "entry_question": e.text, "entry_model": w.entry_src, "cached_answer": e.runs[w.entry_src].answer,
                          "served_model": w.served_by, "served_answer": q.runs[w.served_by].answer, "served_correct": w.em, "p_cache": P.p_cache(
                              q, e, w.entry_src, float(q.emb @ e.emb)), "p_S": q.p_hat, "p_L": P.p_model(q, "L")})
        E = pd.DataFrame(E, columns=["type", "setting", "dataset", "item", "question", "gold", "entry_question", "entry_model", "cached_answer",
                                     "served_model", "served_answer", "served_correct", "p_cache", "p_S", "p_L"])
        J["skipped_available"] = {"setting": ex_n, **E.type.value_counts().to_dict()}
        E = pd.concat([g.sample(min(10, len(g)), random_state=X.SEED) for _, g in E.groupby("type")]) if len(E) else E
        E.to_csv(X.RES / "uclu_ornekler.csv", index=False)
    out = pd.concat([T[d].assign(dataset=d, selected=T[d].index == sel).rename_axis("system").reset_index() for d in DS])
    out.to_csv(X.RES / "uclu_val_table.csv", index=False)
    (X.RES / "uclu_decision.json").write_text(json.dumps(J, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
    pd.set_option("display.width", 260)
    f = lambda v: f"{v:.3f}"
    print(Q.to_string(float_format=f)); print(pd.DataFrame(cal).to_string(float_format=f))
    print(out[["dataset", "system", "EM", "F1", "cost_pct_C0", "mean_lat_s", "p95_lat_s", "hit_rate", "share_S", "share_L", "wrong_hits", "harm_hits",
               "help_hits", "edit_false_hits", "skipped", "skipped_harm", "skipped_help", "decision_ms"]].to_string(float_format=f))
    if sel:
        print(B.round(2).to_string())
    print(json.dumps(J, indent=1, ensure_ascii=False, default=lambda o: o.item()))


if __name__ == "__main__":
    main()
