"""Main results table for the paper (Phase 2, test split, locked settings).

  python -m src.analysis.paper_tables_p2

Reads results/p2_test_<ds>_<pair>_main.csv only (no new numbers) and writes paper/tab_main.tex
and paper/tab_f1.tex (EM and F1 of the same rows, appendix).
Rows: C0 once (it does not depend on the pair), then per pair small only, C1/C3/C4 with router R1,
C5, the random router at C1's share and the oracle (not deployable). Also prints the values used
in the Qwen4 sentence of the Results section.
"""
from __future__ import annotations

import pandas as pd

from src.config import ROOT

DS = ("hotpotqa", "musique")
PAIRS = {"20b": "gpt-oss-20b", "qwen4": "Qwen4-35B-A3B"}
ROWS = [("small_only", "", "Small only"), ("C1", "R1", "C1 routing (R1)"), ("C3", "R1", "C3 routing + cache (R1)"),
        ("C4", "R1", "C4 RACA (R1)"), ("C5", "R1", "C5 cascade"),
        ("random_same_share_as_C1", "R1", "Random router (C1 share)"), ("oracle", "", "Oracle (not deployable)")]


def load(ds, pair):
    d = pd.read_csv(ROOT / "results" / f"p2_test_{ds}_{pair}_main.csv")
    d["router"] = d.router.fillna("")
    return d


def row(d, conf, router):
    name = f"{conf}_{router}" if conf in ("C1", "C2", "C3", "C4") and router else conf
    r = d[(d.config == name) & (d.router == router)]
    assert len(r) == 1, (conf, router, len(r))
    return r.iloc[0]


def _share(x):
    """Share of questions sent to the small model; never round 99.6% up to 100%."""
    if x == 1.0:
        return "100\\%"
    return "$>$99\\%" if x > 0.99 else f"{100 * x:.0f}\\%"


def cells(r, c0, conf):
    cache = conf in ("C2", "C3", "C4")
    return [f"{r.EM:.3f}", f"{100 * r.cost_per_q / c0.cost_per_q:.0f}\\%", f"{r.p95_lat_s:.1f}",
            _share(r.share_small),
            f"{100 * r.hit_rate:.1f}\\%" if cache else "--",
            f"{int(r.propagated_errors)}" if cache else "--"]


def f1_table(D, c0):
    rnd = pd.read_csv(ROOT / "results" / "p2_test_random_f1.csv")     # src.analysis.random_f1
    for (ds, p), d in D.items():                    # the main CSV has no F1 for the random router
        x = rnd[(rnd.dataset == ds) & (rnd.pair == p)].iloc[0]
        i = d.index[(d.config == "random_same_share_as_C1") & (d.router == "R1")]
        assert len(i) == 1 and abs(d.loc[i[0], "EM"] - x.EM) < 1e-12
        d.loc[i, "F1"] = x.F1
    two = lambda rs: " & ".join(f"{r.EM:.3f} & {r.F1:.3f}" for r in rs)
    L = [r"\begin{table}[!t]",
         r"\caption{EM and F1 on the test split for all rows of Table~\ref{tab:main} (locked settings).}",
         r"\label{tab:f1}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{HotpotQA} & \multicolumn{2}{c}{MuSiQue} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Configuration & EM & F1 & EM & F1 \\", r"\midrule",
         "C0 strong only (gpt-oss-120b) & " + two([c0[ds] for ds in DS]) + r" \\"]
    for p, name in PAIRS.items():
        L += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Small model: " + name + r"}} \\"]
        L += [f"{label} & " + two([row(D[ds, p], conf, rt) for ds in DS]) + r" \\" for conf, rt, label in ROWS]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    assert "nan" not in "".join(L)
    out = ROOT / "paper" / "tab_f1.tex"
    out.write_text("\n".join(L), encoding="utf-8")
    print("->", out)


def main():
    D = {(ds, p): load(ds, p) for ds in DS for p in PAIRS}
    c0 = {ds: row(D[ds, "20b"], "C0", "") for ds in DS}
    for ds in DS:                                   # C0 is the same run in both pairs
        q = row(D[ds, "qwen4"], "C0", "")
        assert abs(q.EM - c0[ds].EM) < 1e-12 and abs(q.cost_per_q - c0[ds].cost_per_q) < 1e-15
    L = [r"\begin{table*}[t]",
         r"\caption{Test split at the locked settings (two model pairs; strong model gpt-oss-120b). "
         r"Cost is relative to C0 (strong only); P95 is the 95th-percentile end-to-end latency; "
         r"Small = share of questions answered by the small model; Prop.\ = propagated errors "
         r"(wrong small-model answers served from the cache). 95\% cluster-bootstrap CIs in the text.}",
         r"\label{tab:main}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{@{}l" + "cccccc" * 2 + "@{}}", r"\toprule",
         r" & \multicolumn{6}{c}{HotpotQA ($n{=}" + str(int(c0['hotpotqa'].n_items)) + r"$)} & "
         r"\multicolumn{6}{c}{MuSiQue ($n{=}" + str(int(c0['musique'].n_items)) + r"$)} \\",
         r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
         "Configuration" + " & EM & Cost & P95 (s) & Small & Hits & Prop." * 2 + r" \\", r"\midrule"]
    L.append("C0 strong only (gpt-oss-120b) & " + " & ".join(
        sum([cells(c0[ds], c0[ds], "C0") for ds in DS], [])) + r" \\")
    for p, name in PAIRS.items():
        L += [r"\midrule", r"\multicolumn{13}{@{}l}{\emph{Small model: " + name + r"}} \\"]
        for conf, rt, label in ROWS:
            L.append(label + " & " + " & ".join(
                sum([cells(row(D[ds, p], conf, rt), c0[ds], conf) for ds in DS], [])) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out = ROOT / "paper" / "tab_main.tex"
    out.write_text("\n".join(L), encoding="utf-8")
    print("->", out)
    f1_table(D, c0)
    # values for the Qwen4 sentence
    for ds in DS:
        d = D[ds, "qwen4"]
        s, c1 = row(d, "small_only", ""), row(d, "C1", "R1")
        sh = [row(d, "C1", r).share_small for r in ("R1", "R2", "R3")]
        print(f"{ds}: C0 EM {c0[ds].EM:.3f} P95 {c0[ds].p95_lat_s:.1f}s | Qwen4-only EM {s.EM:.3f} "
              f"cost {100 * s.cost_per_q / c0[ds].cost_per_q:.0f}% P95 {s.p95_lat_s:.1f}s | "
              f"C1 small share min over R1-R3 {100 * min(sh):.1f}% | C1·R1 EM {c1.EM:.3f}")


if __name__ == "__main__":
    main()
