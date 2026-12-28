"""Every number quoted in the paper text (Phase 2), read from results/ files.

  python -m src.analysis.paper_numbers_p2            # writes paper/numbers.tex and paper/tab_raca.tex
  python -m src.analysis.paper_numbers_p2 --check    # also lists \\rv{...} keys used in main.tex but missing

paper/numbers.tex defines one value per key; the text uses \\rv{key} (an unknown key prints ??key in bold).
The only new computation is the paired cluster-bootstrap CI of the difference in propagated errors
C4 - C3 (same router, test stream), written to results/p2_paper_prop_diff.json (post-hoc, reporting only).

Key scheme: <ds>.<pair>.<config>.<metric>, ds in {hp, mu}, pair in {20b, qw}; configs C0, small, oracle,
C1R1..C1R3, C2, C3R1.., C4R1.., C4sR1.. (strong-only admission), C5, randR1.. .
"""
from __future__ import annotations

import json
import math
import re
import sys

import numpy as np
import pandas as pd

from src.config import ROOT

RES = ROOT / "results"
DS = {"hp": "hotpotqa", "mu": "musique"}
PAIRS = {"20b": "20b", "qw": "qwen4"}
DS_INV = {v: k for k, v in DS.items()}
ROUTERS = ("R1", "R2", "R3")
SEED, N_BOOT = 42, 2000

V: dict[str, str] = {}


def put(key, val):
    assert key not in V, key
    V[key] = val


def neg(s: str) -> str:
    return s.replace("-", "$-$") if s.startswith("-") else s


def f3(x):
    return neg(f"{x:.3f}")


def f1(x):
    return neg(f"{x:.1f}")


def pts(x):                                       # EM difference in points, signed
    s = f"{100 * x:+.1f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def ci_pts(c):
    return f"[{neg(f'{100 * c[0]:.1f}')}, {neg(f'{100 * c[1]:.1f}')}]"


def ci_pct(c, d=1):
    return f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]\\%"


def ci3(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


def config_keys(R):
    m = {"C0": "C0", "small_only": "small", "oracle": "oracle", "C2": "C2", "C5": "C5"}
    for r in ROUTERS:
        m[f"C1_{r}"] = f"C1{r}"
        m[f"C3_{r}"] = f"C3{r}"
        m[f"C4_{r}"] = f"C4{r}"
        m[f"C4_strong_admission_{r}"] = f"C4s{r}"
    return m


def main_results():
    for d, ds in DS.items():
        for p, pair in PAIRS.items():
            J = json.loads((RES / f"p2_test_{ds}_{pair}_results.json").read_text(encoding="utf-8"))
            R, M = J["results"], J["meta"]
            pre = f"{d}.{p}"
            if p == "20b":                         # stream description (identical for both pairs)
                put(f"{d}.n", f"{M['n_stream']:,}")
                put(f"{d}.ngold", f"{M['n_gold']:,}")
                put(f"{d}.ngroups", f"{M['n_groups']:,}")
                for k, v in M["by_kind"].items():
                    put(f"{d}.n{k}", f"{v:,}")
            c0 = R["C0"]
            for src, key in config_keys(R).items():
                x = R[src]
                k = f"{pre}.{key}"
                put(f"{k}.em", f3(x["EM"]))
                put(f"{k}.emci", ci3(x["EM_ci95"]))
                put(f"{k}.dem", pts(x["dEM_vs_C0"]))
                put(f"{k}.demci", ci_pts(x["dEM_vs_C0_ci95"]))
                put(f"{k}.cost", f3(1e3 * x["cost_per_q"]))
                put(f"{k}.costpct", pct(x["cost_per_q"] / c0["cost_per_q"]))
                put(f"{k}.p95", f1(x["p95_lat_s"]))
                put(f"{k}.p95ci", f"[{f1(x['p95_lat_s_ci95'][0])}, {f1(x['p95_lat_s_ci95'][1])}]")
                put(f"{k}.mean", f1(x["mean_lat_s"]))
                put(f"{k}.share", pct(x["share_small"]))
                put(f"{k}.hit", pct(x["hit_rate"], 1))
                put(f"{k}.hits", str(int(x["n_hits"])))
                put(f"{k}.fh", str(int(x["n_false_hits"])))
                put(f"{k}.efh", str(int(x["edit_false_hits"])))
                put(f"{k}.nedit", str(int(x["n_edits"])))
                put(f"{k}.efhci", ci_pct(x["edit_false_hit_ci95"]))
                put(f"{k}.prop", str(int(x["propagated_errors"])))
                put(f"{k}.propci", ci_pct(x["propagated_rate_ci95"]))
                put(f"{k}.bypass", str(int(x["n_bypass"])))
                put(f"{k}.ovh", f"{x['mean_overhead_ms']:.0f}")
                s = x["setting"]
                for t in ("tau_r", "tau_c", "tau_adm", "tau_casc"):
                    v = s.get(t)
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        continue
                    put(f"{k}.{t.replace('_', '')}", "$\\infty$" if v == float("inf") else f"{v:.2f}")
                if s.get("entity_check") is not None:
                    put(f"{k}.ent", "on" if s["entity_check"] else "off")
            for r in ROUTERS:
                x = R["random_same_share_as_C1"][r]
                k = f"{pre}.rand{r}"
                put(f"{k}.em", f3(x["EM"]))
                put(f"{k}.emci", ci3(x["EM_ci95"]))
                put(f"{k}.dem", pts(x["dEM_vs_C0"]))
                put(f"{k}.cost", f3(1e3 * x["cost_per_q"]))
                for sp in ("val", "test"):
                    a = M["router_AUC"][sp][r]
                    put(f"{pre}.{r}.auc{sp}", f3(a["AUC"]))
                    put(f"{pre}.{r}.auc{sp}ci", ci3(a["AUC_ci95"]))
            for sp in ("val", "test"):
                put(f"{pre}.posrate{sp}", pct(M["router_AUC"][sp]["positive_rate"]))
            put(f"{pre}.smallerr", str(M["small_llm_error_items"]))
            put(f"{pre}.strongerr", str(M["strong_llm_error_items"]))
            # tau_adm curve (test): admit-all end (tau_adm = tau_r) and tau_adm = infinity, C4 cache threshold
            c = pd.read_csv(RES / f"p2_test_{ds}_{pair}_tau_adm_curve.csv")
            c = c[(c.split == "test") & (c.policy == "raca")]
            for r in ROUTERS:
                cr = c[c.router == r].sort_values("tau_adm")
                put(f"{pre}.curve{r}.lo", str(int(cr.propagated_errors.iloc[0])))
                put(f"{pre}.curve{r}.lotau", f"{cr.tau_adm.iloc[0]:.2f}")
                put(f"{pre}.curve{r}.lohit", pct(cr.hit_rate.iloc[0], 1))
                put(f"{pre}.curve{r}.loem", f3(cr.EM.iloc[0]))
                put(f"{pre}.curve{r}.inf", str(int(cr.propagated_errors.iloc[-1])))
                put(f"{pre}.curve{r}.max", str(int(cr.propagated_errors.max())))
                # price of lower propagation: hit rate, cost (% of C0) and EM at both ends of the curve
                for end, row in (("lo", cr.iloc[0]), ("inf", cr.iloc[-1])):
                    put(f"{pre}.curve{r}.{end}costpct", pct(row.cost_per_q / c0["cost_per_q"]))
                    put(f"{pre}.curve{r}.{end}hitpct", pct(row.hit_rate, 1))
                    put(f"{pre}.curve{r}.{end}emv", f3(row.EM))
                    put(f"{pre}.curve{r}.{end}fh", str(int(row.n_false_hits)))
                # share of cache hits that propagate an error: at tau_adm = tau_r, at the locked tau_adm,
                # and its range over all finite grid points plus the locked point (taken from the locked
                # test result when the locked tau_adm is not a grid point)
                lk = R[f"C4_{r}"]
                lk_tau = float(lk["setting"]["tau_adm"])
                fin = cr[np.isfinite(cr.tau_adm)]
                on_grid = fin[np.isclose(fin.tau_adm, lk_tau)]
                if len(on_grid):
                    assert int(on_grid.propagated_errors.iloc[0]) == int(lk["propagated_errors"])
                    assert int(on_grid.n_hits.iloc[0]) == int(lk["n_hits"])
                pts_ = [(int(a), int(b)) for a, b in zip(fin.propagated_errors, fin.n_hits)]
                if not len(on_grid):
                    pts_.append((int(lk["propagated_errors"]), int(lk["n_hits"])))
                rates = [a / b for a, b in pts_ if b]
                if fin.n_hits.iloc[0]:
                    put(f"{pre}.curve{r}.ratelo", pct(fin.propagated_errors.iloc[0] / fin.n_hits.iloc[0]))
                if lk["n_hits"]:
                    put(f"{pre}.curve{r}.ratelock", pct(lk["propagated_errors"] / lk["n_hits"]))
                if rates:
                    put(f"{pre}.curve{r}.raterange", f"{100 * min(rates):.0f}--{100 * max(rates):.0f}\\%")


def posthoc_ph():
    for d, ds in DS.items():
        for p, pair in PAIRS.items():
            ph = pd.read_csv(RES / f"p2_test_{ds}_{pair}_posthoc.csv")
            t = ph[(ph.split == "test") & ph.analysis.str.startswith("PH1")]
            for _, x in t.iterrows():
                key = (x.key.replace("_tc0.90", "").replace("_noent", ".noent").replace("_ent", ".ent")
                       .replace("_adm=tau_r", ".admtaur").replace("_adm=inf", ".adminf").replace("_", ""))
                k = f"{d}.{p}.ph1.{key}"
                put(f"{k}.em", f3(x.EM))
                put(f"{k}.dem", pts(x.dEM_vs_C0))
                put(f"{k}.demci", ci_pts(json.loads(x.dEM_vs_C0_ci95.replace("nan", "NaN"))))
                put(f"{k}.hit", pct(x.hit_rate, 1))
                put(f"{k}.efh", str(int(x.edit_false_hits)))
                put(f"{k}.nedit", str(int(x.n_edits)))
                put(f"{k}.prop", str(int(x.propagated_errors)))
                put(f"{k}.cost", f3(1e3 * x.cost_per_q))
                put(f"{k}.p95", f1(x.p95_lat_s))
                if x.n_hits:
                    put(f"{k}.rate", pct(x.propagated_errors / x.n_hits, 1))
            for sp in ("val", "test"):
                t2 = ph[(ph.split == sp) & ph.analysis.str.startswith("PH2")]
                for _, x in t2.iterrows():
                    k = f"{d}.{p}.ph2.{sp}.L{x.key.split('=')[1]}"
                    name = x.config + (f"-{x.router}" if isinstance(x.router, str) and x.router else "")
                    put(f"{k}.conf", name.replace("small_only", "small only"))
                    put(f"{k}.em", f3(x.EM))
                    put(f"{k}.cost", f3(1e3 * x.cost_per_q))
                    put(f"{k}.p95", f1(x.p95_lat_s))
                    if sp == "test":
                        put(f"{k}.dem", pts(x.dEM_vs_C0))
                if sp == "val" and len(t2):
                    put(f"{d}.{p}.ph2.c0valp95", f1(t2.c0_val_p95_s.iloc[0]))


def posthoc_cde():
    for d, ds in DS.items():
        for p, pair in PAIRS.items():
            cal = pd.read_csv(RES / f"p2_posthoc_{ds}_{pair}_calibration.csv")
            for _, x in cal.iterrows():
                s = x.score.replace("C5_cascade", "C5")
                k = f"{d}.{p}.cal.{x.split}.{s}"
                put(f"{k}.ece", f3(x.ECE))
                put(f"{k}.ececi", ci3(json.loads(x.ECE_ci95)))
                put(f"{k}.gap", pts(x.mean_p_minus_rate))
            for part, fn in (("ord", "cache_checks"), ("ver", "cache_checks_verifier")):
                c = pd.read_csv(RES / f"p2_posthoc_{ds}_{pair}_{fn}.csv")
                c = c[c.split == "test"]
                for _, x in c.iterrows():
                    tag = "base" if x.analysis.startswith("baseline") else part
                    st = x.setting.replace("locked ", "lk").replace("tc0.90 ", "tc90").replace("_", "")
                    k = f"{d}.{p}.{part}.{st}.{tag}"
                    put(f"{k}.efh", str(int(x.edit_false_hits)))
                    put(f"{k}.fh", str(int(x.n_false_hits)))
                    put(f"{k}.hit", pct(x.hit_rate, 1))
                    put(f"{k}.em", f3(x.EM))
                    put(f"{k}.prop", str(int(x.propagated_errors)))
                    put(f"{k}.cost", f3(1e3 * x.cost_per_q))
            m = json.loads((RES / f"p2_posthoc_{ds}_{pair}_meta_e.json").read_text(encoding="utf-8"))
            for sp in ("val", "test"):
                v = m[f"verifier_{sp}"]
                put(f"{d}.{p}.ver.{sp}.n", f"{v['n_verdicts']:,}")
                put(f"{d}.{p}.ver.{sp}.same", f"{v['said_same']:,}")
                put(f"{d}.{p}.ver.{sp}.err", str(v["errors"]))


def recall():
    for d, ds in DS.items():
        r = pd.read_csv(RES / f"retrieval_recall_{ds}_p2.csv")
        r = r[r.subset == "all"]
        for _, x in r.iterrows():
            put(f"{d}.rec.{x['mode']}", f"{x['recall@3']:.2f}")
            put(f"{d}.rec.{x['mode']}.ci", f"[{x.ci95_low:.2f}, {x.ci95_high:.2f}]")
        put(f"{d}.rec.n", str(int(r.n_questions.iloc[0])))


def prop_diff():
    """POST-HOC (reporting only): paired cluster bootstrap of propagated errors, C4 - C3, test stream."""
    out = {}
    for d, ds in DS.items():
        for p, pair in PAIRS.items():
            it = pd.read_csv(RES / f"p2_test_{ds}_{pair}_items.csv", low_memory=False)

            def prop(key):
                x = it[it.config_key == key].set_index("item")
                return ((x.hit == True) & (x.false_hit != True) & (x.entry_model == "small")  # noqa: E712
                        & (x.has_gold == True) & (x.em == 0)).astype(int), x.group  # noqa: E712
            for r in ROUTERS:
                a, grp = prop(f"C4_{r}")
                b, _ = prop(f"C3_{r}")
                b = b.reindex(a.index)
                diff = (a - b).to_numpy()
                g = grp.to_numpy()
                groups = np.unique(g)
                idx = {x: np.flatnonzero(g == x) for x in groups}
                rng = np.random.default_rng(SEED)
                bs = [diff[np.concatenate([idx[x] for x in rng.choice(groups, len(groups))])].sum()
                      for _ in range(N_BOOT)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                res = {"C4": int(a.sum()), "C3": int(b.sum()), "diff": int(diff.sum()),
                       "diff_ci95": [float(lo), float(hi)], "n_items": int(len(diff)), "n_groups": int(len(groups))}
                out[f"{ds}_{pair}_{r}"] = res
                k = f"{d}.{p}.pdiff{r}"
                put(f"{k}", neg(f"{res['diff']:+d}"))
                put(f"{k}.ci", f"[{neg(f'{lo:+.0f}')}, {neg(f'{hi:+.0f}')}]")
    (RES / "p2_paper_prop_diff.json").write_text(json.dumps(
        {"label": "POST-HOC (reporting only): paired cluster bootstrap over question groups, "
                  f"{N_BOOT} resamples, seed {SEED}; propagated errors = hits on a matching small-model "
                  "entry with EM 0 (src.replay.summarise); difference = C4 - C3 on the test stream",
         "results": out}, indent=2), encoding="utf-8")


def ph1_boot():
    """POST-HOC: paired cluster bootstrap C4 (tau_adm = tau_r) - C3 at tau_c = 0.90, 20b pair
    (results/p2_posthoc_ph1_bypass_boot.json, src.analysis.ph1_bypass_boot)."""
    B = json.loads((RES / "p2_posthoc_ph1_bypass_boot.json").read_text(encoding="utf-8"))["results"]
    for key, x in B.items():
        ds, r, tag = key.split("_")
        k = f"{'hp' if ds == 'hotpotqa' else 'mu'}.20b.ph1boot.{r}.{tag}"
        put(f"{k}.dprop", neg(f"{x['diff_prop']:+d}"))
        lo, hi = x["diff_prop_ci95"]
        put(f"{k}.dpropci", f"[{neg(f'{lo:+.0f}')}, {neg(f'{hi:+.0f}')}]")
        put(f"{k}.dshare", pts(x["diff_share"]))
        put(f"{k}.dshareci", ci_pts(x["diff_share_ci95"]))
    put("ph1boot.nshareexcl", str(sum(x["share_ci_excludes_0"] for x in B.values())))
    put("ph1boot.npropexcl", str(sum(x["count_ci_excludes_0"] for x in B.values())))
    put("ph1boot.n", str(len(B)))


def lookup_bench():
    """Synthetic lookup benchmark (results/p2_lookup_benchmark.json, src.analysis.lookup_benchmark)."""
    B = json.loads((RES / "p2_lookup_benchmark.json").read_text(encoding="utf-8"))["results"]
    m = {n: B[n]["median_ms"] for n in ("1000", "10000", "100000")}
    for n, k in (("1000", "n3"), ("10000", "n4"), ("100000", "n5")):
        put(f"lookup.{k}", f"{m[n]:.2f}" if m[n] < 10 else f"{m[n]:.1f}")
    put("lookup.g34", f"{m['10000'] / m['1000']:.0f}")
    put("lookup.g45", f"{m['100000'] / m['10000']:.0f}")
    put("lookup.sortfactor", f"{10 * math.log(1e5) / math.log(1e4):.1f}")   # N log N, 1e4 -> 1e5


VRC = {"C0": "C0", "router_only": "router", "cache_verifier_no_router": "cachever",
       "strong_only": "strong", "raca": "raca", "admit_all": "admit"}


def vrc():
    """POST-HOC verified routed cache (results/p2_posthoc_vrc_*, src.analysis.verified_routed_cache)."""
    sel = json.loads((RES / "p2_posthoc_vrc_selection.json").read_text(encoding="utf-8"))["selected"]
    for sp in ("val", "test"):
        t = pd.read_csv(RES / f"p2_posthoc_vrc_{sp}.csv")
        for _, x in t.iterrows():
            d, p = DS_INV[x.dataset], ("20b" if x.pair == "20b" else "qw")
            k = f"{d}.{p}.vrc{'' if sp == 'test' else 'val'}.{VRC[x.system]}"
            put(f"{k}.em", f3(x.EM))
            put(f"{k}.costpct", pct(x.cost_pct_C0 / 100))
            put(f"{k}.p95", f1(x.p95_lat_s))
            put(f"{k}.mean", f1(x.mean_lat_s))
            put(f"{k}.hit", pct(x.hit_rate, 1))
            put(f"{k}.prop", str(int(x.propagated_errors)))
            put(f"{k}.efh", str(int(x.edit_false_hits)))
            put(f"{k}.nedit", str(int(x.n_edits)))
            put(f"{k}.efhpct", pct(x.edit_false_hits / x.n_edits))
    for key, v in sel.items():
        ds, pair = key.split("_")
        put(f"{DS_INV[ds]}.{'20b' if pair == '20b' else 'qw'}.vrc.sel", "none" if v is None else VRC[v])
    D = pd.read_csv(RES / "p2_posthoc_vrc_test_diffs.csv")
    for _, x in D.iterrows():
        d, p = DS_INV[x.dataset], ("20b" if x.pair == "20b" else "qw")
        other = VRC[x.comparison.split(" - ")[1]]
        k = f"{d}.{p}.vrc.d{other}"
        put(f"{k}.em", f"{neg(f'{x.EM_pts_diff:+.1f}')}")
        put(f"{k}.emci", ci_pts([v / 100 for v in json.loads(x.EM_pts_ci95)]))
        put(f"{k}.cost", f"{neg(f'{x.cost_pct_C0_pts_diff:+.1f}')}")
        put(f"{k}.costci", ci_pts([v / 100 for v in json.loads(x.cost_pct_C0_pts_ci95)]))
        put(f"{k}.costabs", f"{abs(x.cost_pct_C0_pts_diff):.1f}")
        put(f"{k}.p95", f"{neg(f'{x.p95_lat_s_diff:+.1f}')}")
        put(f"{k}.p95ci", "[" + ", ".join(neg(f"{v:.1f}") for v in json.loads(x.p95_lat_s_ci95)) + "]")


def vrc_table():
    rows = [("C0", "Strong only (C0)"), ("router", "Router only (C1)"),
            ("cachever", "Cache + verifier"), ("strong", "Router + strong-only adm."),
            ("raca", r"Router + RACA ($\tau_r$)"), ("admit", "Router + admit all")]
    L = [r"\begin{table}[t]",
         r"\caption{Post-hoc: verified routed cache on the test streams (seen before this analysis was defined), "
         r"gpt-oss-120b + gpt-oss-20b. Router R1 at its locked $\tau_r$; all cache rows use $\tau_c = 0.90$, "
         r"the entity check off and the gpt-oss-20b verifier. Strong-only admission is RACA with $\tau_{adm} = \infty$; the RACA row uses $\tau_{adm} = \tau_r$; Cache + verifier has no router. Cost in \% of C0 and P95 in s, verifier included. Router and embedding times are those recorded in the main test run, verifier times come from the logged verifier calls, and cache lookup times are re-measured. "
         r"Prop.\ = propagated errors; Edit FH = edits answered from the cache. EM differences between admit-all and RACA "
         r"are descriptive (no interval computed). $^\dagger$Selected on validation; "
         r"on HotpotQA no rule met the validation EM tolerance.}",
         r"\label{tab:vrc}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Data & Configuration & EM & Cost & P95 & Prop. & Edit FH \\", r"\midrule"]
    for j, (d, dn) in enumerate((("hp", "HotpotQA"), ("mu", "MuSiQue"))):
        if j:
            L.append(r"\addlinespace")
        sel = V[f"{d}.20b.vrc.sel"]
        for i, (c, name) in enumerate(rows):
            k = f"{d}.20b.vrc.{c}"
            mark = r"$^\dagger$" if c == sel else ""
            fh = "--" if c in ("C0", "router") else f"{V[k + '.efh']}/{V[k + '.nedit']}"
            pr = "--" if c in ("C0", "router", "cachever") else V[k + ".prop"]
            L.append((dn if i == 0 else "") + f" & {name}{mark} & {V[k + '.em']} & {V[k + '.costpct']} & "
                     f"{V[k + '.p95']} & {pr} & {fh} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper" / "tab_vrc.tex").write_text("\n".join(L), encoding="utf-8")


HARM = ("wrongS", "wrongL", "harmS", "harmL", "help", "anyway", "net")


def signed(n):
    return "0" if n == 0 else f"{n:+d}".replace("-", "$-$")


def harm():
    """POST-HOC effect of reused wrong answers (results/p2_posthoc_harm_counts.csv, src.analysis.reuse_harm)."""
    t = pd.read_csv(RES / "p2_posthoc_harm_counts.csv")
    for _, x in t.iterrows():
        assert abs(x.net / x.n_gold - (x.EM - x.EM_cache_free)) < 1e-9, x.config
        if x.part == "b":                              # admit-all end of the Qwen4 MuSiQue curve
            put(f"harm.curve.{x.config[-2:]}.anyway", str(int(x.anyway)))
            continue
        k = f"harm.{DS_INV[x.dataset]}.{'20b' if x.pair == '20b' else 'qw'}.{x.config}"
        for c in HARM:
            put(f"{k}.{c}", signed(int(x[c])) if c == "net" else str(int(x[c])))
        put(f"{k}.wrongSfh", str(int(x.wrongS_fh)))
        put(f"{k}.harmSfh", str(int(x.harmS_fh)))
    both = t[(t.part == "a") & (t.pair == "20b") & (t.config == "C3R1")]
    assert len(both) == 2
    put("harm.20b.C3R1.both.harm", str(int(both.harmS.sum())))
    put("harm.20b.C3R1.both.prop", str(int(both.wrongS.sum())))


def harm_table():
    rows = [("20b.C2", "Cache only (C2)"), ("20b.C3R1", "20b, admit all"), ("20b.C4R1", r"20b, RACA ($\tau_r$)"),
            ("20b.C4sR1", "20b, strong-only adm."), ("qw.C3R1", "Qwen4, admit all"),
            ("qw.C4sR1", "Qwen4, strong-only adm.")]
    body, notes = [], []
    for j, (d, dn) in enumerate((("hp", "HotpotQA"), ("mu", "MuSiQue"))):
        if j:
            body.append(r"\addlinespace")
        body.append(r"\multicolumn{7}{@{}l}{\emph{" + dn + r"}} \\")
        for c, name in rows:
            k = f"harm.{d}.{c}"
            fh = (int(V[k + ".wrongSfh"]), int(V[k + ".harmSfh"]))
            if fh[0]:
                notes.append(f"{fh[0]} wrong, {fh[1]} harmful ({name}, {dn})")
            mark = r"$^\dagger$" if fh[0] else ""
            body.append(f"\\quad {name}{mark} & " + " & ".join(
                V[f"{k}.{m}"] for m in ("wrongS", "wrongL", "harmS", "harmL", "help", "net")) + r" \\")
    note = (r" $^\dagger$Small-model answers served by false hits are not propagated errors; they are left out of "
            r"Wrong S and Harm S but count in Net: " + "; ".join(notes) + ".") if notes else ""
    L = [r"\begin{table}[t]",
         r"\caption{Post-hoc: effect of reused wrong answers on the test streams at $\tau_c = 0.90$, entity check and "
         r"verifier off, router R1 at its locked $\tau_r$; items with a gold answer only. Wrong S / Wrong L = wrong "
         r"answers served from the cache that the small / strong model produced (Wrong S = propagated errors; Wrong L includes false hits). "
         r"Harm S / Harm L = those for which the same system without the cache would have been correct. Helped = "
         r"hits with a correct cached answer where the system without the cache would have been wrong. "
         r"Net = Helped $-$ Harm S $-$ Harm L." + note + "}",
         r"\label{tab:harm}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & Wrong & Wrong & Harm & Harm & & \\",
         r"Configuration & S & L & S & L & Helped & Net \\", r"\midrule"]
    L += body + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper" / "tab_harm.tex").write_text("\n".join(L), encoding="utf-8")


def examples():
    """Similarities of the false-hit examples quoted in the error analysis."""
    ex = {"ex.stop": ("hotpotqa", "20b", "5a7f8d755542992097ad2f9d__edit1", "test"),
          "ex.name": ("hotpotqa", "20b", "5a7a99db55429941d65f26ea__edit1", "test"),
          "ex.before": ("hotpotqa", "20b", "5a817d8c55429903bc27b974__edit1", "test"),
          "ex.largest": ("musique", "20b", "3hop1__131820_59747_48534__edit1", "test")}
    for key, (ds, pair, item, _) in ex.items():
        it = pd.read_csv(RES / f"p2_test_{ds}_{pair}_items.csv", low_memory=False)
        x = it[(it.item == item) & (it.config_key == "C2")]
        assert len(x) == 1 and bool(x.hit.iloc[0]), item
        put(f"{key}.sim", f"{x.sim.iloc[0]:.3f}")
    # earlier (pre-Phase-2) validation run: the 'second' -> 'third' edit
    it = pd.read_csv(RES / "replay_musique_val_items.csv", low_memory=False)
    x = it[(it.item == "4hop1__726391_153080_33952_34109__edit1") & (it.hit == True)]  # noqa: E712
    put("ex.third.sim", f"{x.sim.iloc[0]:.3f}")


def setup_data():
    """Experimental-setup numbers: data, derived items, labels, routers, pilot, spend."""
    chk = json.loads((RES / "p2_data_checks_derived.json").read_text(encoding="utf-8"))
    trn = json.loads((RES / "p2_train_checks.json").read_text(encoding="utf-8"))
    lab = json.loads((RES / "p2_cache_eval_labels.json").read_text(encoding="utf-8"))
    for d, ds in DS.items():
        c = chk[ds]
        put(f"{d}.corpus", f"{c['corpus_paragraphs']:,}")
        put(f"{d}.nval", f"{c['splits']['val']:,}")
        put(f"{d}.ntest", f"{c['splits']['test']:,}")
        put(f"{d}.nderived", f"{c['derived_items']:,}")
        put(f"{d}.ntrain", f"{trn[ds]['train_questions']:,}")
        put(f"{d}.trainoverlap", str(trn[ds]["qid_overlap_heldout_or_logged"]))
        f = lab["files"][f"{ds}_p2"]["by_type_split"]
        put(f"{d}.valpara", f"{f['paraphrase/val']:,}")
        put(f"{d}.valedit", f"{f['near_miss_edit/val']:,}")
        fl = lab["final_labels"]
        for kind in ("paraphrase", "edit"):
            tot = sum(v for k, v in fl.items() if k.startswith(f"{ds}_p2/{kind}/"))
            kept = sum(v for k, v in fl.items() if k.startswith(f"{ds}_p2/{kind}/") and not k.endswith("REJECT"))
            put(f"{d}.lab.{kind}.total", f"{tot:,}")
            put(f"{d}.lab.{kind}.kept", f"{kept:,}")
        for p, pair in PAIRS.items():
            name = f"p2_router_{ds}_summary.json" if p == "20b" else f"p2_router_{ds}_qwen4_summary.json"
            r = json.loads((RES / name).read_text(encoding="utf-8"))
            put(f"{d}.{p}.trainpos", pct(r["train_pos_rate"]))
            put(f"{d}.{p}.R3k", str(r["routers"]["R3"]["k"]))
            v = json.loads((RES / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["meta"]
            if p == "20b":
                put(f"{d}.valn", f"{v['n_stream']:,}")
    pil = json.loads((RES / "p2_e1_pilot_report.json").read_text(encoding="utf-8"))
    put("pilot.ncand", str(len(pil["selection"]["gates"]) + len(pil["excluded_incomplete"])))
    put("pilot.npass", str(sum(g["passed"] for g in pil["selection"]["gates"].values())))
    put("pilot.n", str(pil["per_dataset"]["hotpotqa"]["qwen4"]["n_jobs"]))
    # Phase 2 API spend, from the spend ledger over logs/p2_*.jsonl (src.budget), saved to results/
    from src.budget import ledger
    led = ledger()
    (RES / "p2_spend_summary.json").write_text(json.dumps(
        {"source": "src.budget.ledger() over logs/p2_*.jsonl", "cap_usd": led["cap_usd"],
         "spent_usd": led["spent_usd"], "billed_usd": led["billed_usd"]}, indent=2), encoding="utf-8")
    put("spend.total", f"{led['spent_usd']:.2f}")
    put("spend.cap", f"{led['cap_usd']:.0f}")


def raca_table():
    rows = [("C3", "Admit all (C3)"), ("C4s", "Strong-only admission"), ("C4", "RACA (C4)")]
    L = [r"\begin{table}[t]",
         r"\caption{Admission policies on the test stream at the locked settings (router R1). "
         r"Each policy has its own validation-selected thresholds. Prop.\ = propagated errors. "
         r"EM differences between policies are descriptive (no interval computed).}",
         r"\label{tab:raca}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Pair / data & Policy & $\tau_c$ & $\tau_{adm}$ & Hit & Prop. & EM \\", r"\midrule"]
    first = True
    for p, pn in (("20b", "20b"), ("qw", "Qwen4")):
        for d, dn in (("hp", "HotpotQA"), ("mu", "MuSiQue")):
            if not first:
                L.append(r"\addlinespace")
            first = False
            for i, (c, name) in enumerate(rows):
                k = f"{d}.{p}.{c}R1"
                L.append((f"{pn} / {dn}" if i == 0 else "") + f" & {name} & {V[k + '.tauc']} & {V[k + '.tauadm'] if c == 'C4' else '--'} & {V[k + '.hit']} & "
                         f"{V[k + '.prop']} & {V[k + '.em']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper" / "tab_raca.tex").write_text("\n".join(L), encoding="utf-8")


XP_SYS = {"C0": "C0", "LC": "cachever", "M": "old", "M + cache": "oldc", "H": "fast", "H + cache": "fastc"}


def explore():
    """EXPLORATORY, validation only (defined after the test results were seen; nothing tested):
    RACA-X (results/racax_*), faster Qwen4 (results/hizli_*), three-way choice (results/uclu_*)."""
    def em_pts(v):                                 # value already in EM points
        return neg(f"{v:+.1f}")

    def ci_raw(lo, hi):
        return f"[{neg(f'{lo:.1f}')}, {neg(f'{hi:.1f}')}]"

    def diffs(df, prefix, cmp_map):
        for _, x in df.iterrows():
            if x.comparison not in cmp_map:
                continue
            sc = {"hotpotqa": "hp", "musique": "mu", "birlesik": "pool"}[x.scope]
            k = f"{prefix}.{sc}.d{cmp_map[x.comparison]}"
            put(f"{k}.em", em_pts(x.EM))
            put(f"{k}.emci", ci_raw(x.EM_lo, x.EM_hi))
            put(f"{k}.cost", em_pts(x.cost))
            put(f"{k}.costci", ci_raw(x.cost_lo, x.cost_hi))
            if not pd.isna(x.wrong_rate):
                put(f"{k}.wr", em_pts(x.wrong_rate))
                put(f"{k}.wrci", ci_raw(x.wrong_rate_lo, x.wrong_rate_hi))

    def row(t, system, ds):
        r = t[(t.system == system) & (t.dataset == ds)]
        assert len(r) == 1, (system, ds)
        return r.iloc[0]

    # the three replays share the validation stream: their C0 and cache + verifier rows must agree
    # with each other and with the post-hoc (f) validation table
    hz = pd.read_csv(RES / "hizli_val_table.csv")
    rx = pd.read_csv(RES / "racax_val_table.csv")
    tw = pd.read_csv(RES / "uclu_val_table.csv")
    tv = pd.read_csv(RES / "uclu_tavan.csv")
    vv = pd.read_csv(RES / "p2_posthoc_vrc_val.csv")
    for ds in DS.values():
        ref = vv[(vv.dataset == ds) & (vv.pair == "20b")].set_index("system")
        for t, c0, lc in ((hz, "C0", "LC"), (rx, "B0", "B2"), (tw, "C0", "B2"), (tv, "C0", "B2")):
            for s, r in ((c0, "C0"), (lc, "cache_verifier_no_router")):
                a, b = row(t, s, ds), ref.loc[r]
                assert abs(a.EM - b.EM) < 1e-9 and abs(a.cost_pct_C0 - b.cost_pct_C0) < 1e-6, (s, ds)

    # --- faster Qwen4 (PLAN_HIZLI.md) ---
    for ds, d in DS_INV.items():
        for s, key in XP_SYS.items():
            x = row(hz, s, ds)
            k = f"xp.fast.{d}.{key}"
            put(f"{k}.em", f3(x.EM))
            put(f"{k}.costpct", pct(x.cost_pct_C0 / 100))
            put(f"{k}.p95", f1(x.p95_lat_s))
            put(f"{k}.mean", f1(x.mean_lat_s))
        for key in ("fastc", "cachever"):
            s = {v: k_ for k_, v in XP_SYS.items()}[key]
            x = row(hz, s, ds)
            put(f"xp.fast.{d}.{key}.wr", pct(x.wrong_rate, 1))
    diffs(pd.read_csv(RES / "hizli_val_diffs.csv"), "xp.fast",
          {"H + cache - LC": "cachever", "H + cache - H": "fast", "H + cache - M": "old",
           "H + cache - C0": "C0", "H + cache - M + cache": "oldc"})
    a = pd.read_csv(RES / "hizli_a.csv")
    for ds, d in DS_INV.items():
        m = a[(a.dataset == ds) & (a.model == "M")].iloc[0]
        put(f"xp.fast.{d}.reasshare", pct(m.reas_mean / m.out_mean))
        put(f"xp.fast.{d}.r2", f"{m.r2:.2f}")
        put(f"xp.fast.{d}.slope", f"{m.slope_s_per_100tok:.1f}")
    c3 = pd.read_csv(RES / "hizli_c3.csv")
    for ds, d in DS_INV.items():
        for s in ("M", "low", "off"):
            x = c3[(c3.dataset == ds) & (c3.setting == s)].iloc[0]
            put(f"xp.fast.{d}.c2.{s}.p95", f1(x.p95_lat_s))
            put(f"xp.fast.{d}.c2.{s}.em", f"{x.EM:.0f}")
        put(f"xp.fast.{d}.c2.limit", f1(c3[c3.dataset == ds].p95_limit.dropna().iloc[0]))
    put("xp.fast.c2n", str(int(c3.n.iloc[0])))
    ch = json.loads((RES / "hizli_choice.json").read_text(encoding="utf-8"))
    pr = ch["endpoint"]["pricing"]
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    old = cfg["e1_candidates"]["qwen/qwen4-35b-a3b"]["prices"]
    r_in, r_out = 1e6 * float(pr["prompt"]) / old["input"], 1e6 * float(pr["completion"]) / old["output"]
    assert abs(r_in - r_out) < 1e-9, (r_in, r_out)
    put("xp.fast.priceratio", f"{r_in:.0f}")
    put("xp.fast.nprov", str(len(ch["mean_llm_s"])))
    from src.analysis.hizli_run import cost_of
    usd = 0.0
    for f in sorted((ROOT / "logs").glob("hizli_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "cost_usd" in r:
                usd += cost_of(r)
    put("xp.fast.usd", f"{usd:.2f}")

    # --- RACA-X (PLAN_RACAX.md) ---
    sig = pd.read_csv(RES / "racax_signals.csv")
    for _, x in sig.iterrows():
        k = f"xp.rx.{DS_INV[x.dataset]}.{x.signal.replace('_', '')}"
        put(f"{k}.auc", f3(x.val_auc))
        put(f"{k}.aucci", ci3([x.val_lo, x.val_hi]))
    dec = json.loads((RES / "racax_decision.json").read_text(encoding="utf-8"))
    assert dec["selected"] == "X4(0.6)"
    for ds, d in DS_INV.items():
        for s, key in (("X4(0.6)", "sel"), ("B2", "cachever"), ("B3", "strong")):
            x = row(rx, s, ds)
            k = f"xp.rx.{d}.{key}"
            put(f"{k}.em", f3(x.EM))
            put(f"{k}.costpct", pct(x.cost_pct_C0 / 100))
            put(f"{k}.p95", f1(x.p95_lat_s))
            put(f"{k}.wr", pct(x.wrong_rate, 1))
    diffs(pd.read_csv(RES / "racax_val_diffs.csv"), "xp.rx", {"X4(0.6) - B2": "cachever", "X4(0.6) - B3": "strong"})
    put("xp.rx.nset", str(16))

    # --- three-way choice (PLAN_UCLU.md) ---
    dec = json.loads((RES / "uclu_decision.json").read_text(encoding="utf-8"))
    assert dec["selected"] == "K1(0.0)"
    for ds, d in DS_INV.items():
        for s, key, t in (("K1(0.0)", "sel", tw), ("T2", "T2", tv), ("T3", "T3", tv), ("B5", "admit", tv)):
            x = row(t, s, ds)
            k = f"xp.tw.{d}.{key}"
            put(f"{k}.em", f3(x.EM))
            put(f"{k}.costpct", pct(x.cost_pct_C0 / 100))
            put(f"{k}.p95", f1(x.p95_lat_s))
    diffs(pd.read_csv(RES / "uclu_val_diffs.csv"), "xp.tw", {"K1(0.0) - B2": "cachever"})
    me = dec["mean_EM"]
    best = max((k for k in me if k[:2] in ("K1", "K2", "K3")), key=lambda k: me[k])
    put("xp.tw.bestem", f"{me[best]:.1f}")
    put("xp.tw.cacheverem", f"{me['B2']:.1f}")
    put("xp.tw.nset", str(sum(k[:2] in ("K1", "K2", "K3") for k in me)))
    ce = json.loads((RES / "uclu_tavan.json").read_text(encoding="utf-8"))
    put("xp.tw.T3vsB2.em", em_pts(ce["T3_vs_B2_EM_pts_and_cost_saving"][0]))
    put("xp.tw.T3vsB2.cost", f"{ce['T3_vs_B2_EM_pts_and_cost_saving'][1]:.1f}")
    put("xp.tw.T2vsB5.em", em_pts(ce["T2_vs_B5"][0]))
    put("xp.tw.T2vsB5.cost", f"{ce['T2_vs_B5'][1]:.1f}")
    est = pd.read_csv(RES / "uclu_tahmin.csv")
    for _, x in est.iterrows():
        e = "need" if x.estimate.startswith("pL-pS") else x.estimate
        sc = {"hotpotqa": "hp", "musique": "mu", "birlesik": "pool"}[x.dataset]
        put(f"xp.tw.{e}.{sc}.auc", f"{x.AUC:.2f}")
        put(f"xp.tw.{e}.{sc}.aucci", f"[{x.AUC_lo:.2f}, {x.AUC_hi:.2f}]")
        if e == "need":
            put(f"xp.tw.need.{sc}.pos", str(int(x.positives)))


def explore_table():
    rows = [("Validation references", None),
            ("Strong only (C0)", "xp.fast.{d}.C0"),
            ("Cache + verifier, no router", "xp.fast.{d}.cachever"),
            ("Post-answer admission (RACA-X)", None),
            (r"Selected setting$^{a}$", "xp.rx.{d}.sel"),
            ("Three-way choice", None),
            (r"Selected setting$^{b}$", "xp.tw.{d}.sel"),
            (r"Oracle ceiling (not deployable)$^{c}$", "xp.tw.{d}.T3"),
            ("Qwen4-35B-A3B without a router", None),
            ("Original endpoint, reasoning low", "xp.fast.{d}.old"),
            ("Original endpoint + cache + verifier", "xp.fast.{d}.oldc"),
            (r"Faster endpoint, reasoning off$^{d}$", "xp.fast.{d}.fast"),
            (r"Faster endpoint + cache + verifier$^{d}$", "xp.fast.{d}.fastc")]
    L = [r"\begin{table*}[t]",
         r"\caption{Exploratory, validation-only results of Section~\ref{sec:explore} (not evaluated on test). "
         r"Cost in \% of C0 on the same stream; P95 in s.}",
         r"\label{tab:explore}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\setbox0=\hbox{\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{HotpotQA} & \multicolumn{3}{c}{MuSiQue} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Configuration & EM & Cost & P95 & EM & Cost & P95 \\", r"\midrule"]
    first = True
    for name, key in rows:
        if key is None:
            if not first:
                L.append(r"\addlinespace")
            first = False
            L.append(r"\multicolumn{7}{@{}l}{\emph{" + name + r"}} \\")
            continue
        cells = []
        for d in ("hp", "mu"):
            k = key.format(d=d)
            cells += [V[k + ".em"], V[k + ".costpct"], V[k + ".p95"]]
        L.append(r"\quad " + name + " & " + " & ".join(cells) + r" \\")
    notes = [
        r"The analyses were defined after the test results had been seen; their settings were chosen and evaluated "
        r"on the same validation streams. Every row with a cache uses $\tau_c = 0.90$, the entity check off and the "
        r"gpt-oss-20b verifier. A miss is answered by gpt-oss-120b in the reference row, by the model R1 chooses in "
        r"RACA-X, by the three-way rule in the three-way rows, and by Qwen4-35B-A3B in the Qwen4 rows.",
        r"$^{a}$Stores an answer after checking it against a second model's logged answer or a learned correctness "
        r"score. The second model's cost is included, its time is not (it runs after the answer is returned).",
        r"$^{b}$Chooses among the cache, gpt-oss-20b and gpt-oss-120b with three learned correctness estimates.",
        r"$^{c}$Uses the gold answers to pick, for each item, the cheapest correct option; it shows the headroom, "
        r"not a method.",
        r"$^{d}$Different provider (list price \rv{xp.fast.priceratio}$\times$ the original endpoint) and reasoning "
        r"disabled, chosen on part of the same validation questions; its model calls were made on 28 Dec 2026, "
        r"those of the other rows on 16--17 Dec 2026."]
    L += [r"\bottomrule", r"\end{tabular}}\leavevmode\copy0", r"\par\smallskip",     # notes as wide as the table
          r"\begin{minipage}{\wd0}\footnotesize\raggedright",
          "\n".join(n + r"\par" for n in notes),
          r"\end{minipage}", r"\end{table*}", ""]
    (ROOT / "paper" / "tab_explore.tex").write_text("\n".join(L), encoding="utf-8")


def write():
    L = ["% generated by python -m src.analysis.paper_numbers_p2 -- do not edit by hand",
         r"\makeatletter",
         r"\newcommand{\rv}[1]{\ifcsname pv@#1\endcsname\csname pv@#1\endcsname\else\textbf{??#1}\fi}"]
    for k in sorted(V):
        L.append(r"\expandafter\def\csname pv@" + k + r"\endcsname{" + V[k] + "}")
    L.append(r"\makeatother")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    main_results()
    posthoc_ph()
    posthoc_cde()
    recall()
    prop_diff()
    ph1_boot()
    lookup_bench()
    vrc()
    harm()
    examples()
    setup_data()
    explore()
    write()
    raca_table()
    vrc_table()
    harm_table()
    explore_table()
    print(f"-> paper/numbers.tex ({len(V)} values), paper/tab_raca.tex, results/p2_paper_prop_diff.json")
    if "--check" in sys.argv:
        tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        used = set(re.findall(r"\\rv\{([^}]*)\}", tex))
        missing = sorted(used - set(V))
        print(f"keys used {len(used)}, missing {len(missing)}")
        for m in missing:
            print("  MISSING", m)
        sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
