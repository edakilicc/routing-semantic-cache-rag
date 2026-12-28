"""Verification report before the test split is opened (val only, no API call).

  python -m src.analysis.verification_report        # -> results/verification.md

Every number is computed here from data/, logs/ and config.yaml. Test records are read only
for process health (jobs, errors, rejections, unanswered); no test score is read. The cache
table replays the val streams with the LOCKED thresholds (config.yaml `thresholds`).
"""
from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from datetime import date

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data import load_dataset
from src.logging_utils import read_jsonl
from src.metrics import normalize_answer
from src.replay import (Setting, load_items, prepare, simulate, stream_order, summarise,
                        wilson)

DATASETS = ("hotpotqa", "musique")
SPLITS = ("router_train", "val", "test")


def fmt_ci(ci):
    return "–" if ci is None or ci[0] is None or np.isnan(ci[0]) else \
        f"[{100 * ci[0]:.0f}; {100 * ci[1]:.0f}]%"


def table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- 1. data split
def data_section(cfg) -> str:
    md = ["## 1. Veri ayrımı ve sızıntı kontrolü", ""]
    rows, checks = [], []
    from src.retrieval import embed
    for ds in DATASETS:
        qs = load_dataset(ds)[0]
        by = {s: {q.qid for q in qs if q.split == s} for s in SPLITS}
        split_of = {q.qid: q.split for q in qs}
        items = list(read_jsonl(ROOT / "data" / ds / "cache_eval.jsonl"))
        cnt = Counter((i["type"], i["split"]) for i in items)
        rows.append({"veri seti": ds, **{s: len(by[s]) for s in SPLITS},
                     "parafraz val/test": f"{cnt[('paraphrase', 'val')]} / {cnt[('paraphrase', 'test')]}",
                     "düzenleme val/test": f"{cnt[('near_miss_edit', 'val')]} / {cnt[('near_miss_edit', 'test')]}",
                     "doğal çift val/test": f"{cnt[('near_miss_pair', 'val')]} / {cnt[('near_miss_pair', 'test')]}"})
        overlap = sum(len(by[a] & by[b]) for a in SPLITS for b in SPLITS if a < b)
        bad_split = sum(i["split"] != split_of[i["orig_id"]] for i in items)
        bad_pair = sum(i["type"] == "near_miss_pair" and split_of[i["partner_qid"]] != i["split"]
                       for i in items)
        router = pickle.load(open(ROOT / cfg["routing"][ds]["router"], "rb"))
        trained = set(router["trained_on"])
        r_leak = len(trained - by["router_train"])
        # identical (normalised) texts across splits, questions + cache items
        texts = [(normalize_answer(q.question), q.split) for q in qs] + \
                [(normalize_answer(i["question"]), i["split"]) for i in items]
        where = defaultdict(set)
        for t, s in texts:
            where[t].add(s)
        dup = sum(len(v) > 1 for v in where.values())
        # embedding near-duplicates across splits (question texts + cache items)
        T = [q.question for q in qs] + [i["question"] for i in items]
        S = [q.split for q in qs] + [i["split"] for i in items]
        E = embed(T)
        sims = E @ E.T
        S_ = np.array(S)
        cross = S_[:, None] != S_[None, :]
        iu = np.triu_indices(len(T), 1)
        cs = sims[iu][cross[iu]]
        checks.append({"veri seti": ds, "bölümler arası ortak qid": overlap,
                       "bölümü özgününden farklı cache öğesi": bad_split,
                       "partner'ı başka bölümde doğal çift": bad_pair,
                       "router eğitiminde router_train dışı soru": r_leak,
                       "router eğitim soruları": len(trained),
                       "bölümler arası aynı (normalize) metin": dup,
                       "bölümler arası kosinüs ≥ 0,95 çift": int((cs >= 0.95).sum()),
                       "bölümler arası en yüksek kosinüs": f"{cs.max():.3f}"})
    md += [table(rows, list(rows[0])), "",
           "Parafraz ve düzenlemeler özgün sorularının bölümündedir; doğal çiftlerin iki sorusu "
           "da aynı bölümdedir (aşağıdaki kontrol).", "",
           table(checks, list(checks[0])), ""]
    md += ["Diğer güvenceler (kod ile): `src.routing`/`src.routing_v2` log okurken test "
           "kayıtlarını atlar; router yalnızca router_train ile eğitildi (`trained_on`), "
           "cascade güven modeli router_train 20b koşularıyla; `src.replay` yalnızca val "
           "kayıtlarını tutar ve `--split test` için `--unlock-test` ister; tüm eşikler val "
           "replay'inden (`results/replay_<ad>_val_selected.json`, `meta.test_read = false`). "
           "Bölümler arası benzer metin cache sızıntısı değildir: her akışın cache'i boş başlar "
           "ve yalnızca kendi bölümünün sorularını görür.", ""]
    return "\n".join(md)


# ---------------------------------------------------------------- 2. run counts
LOGS = [("main", "main_{ds}.jsonl"), ("cache_eval", "cache_eval_{ds}.jsonl"),
        ("step_routing", "step_routing_{ds}.jsonl"),
        ("step_routing (P1 yeniden koşu)", "step_routing_{ds}_p1fix.jsonl")]
PRE_FIX_COMMITS = {"a17e694"}  # P1 run before the P1_FINAL_NOW fix (6e0f67f): not analysed


def runs_section(cfg) -> str:
    md = ["## 2. Koşu sayıları ve süreç sağlığı (skor okunmadan)", "",
          "Anahtar başına son kayıt (qid × model). Red = sağlayıcının reddettiği çağrı / tüm "
          "LLM çağrıları; llm_error = API hatasıyla biten iş; cevapsız = boş cevap.", ""]
    rows = []
    for ds in DATASETS:
        for name, pat in LOGS:
            path = ROOT / "logs" / pat.format(ds=ds)
            if not path.exists():
                continue
            latest = {}
            for r in read_jsonl(path):
                latest[(r["qid"], r["model"])] = r
            g = defaultdict(list)
            for r in latest.values():
                g[(r["model"].split("/")[-1], r["split"])].append(r)
            for (m, sp), rs in sorted(g.items()):
                commits = {(r.get("git") or {}).get("commit", "?")[:7] for r in rs}
                if m == "schedule:P1" and commits <= PRE_FIX_COMMITS:
                    m = "schedule:P1 (düzeltme öncesi, analizde yok)"
                calls = sum(r["n_llm_calls"] for r in rs)
                rej = sum(r["n_rejected_calls"] for r in rs)
                err = sum(str(r.get("error") or "").startswith("llm_error") for r in rs)
                rows.append({"veri seti": ds, "log": name, "model": m, "bölüm": sp,
                             "iş": len(rs), "llm_error": f"{err} ({100 * err / len(rs):.1f}%)",
                             "red": f"{rej}/{calls} ({100 * rej / max(calls, 1):.1f}%)",
                             "cevapsız": sum(not (r.get("answer") or "").strip() for r in rs),
                             "maliyet $": f"{sum(r['cost_usd'] for r in rs):.4f}"})
    md += [table(rows, list(rows[0])), ""]
    return "\n".join(md)


# ---------------------------------------------------------------- 3. configs
def config_section(cfg) -> str:
    t = cfg["thresholds"]
    f = lambda v: "–" if v is None else ("∞" if v == float("inf") else f"{v:.4f}".rstrip("0").rstrip("."))
    md = ["## 3. Konfigürasyonlar ve kilitli eşikler (val, karar 24–25)", ""]
    rows = []
    defs = {"C0": "Her soru güçlü modele (gpt-oss-120b); cache yok.",
            "C1": "Router v2: p̂ ≥ τ_r ise küçük model (gpt-oss-20b), değilse güçlü; cache yok.",
            "C2": "Cache (`cache_all`); miss → güçlü model; hit: kosinüs ≥ τ_c (+ varlık kontrolü).",
            "C3": "Router + cache, naif: miss → router; her model cevabı cache'e girer.",
            "C4": "Router + cache + RACA: küçük cevap yalnızca p̂ ≥ τ_adm ise girer; küçük kaydın hit'i, p̂(q) < τ_r ise atlanır; güçlü cevap yakın küçük kaydın yerine geçer.",
            "C4-strong-only": "C4, τ_adm = ∞ (yalnızca güçlü model cevapları cache'e girer).",
            "C5": "Cascading: önce 20b; güven skoru < τ_casc ya da boş cevap ise 120b de koşar; cache yok."}
    key = {"C4-strong-only": "C4_strong_admission"}
    for ds in DATASETS:
        for c, d in defs.items():
            th = t[ds].get(key.get(c, c), {}) if c != "C0" else {}
            parts = [f"{n}={f(th.get(k))}" for n, k in (("τ_r", "tau_r"), ("τ_c", "tau_c"),
                     ("τ_adm", "tau_adm"), ("τ_casc", "tau_casc")) if th.get(k) is not None]
            if th.get("entity_check") is not None:
                parts.append(f"varlık={'açık' if th['entity_check'] else 'kapalı'}")
            rows.append({"veri seti": ds, "konf.": c, "tanım": d,
                         "kilitli eşikler": ", ".join(parts) or "–"})
    md += [table(rows, ["veri seti", "konf.", "tanım", "kilitli eşikler"]), "",
           f"Durum: HotpotQA `{t['hotpotqa']['status']}`, MuSiQue `{t['musique']['status']}`.", ""]
    return "\n".join(md)


# ---------------------------------------------------------------- 4. cache table
def setting(c: dict, config: str) -> Setting:
    g = lambda k: float("nan") if c.get(k) is None else float(c[k])
    return Setting(config, g("tau_r"), g("tau_c"), c.get("entity_check"), g("tau_adm"),
                   g("tau_casc"))


def cache_stats(stream, rows) -> dict:
    d = pd.DataFrame(rows)
    gold = d[d.has_gold]
    hits = d[d.hit]
    gh = hits[hits.has_gold]
    small_served = d[(d.served_by == "small")]
    refused = small_served[small_served.admission == "refused"]
    rg = refused[refused.has_gold]
    byp = d[d.bypass]
    em_small = {it.id: it.small.em for it in stream}
    byp_correct = 0
    for _, r in byp[byp.has_gold].iterrows():
        it = next(i for i in stream if i.id == r["item"])
        byp_correct += it.score(r.get("bypassed_answer") or "")[0] == 1
    s = summarise(rows)
    return {
        "lookup": int(d.lookup_ms.notna().sum()), "hit": int(d.hit.sum()),
        "hit oranı": f"{100 * d.hit.mean():.1f}%",
        "doğru hit": f"{int((gh.em == 1).sum())}/{len(gh)}",
        "yanlış cevaplı hit (altın)": int((gh.em == 0).sum()),
        "false hit (GA)": f"{int(hits.false_hit.sum())}/{len(hits)} {fmt_ci(wilson(int(hits.false_hit.sum()), len(hits)))}",
        "düzenleme false hit (GA)": f"{s['edit_false_hits']}/{s['n_edits']} {fmt_ci(wilson(s['edit_false_hits'], s['n_edits']))}",
        "hata yayılımı": s["propagated_errors"],
        "RACA kabul reddi (doğru olan)": (f"{len(refused)} ({int((rg.em == 1).sum())}/{len(rg)} altınlı doğru)"
                                         if len(refused) else "0"),
        "RACA atlama (atlanan kayıt doğruydu)": (f"{len(byp)} ({byp_correct}/{int(byp.has_gold.sum())})"
                                                 if len(byp) else "0"),
        "EM": f"{s['EM']:.3f}", "maliyet m$/soru": f"{1000 * s['cost_per_q']:.3f}",
        "P95 s": f"{s['p95_lat_s']:.2f}",
        "lookup ms (ort.)": f"{np.nanmean(d.lookup_ms):.3f}",
        "toplam yük ms (ort.)": f"{d.overhead_ms.mean():.1f}"}


def cache_section(cfg, streams) -> str:
    md = ["## 4. Cache tablosu (val akışı, kilitli eşikler)", "",
          "lookup = cache'e bakılan öğe; doğru hit = altın cevaplı öğede servis edilen cevabın EM=1 "
          "olduğu hit; false hit = hit kaydının niyet grubu sorununkinden farklı (Wilson %95 GA); "
          "RACA kabul reddi = küçük modelin cevabı τ_adm altında kaldığı için cache'e alınmadı "
          "(parantezde: altın cevaplı olanlardan kaçı aslında doğruydu); RACA atlama = küçük "
          "modelin kaydı hit oldu ama soru zor (p̂ < τ_r) olduğu için kullanılmadı (parantezde: "
          "atlanan kayıt soru için doğru muydu). Yük = gömme + varlık + lookup + router (ölçülen).", ""]
    rows = []
    for ds in DATASETS:
        stream = streams[ds]
        th = cfg["thresholds"][ds]
        rows.append({"veri seti": ds, "konf.": "C0",
                     **{k: "–" for k in ("lookup", "hit")},
                     "EM": f"{summarise(simulate(stream, Setting('C0')))['EM']:.3f}"})
        for c, k in (("C2", "C2"), ("C3", "C3"), ("C4", "C4"), ("C4-strong-only", "C4_strong_admission")):
            st = setting(th[k], "C4" if k.startswith("C4") else c)
            rows.append({"veri seti": ds, "konf.": c, **cache_stats(stream, simulate(stream, st))})
    cols = [c for c in rows[1]]
    md += [table(rows, ["veri seti", "konf."] + [c for c in cols if c not in ("veri seti", "konf.")]), ""]
    return "\n".join(md)


# ---------------------------------------------------------------- 5. propagation
def propagation_section(cfg, streams) -> str:
    J = json.load(open(ROOT / "results" / "replay_musique_val_selected.json", encoding="utf-8"))["selected"]
    md = ["## 5. Hata yayılımı: tanım ve '23 → 0' sonucu", "",
          "**Tanım (`src/replay.py`, `summarise`):** val akışında, altın cevabı olan bir öğe cache'ten "
          "servis edildiğinde, (i) hit kaydı sorunun kendi niyet grubundan (özgün soru ve "
          "parafrazları; false hit değil), (ii) kaydı küçük model (gpt-oss-20b) üretmiş ve (iii) "
          "servis edilen cevap bu öğe için yanlışsa (EM = 0), bir **yayılan hata** sayılır. "
          "Güçlü modelin yanlış kaydının tekrarı ayrı sayılır (`strong_entry_reuse`), false hit'ler "
          "ayrı sayılır. Sayım C0'ın da yanlış olduğu öğeleri içerir (EM kaybı ayrıştırması "
          "ayrıca: `decomposition_vs_C0`).", ""]
    rows = []
    stream = streams["musique"]
    for label, key in (("C3, karar 24 ilk kuralı", "C3__rule_v1"), ("C4, karar 24 ilk kuralı", "C4__rule_v1"),
                       ("C3, kilitli (karar 25 + ek)", "C3"), ("C4, kilitli (karar 25 + ek)", "C4")):
        c = J[key]
        rows_ = simulate(stream, setting(c, "C4" if key.startswith("C4") else "C3"))
        s = summarise(rows_)
        rows.append({"ayar": label, "τ_r": f"{c['tau_r']:.4f}", "τ_c": c["tau_c"],
                     "varlık": "açık" if c["entity_check"] else "kapalı",
                     "τ_adm": "–" if c["tau_adm"] is None else ("∞" if c["tau_adm"] == float("inf") else f"{c['tau_adm']:.4f}"),
                     "yayılan hata (yeniden hesap)": s["propagated_errors"],
                     "yayılan hata (json)": int(c["propagated_errors"]),
                     "küçük model payı": f"{100 * s['share_small']:.1f}%",
                     "EM": f"{s['EM']:.3f}"})
    md += [table(rows, list(rows[0])), "",
           "**'23 → 0' nereden geliyor:** MuSiQue val'de karar 24'ün ilk kuralıyla seçilen C3'te "
           "23 yayılan hata, C4'te 0. C4'teki 0'ın nedeni seçilen τ_adm = ∞ (küçük model cevabı "
           "hiç cache'e girmiyor); yani bu karşılaştırma RACA'nın kabul kuralının en uç ayarını "
           "gösterir. Kilitli eşiklerde (karar 25 + ek, τ_c 0,97, varlık açık) hit oranı %6'ya "
           "düştüğü için C3 ve C4'te yayılan hata 4'tür; '23 → 0' kilitli eşiklerin sonucu değildir.", "",
           "**Komutlar:**", "", "```",
           "python -m src.replay musique                    # grid + seçim; json: selected.C3__rule_v1 / C4__rule_v1",
           "python -m src.analysis.verification_report       # bu tablo (aynı ayarlarla yeniden simülasyon)",
           "```", ""]
    return "\n".join(md)


def main():
    cfg = load_config()
    streams = {}
    for ds in DATASETS:
        s = stream_order(load_items(ds, "val", cfg), cfg["seed"])
        prepare(s, ds, cfg)
        streams[ds] = s
    parts = [f"# Doğrulama raporu (test açılmadan önce; yalnızca val, API yok)", "",
             f"Üretildi: {date.today()} · `python -m src.analysis.verification_report` · "
             f"git: {__import__('src.run_agent', fromlist=['git_state']).git_state()['commit']}. "
             "Tüm sayılar data/, logs/ ve config.yaml'dan hesaplandı; test kayıtlarından yalnızca "
             "süreç sağlığı okundu, test skoru okunmadı.", "",
             data_section(cfg), runs_section(cfg), config_section(cfg),
             cache_section(cfg, streams), propagation_section(cfg, streams)]
    out = ROOT / "results" / "verification.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
