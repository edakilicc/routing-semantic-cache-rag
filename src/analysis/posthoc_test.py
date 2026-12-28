"""POST-HOC, reporting-only analyses on the test split (PLAN.md decision 28; planned after the
test results were seen). Locked thresholds, no API call, nothing is selected.

  python -m src.analysis.posthoc_test

(1) latency (mean, P95, difference to C0) and the router / cache-lookup overheads;
(2) cluster bootstrap with an intent cluster = original + paraphrases + near-miss edits;
(3) error decomposition against C0 (losses and gains, disjoint by serving path, overlaps);
(4) how many cache hits the freshness (version) and authorisation (group) checks blocked.

The test stream is simulated once in its locked order (seed 42); the per-item outcomes,
cache state included, are then fixed and resampled by cluster (the stream is not re-simulated
per bootstrap sample), so the intervals are conditional on the observed stream order.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluate_test import build, locked
from src.replay import N_BOOT, simulate, wilson

CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C4_strong_admission", "C5"]
CACHE = ["C2", "C3", "C4", "C4_strong_admission"]
MARK_BEGIN, MARK_END = "<!-- posthoc-28 begin -->", "<!-- posthoc-28 end -->"


def ci(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def fmt(x, d=3, s=1.0):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * s:.{d}f}"


def fci(v, d=3, s=1.0):
    if v is None or any(x is None or (isinstance(x, float) and np.isnan(x)) for x in v):
        return "–"
    return f"[{v[0] * s:.{d}f}; {v[1] * s:.{d}f}]"


def simulate_all(ds, cfg):
    S = locked(ds, cfg)
    stream, _ = build(ds, "test", cfg)
    rows = {k: pd.DataFrame(simulate(stream, S[k])) for k in CONFIGS}
    cluster = {it.id: it.orig_id for it in stream}        # edits join their original's cluster
    router_ms = {it.id: it.t_router_ms for it in stream}
    # consistency with the decision-27 run (answers, EM and cost are deterministic)
    old = pd.read_csv(ROOT / "results" / f"test_{ds}_items.csv")
    for k in CONFIGS:
        o = old[old.config == k].set_index("item")
        n = rows[k].set_index("item")
        assert (o.index == n.index).all(), k
        assert np.allclose(o.cost, n.cost) and np.allclose(o.em.fillna(-1), n.em.fillna(-1)), k
        assert (o.hit == n.hit).all() and (o.served_by == n.served_by).all(), k
    for d in rows.values():
        d["cluster"] = d.item.map(cluster)
    return S, stream, rows, router_ms


# ---------------------------------------------------------------- (1)+(2) bootstrap
def boot(rows, seed):
    d0 = rows["C0"]
    clusters = d0.cluster.unique()
    idx = {c: np.flatnonzero(d0.cluster.to_numpy() == c) for c in clusters}
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([idx[c] for c in rng.choice(clusters, len(clusters))])
               for _ in range(N_BOOT)]
    gold = d0.has_gold.to_numpy()
    lat0, em0 = d0.lat_s.to_numpy(float), d0.em.to_numpy(float)
    out = {}
    for k, d in rows.items():
        assert (d.item.to_numpy() == d0.item.to_numpy()).all()
        lat, em, cost = d.lat_s.to_numpy(float), d.em.to_numpy(float), d.cost.to_numpy(float)
        hit, fh = d.hit.to_numpy(bool), d.false_hit.to_numpy(bool)
        edit = (d.kind == "edit").to_numpy()
        m = {x: [] for x in ("mean", "p95", "dmean", "dp95", "dEM", "cost", "fh_rate", "edit_fh")}
        for t in samples:
            g = t[gold[t]]
            m["mean"].append(np.nanmean(lat[t]))
            m["p95"].append(np.nanpercentile(lat[t], 95))
            m["dmean"].append(m["mean"][-1] - np.nanmean(lat0[t]))
            m["dp95"].append(m["p95"][-1] - np.nanpercentile(lat0[t], 95))
            m["dEM"].append(em[g].mean() - em0[g].mean())
            m["cost"].append(cost[t].mean())
            nh = hit[t].sum()
            m["fh_rate"].append(fh[t].sum() / nh if nh else np.nan)
            ne = edit[t].sum()
            m["edit_fh"].append((hit[t] & edit[t]).sum() / ne if ne else np.nan)
        out[k] = {x + "_ci95": ci(v) for x, v in m.items()}
        out[k]["fh_rate_undefined_reps"] = int(np.isnan(m["fh_rate"]).sum())
        out[k]["edit_fh_undefined_reps"] = int(np.isnan(m["edit_fh"]).sum())
        g = gold
        out[k].update(mean=float(np.nanmean(lat)), p95=float(np.nanpercentile(lat, 95)),
                      dmean=float(np.nanmean(lat) - np.nanmean(lat0)),
                      dp95=float(np.nanpercentile(lat, 95) - np.nanpercentile(lat0, 95)),
                      dEM=float(em[g].mean() - em0[g].mean()), cost=float(cost.mean()),
                      n_hits=int(hit.sum()), n_fh=int(fh.sum()), n_edits=int(edit.sum()),
                      n_edit_fh=int((hit & edit).sum()), n_lat_invalid=int(np.isnan(lat).sum()))
    return out, len(clusters)


# ---------------------------------------------------------------- (3) decomposition
def path(r, config):
    if r.hit:
        if r.false_hit:
            return "false_hit"
        return "error_propagation" if r.entry_model == "small" else "strong_entry_reuse"
    if r.served_by == "small":
        return "cascade_not_escalated" if config == "C5" else "routing"
    return "strong_model"


def decompose(rows):
    d0 = rows["C0"].set_index("item")
    out, overlaps, notes = [], [], []
    for k in CONFIGS[1:]:
        d = rows[k].set_index("item")
        g = d[d.has_gold].copy()
        g["c0"] = d0.loc[g.index, "em"]
        g["path"] = [path(r, k) for r in g.itertuples()]
        loss, gain = g[g.em < g.c0], g[g.em > g.c0]
        assert not (loss.path == "strong_model").any() and not (gain.path == "strong_model").any()
        n = len(g)
        for p in ["routing", "cascade_not_escalated", "false_hit", "error_propagation",
                  "strong_entry_reuse"]:
            nl, ng = int((loss.path == p).sum()), int((gain.path == p).sum())
            if nl or ng or p in ("routing", "false_hit", "error_propagation"):
                out.append({"config": k, "class": p, "losses": nl, "gains": ng,
                            "net_points": 100 * (ng - nl) / n})
        out.append({"config": k, "class": "TOTAL", "losses": len(loss), "gains": len(gain),
                    "net_points": 100 * (g.em.mean() - g.c0.mean())})
        prop = g[(g.path == "error_propagation") & (g.em == 0)]
        fh = d[d.hit & d.false_hit]
        notes.append({"config": k, "propagated_27": len(prop),
                      "propagated_c0_right": int((prop.c0 == 1).sum()),
                      "propagated_c0_wrong": int((prop.c0 == 0).sum()),
                      "false_hits": len(fh), "false_hits_gold": int(fh.has_gold.sum()),
                      "false_hits_edit": int((fh.kind == "edit").sum())})
        assert abs(sum(r["net_points"] for r in out if r["config"] == k and r["class"] != "TOTAL")
                   - out[-1]["net_points"]) < 1e-9
        # overlaps: where do the cache entries behind the losses come from?
        for it, r in loss[loss.path.isin(["false_hit", "error_propagation", "strong_entry_reuse"])].iterrows():
            src = d.loc[r.entry_item]          # the entry's answer = src's served answer
            if not src.has_gold:
                status = "kaynak öğe altınsız (düzenleme)"
            elif src.em == 1:
                status = "kaynakta cevap doğruydu (bu öğe için yanlış)"
            elif r.entry_model == "strong":
                status = "kaynakta güçlü model yanlış (C0 kaynakta da yanlış)"
            elif d0.loc[r.entry_item, "em"] == 1:
                status = "kaynak öğe de routing kaybı (küçük yanlış, güçlü doğru)"
            else:
                status = "kaynakta küçük ve güçlü model ikisi de yanlış"
            overlaps.append({"config": k, "class": r.path, "entry_model": r.entry_model,
                             "source_status": status})
    ov = pd.DataFrame(overlaps)
    if len(ov):
        ov = ov.value_counts().rename("n").reset_index()
    return pd.DataFrame(out), ov, pd.DataFrame(notes)


# ---------------------------------------------------------------- (4) checks
def checks(rows):
    out = []
    for k in CACHE:
        d = rows[k]
        rej = d.rejected_by.fillna("").astype(str)
        row = {"config": k, "lookups": len(d), "hits": int(d.hit.sum())}
        for c in ("version", "group", "entity"):
            has = rej.str.split(",").map(lambda xs: c in xs)
            row[f"{c}_candidates_rejected"] = int(rej.str.split(",").map(lambda xs: xs.count(c)).sum())
            row[f"{c}_lookups_ended_miss"] = int((has & ~d.hit).sum())
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- driver
def main():
    cfg = load_config()
    res = ROOT / cfg["paths"]["results"]
    md = [MARK_BEGIN, "", "## Ek: POST-HOC, yalnızca raporlama (karar 28)", "",
          "Test sonuçları görüldükten sonra planlandı. Eşikler ve karar 27 tabloları değişmedi; API çağrısı yok. "
          "`python -m src.analysis.posthoc_test`: test akışı kilitli eşiklerle bir kez yeniden simüle edildi "
          "(cevap, EM, maliyet, hit karar 27 satırlarıyla birebir aynı; kontrol edildi). Yerel ek yükler (gömme, varlık, lookup, router) "
          "bu koşuda yeniden ölçüldü, bu yüzden gecikmeler karar 27 tablosundan ms düzeyinde farklı olabilir; LLM gecikmeleri loglardan.", "",
          "**Sıra bağımlılığı.** Akış bir kez kilitli sırayla (seed 42) simüle edilir; her öğenin sonucu (o andaki cache durumu dahil) sabitlenir. "
          "Bootstrap bu öğe sonuçlarını küme düzeyinde yeniden örnekler, akışı yeniden simüle etmez. Bu yüzden aralıklar gözlenen akış sırasına "
          "koşulludur: farklı sıralardan ya da başka kümelerden gelen cache kayıtlarının değişmesinden doğan belirsizliği içermez "
          "(false hit'ler bir kümenin cevabını başka kümeye taşıdığı için kümeler tam bağımsız değildir).", ""]
    all_dec, all_ov, all_chk = [], [], []
    for ds in ("hotpotqa", "musique"):
        S, stream, rows, router_ms = simulate_all(ds, cfg)
        b, n_clusters = boot(rows, cfg["seed"])
        main27 = pd.read_csv(res / f"test_{ds}_main.csv").set_index("config")
        n_gold = int(rows["C0"].has_gold.sum())
        n_groups27 = json.loads((res / f"test_{ds}_results.json").read_text(encoding="utf-8"))["meta"]["n_groups"]
        md += [f"### {ds} (test, {len(rows['C0'])} öğe, {n_gold} altınlı; genişletilmiş küme {n_clusters}, karar 27 kümesi {n_groups27})", "",
               "**(1) Gecikme** (s; %95 GA genişletilmiş küme bootstrap'i, C0 farkı aynı örneklerde eşleştirilmiş):", "",
               "| konf. | ortalama [GA] | Δ ortalama vs C0 [GA] | P95 [GA] | Δ P95 vs C0 [GA] | geçersiz (karar 18) |",
               "|---|---|---|---|---|---|"]
        for k in CONFIGS:
            r = b[k]
            md.append(f"| {k} | {fmt(r['mean'], 2)} {fci(r['mean_ci95'], 2)} | {fmt(r['dmean'], 2)} {fci(r['dmean_ci95'], 2)} | "
                      f"{fmt(r['p95'], 2)} {fci(r['p95_ci95'], 2)} | {fmt(r['dp95'], 2)} {fci(r['dp95_ci95'], 2)} | {r['n_lat_invalid']} |")
        tr = np.array(list(router_ms.values()))
        emb = np.array([it.t_embed_ms for it in stream])
        ent = np.array([it.t_entity_ms for it in stream])
        md += ["", "Ek yükler (ms, bu koşuda ölçülen; öğe başına):", "",
               f"- Router (özellik çıkarımı: bir arama + spaCy + tahmin), bir çağrı: ortalama {fmt(tr.mean(), 1)}, medyan {fmt(float(np.median(tr)), 1)}, P95 {fmt(float(np.percentile(tr, 95)), 1)}.",
               f"- Cache lookup bileşenleri: gömme ortalama {fmt(emb.mean(), 1)} (P95 {fmt(float(np.percentile(emb, 95)), 1)}); varlık çıkarımı (yalnızca varlık kontrolü açıksa) ortalama {fmt(ent.mean(), 1)}; benzerlik + kontroller aşağıda.", "",
               "| konf. | router ms/öğe (ort.) | router çağrılan öğe | gömme+varlık ms/öğe | benzerlik+kontrol ms/lookup (ort. / P95) | toplam ek yük ms/öğe |",
               "|---|---|---|---|---|---|"]
        for k in CONFIGS:
            d = rows[k]
            lk = d.lookup_ms.to_numpy(float)
            lk_s = (f"{fmt(float(np.nanmean(lk)), 3)} / {fmt(float(np.nanpercentile(lk, 95)), 3)}"
                    if not np.isnan(lk).all() else "–")
            md.append(f"| {k} | {fmt(d.router_ms.mean(), 1)} | {int((d.router_ms > 0).sum())} | "
                      f"{fmt((d.embed_ms + d.entity_ms).mean(), 1)} | {lk_s} | {fmt(d.overhead_ms.mean(), 1)} |")
        md += ["", "**(2) Küme bootstrap: genişletilmiş küme (özgün + parafraz + düzenleme) ile karar 27 aralıkları yan yana.** "
               "Karar 27: ΔEM/maliyet küme = özgün + parafraz, düzenleme ayrı küme; false hit Wilson. "
               "Genişletilmiş: false hit oranı = Σ false hit / Σ hit (oran tahmincisi), hit içermeyen örnekler tanımsız sayılıp dışarıda bırakıldı (sayısı verildi). "
               "Hiç false hit gözlenmediğinde (0/n) bootstrap aralığı yapı gereği [0; 0] olur ve bilgi vermez; o durumda Wilson aralığı esas alınmalı.", "",
               "| konf. | ΔEM | GA (k.27) | GA (genişl.) | maliyet m$/soru | GA (k.27) | GA (genişl.) | false hit | GA Wilson (k.27) | GA (genişl.) | düzenleme FH | GA Wilson (k.27) | GA (genişl.) |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in CONFIGS[1:]:
            r, o = b[k], main27.loc[k]
            p = lambda s: json.loads(s.replace("nan", "NaN")) if isinstance(s, str) else s
            fh_new = fci(r["fh_rate_ci95"]) + (f" ({r['fh_rate_undefined_reps']} tanımsız)" if r["n_hits"] and r["fh_rate_undefined_reps"] else "")
            md.append(f"| {k} | {fmt(r['dEM'])} | {fci(p(o.dEM_vs_C0_ci95))} | {fci(r['dEM_ci95'])} | "
                      f"{fmt(r['cost'], 3, 1e3)} | {fci(p(o.cost_per_q_ci95), 3, 1e3)} | {fci(r['cost_ci95'], 3, 1e3)} | "
                      + (f"{r['n_fh']}/{r['n_hits']} | {fci(p(o.false_hit_rate_ci95))} | {fh_new} | "
                         f"{r['n_edit_fh']}/{r['n_edits']} | {fci(p(o.edit_false_hit_ci95))} | {fci(r['edit_fh_ci95'])} |"
                         if k in CACHE else "– | – | – | – | – | – |"))
        dec, ov, notes = decompose(rows)
        chk = checks(rows)
        dec.insert(0, "dataset", ds)
        chk.insert(0, "dataset", ds)
        if len(ov):
            ov.insert(0, "dataset", ds)
        all_dec.append(dec), all_ov.append(ov), all_chk.append(chk)
        md += ["", f"**(3) Hata ayrıştırması** ({n_gold} altınlı öğe; kayıp = C0 doğru, konf. yanlış; kazanç = tersi). "
               "Sınıflar servis yoluna göre ayrık, her öğe tek sınıfta (çift sayım yok); net = 100 × (kazanç − kayıp) / altınlı, toplam ΔEM'e eşit (kontrol edildi).", "",
               "| konf. | sınıf | kayıp | kazanç | net puan |", "|---|---|---|---|---|"]
        for _, r in dec.iterrows():
            md.append(f"| {r.config} | {r['class']} | {r.losses} | {r.gains} | {r.net_points:+.1f} |")
        md += ["", "Karar 27 tablosundaki 'yayılan hata' sayısı (aynı niyet, küçük model kaydı, EM = 0) C0'ın da yanlış olduğu öğeleri içerir; "
               "yukarıdaki kayıp yalnızca C0'ın doğru olduğu öğelerdir. False hit'ler altınsız düzenlemelerdeyse EM etkileri ölçülemez.", "",
               "| konf. | yayılan hata (k.27) | C0 doğru (kayıp) | C0 da yanlış | false hit | altınlı öğede | düzenlemede (EM etkisi ölçülemedi) |",
               "|---|---|---|---|---|---|---|"]
        for _, r in notes.iterrows():
            md.append(f"| {r.config} | {r.propagated_27} | {r.propagated_c0_right} | {r.propagated_c0_wrong} | "
                      f"{r.false_hits} | {r.false_hits_gold} | {r.false_hits_edit} |")
        md += ["", "Örtüşmeler (cache'ten gelen kayıplarda kaydın kaynağı; bu satırlar yukarıdaki sayılara EKLENMEZ):", ""]
        if len(ov):
            md += ["| konf. | sınıf | kayıt modeli | kaynak öğe durumu | n |", "|---|---|---|---|---|"]
            for _, r in ov.sort_values(["config", "class"]).iterrows():
                md.append(f"| {r.config} | {r['class']} | {r.entry_model} | {r.source_status} | {r.n} |")
        else:
            md.append("Cache'ten gelen kayıp yok.")
        md += ["", "**(4) Güncellik (`version`) ve yetki (`group`) kontrolleri** (karşılaştırma için varlık kontrolü):", "",
               "| konf. | lookup | hit | version: reddedilen aday / isabetsiz biten lookup | group: aynı | varlık: aynı |",
               "|---|---|---|---|---|---|"]
        for _, r in chk.iterrows():
            md.append(f"| {r.config} | {r.lookups} | {r.hits} | {r.version_candidates_rejected} / {r.version_lookups_ended_miss} | "
                      f"{r.group_candidates_rejected} / {r.group_lookups_ended_miss} | {r.entity_candidates_rejected} / {r.entity_lookups_ended_miss} |")
        md.append("")
    md += ["### Yorum sınırları (karar 28)", "",
           "- **Routing kaybı** yalnızca, cache'e gitmeyen (ya da miss olan) bir öğeyi küçük model yanlış, aynı öğenin güçlü model koşusu doğru cevapladığında sayılır. "
           "Karşı-olgusal, öğe başına tek loglu koşuya dayanır (temperature 0, ama API çıktıları tam deterministik değil). "
           "Hata yayılımı ve diğer cache kayıpları router'a eklenmez; kaynak öğenin routing kaybı olup olmadığı yalnızca örtüşme tablosunda gösterilir.",
           "- C5'in küçük modelde kalan kayıpları kaskad güven skoruna aittir, router'a değil (`cascade_not_escalated`).",
           "- **Güncellik ve yetki kontrolleri testte ölçülemedi.** Kontroller açık, ama test akışında korpus değişmiyor (`frozen_data`), "
           "cache kayıtlarına destek belgesi sürümü eklenmiyor ve tüm sorular tek kullanıcı grubunda ('public'). Bu yüzden 0 yapı gereğidir; "
           "kontrollerin etkinliği hakkında bilgi vermez. Bunu ölçmek için belge güncellemesi ve çok gruplu bir akış gerekir; mevcut loglarda yok.",
           "", MARK_END]
    pd.concat(all_dec).to_csv(res / "posthoc28_decomposition.csv", index=False)
    pd.concat([o for o in all_ov if len(o)]).to_csv(res / "posthoc28_overlaps.csv", index=False) if any(len(o) for o in all_ov) else None
    pd.concat(all_chk).to_csv(res / "posthoc28_checks.csv", index=False)
    rep = res / "test_report.md"
    text = rep.read_text(encoding="utf-8")
    if MARK_BEGIN in text:
        text = text[:text.index(MARK_BEGIN)].rstrip() + "\n"
    rep.write_text(text + "\n" + "\n".join(md) + "\n", encoding="utf-8")
    print("->", rep)


if __name__ == "__main__":
    main()
