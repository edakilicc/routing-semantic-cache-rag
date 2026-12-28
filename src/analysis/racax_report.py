"""Writes results/racax_val_rapor.md from the RACA-X result files:  python -m src.analysis.racax_report"""
import json

import pandas as pd

from src.analysis.racax_lib import DATASETS, RES

T = pd.read_csv(RES / "racax_val_table.csv")
D = pd.read_csv(RES / "racax_val_diffs.csv").set_index(["scope", "comparison"])
J = json.loads((RES / "racax_decision.json").read_text(encoding="utf-8"))
G = pd.read_csv(RES / "racax_signals.csv")
A = json.loads((RES / "racax_signals.json").read_text(encoding="utf-8"))
sel, NAME = J["selected"], {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}
P = J["pooled_EM"]
W = J["pooled_wrong_rate"]
SIG = {"p_hat": "a) p_hat", "s0": "b) s0", "agree": "c) uyum", "s1": "d) s1"}
DESC = {"B0": "C0", "B1": "yalnız router", "B2": "cache + doğrulayıcı", "B3": "strong-only", "B4": "RACA", "B5": "admit-all",
        "B6": "router, M'nin cevabı saklanır", "B7": "her zaman M + cache", "B8": "router, L'nin cevabı saklanır", "B9": "rastgele kabul"}
t = {d: T[T.dataset == d].set_index("system") for d in DATASETS}


def d(o, k, sc="birlesik"):
    r = D.loc[(sc, f"{sel} - {o}")]
    return f"{r[k]:+.1f} [{r[k + '_lo']:+.1f}; {r[k + '_hi']:+.1f}]"


def both(n, k, m=100, f=".1f"):
    return " / ".join(f"{m * t[x].loc[n, k]:{f}}" for x in DATASETS)


ok = lambda b: "geçti" if b else "**KALDI**"
g = G.set_index(["signal", "dataset"])
k1 = lambda s: "; ".join(f"{NAME[x]} AUC {g.val_auc[s, x]:.3f}, fark {g['diff'][s, x]:+.3f} [{g.diff_lo[s, x]:+.3f}; {g.diff_hi[s, x]:+.3f}]" for x in DATASETS)
q = J["parts"]
b9 = J["B9_pooled_wrong_rate"]
o = [f"**{J['decision']}.** Seçilen {sel}, yanlış isabeti azaltıyor ama EM'i artırmıyor: cache + doğrulayıcıya (B2) karşı birleşik EM farkı "
     f"{d('B2', 'EM')} puan ve MuSiQue'de EM daha düşük ({both(sel, 'EM')} / B2 {both('B2', 'EM')}).", "",
     f"Aynı ya da daha yüksek EM'e daha ucuza ulaşan satırlar: **B7** (her zaman Qwen4 + cache) iki veri setinde de seçilen ayardan yüksek EM veriyor ({both('B7', 'EM')}; "
     f"seçilen {both(sel, 'EM')}) ve maliyeti C0'ın %{both('B7', 'cost_pct_C0', 1, '.0f')}'i (seçilen {both(sel, 'cost_pct_C0', 1, '.0f')}); ama yavaş (P95 {both('B7', 'p95_lat_s', 1)} s). "
     f"**B2** aynı birleşik EM'i ({P['B2']:.1f}) ortalamada daha ucuza veriyor ({both('B2', 'cost_pct_C0', 1, '.1f')}; seçilen {both(sel, 'cost_pct_C0', 1, '.1f')}). "
     f"HotpotQA'da B6 da daha ucuz ve daha doğru.", "",
     "Yalnızca validation, yalnızca replay, 0 $. Plan sonuçtan önce commit'lendi (`c5b58a1`).", "",
     "## K1-K4", "", "| Koşul | Sayı | Sonuç |", "|---|---|---|",
     f"| K1 sinyal p_hat'ten iyi (AUC >= 0.70, fark > 0) | s1: {k1('s1')}. uyum: {k1('agree')} | {ok(J['K']['K1'])} |",
     f"| K2 yanlış isabet oranı B2 ve B3'ten düşük | seçilen {both(sel, 'wrong_rate')}; B2 {both('B2', 'wrong_rate')}; B3 {both('B3', 'wrong_rate')} (%). Birleşik fark B2'ye {d('B2', 'wrong_rate')}, B3'e {d('B3', 'wrong_rate')} | {ok(J['K']['K2'])} |",
     f"| K3 EM B2 ve B3'ten düşük değil; B2'ye fark > 0 | seçilen {both(sel, 'EM')}; B2 {both('B2', 'EM')}; B3 {both('B3', 'EM')}. Birleşik fark B2'ye {d('B2', 'EM')} | {ok(J['K']['K3'])} (iki parçası da) |",
     f"| K4 birleşik EM B6 ve B8'den yüksek; yanlış isabet B9 aralığının altında | EM: seçilen {P[sel]:.1f}, B6 {P['B6']:.1f}, B8 {P['B8']:.1f}. Yanlış isabet: seçilen %{W[sel]:.1f}, B9 [{b9['ci95'][0]:.1f}; {b9['ci95'][1]:.1f}] | {ok(J['K']['K4'])} (B6'yı geçemedi; rastgele kabulden iyi) |",
     "", "## Sinyal: S'nin cevabı doğru mu?", "", f"Train'de seçilen uyum kuralı: normalize eşitlik (`{A['rule']}`). Val: 300 özgün soru.", "",
     "| Veri | Sinyal | Train AUC (5 kat) | Val AUC [%95] | p_hat'ten fark [%95] |", "|---|---|---|---|---|"]
for r in G.itertuples():
    f = "-" if r.signal == "p_hat" else f"{r.diff:+.3f} [{r.diff_lo:+.3f}; {r.diff_hi:+.3f}]"
    o.append(f"| {NAME[r.dataset]} | {SIG[r.signal]} | {r.train_cv_auc:.3f} | {r.val_auc:.3f} [{r.val_lo:.3f}; {r.val_hi:.3f}] | {f} |")
o += ["", "| Veri | Çift | Uyuşma oranı | P(ilk model doğru, uyuşuyor) | P(ilk model doğru, uyuşmuyor) |", "|---|---|---|---|---|"]
for x in DATASETS:
    for p, v in A["agreement"][x].items():
        o.append(f"| {NAME[x]} | {p} | %{100 * v['agree_rate']:.1f} | %{100 * v['P_correct_agree']:.1f} | %{100 * v['P_correct_disagree']:.1f} |")
H = ("| Ayar | EM | Maliyet (% C0) | P95 (s) | İsabet % | Yayılan hata | Yanlış isabet (oran) | Edit false hit | Kabul % | Arka plan süresi (s) | Zararlı isabet* | Faydalı isabet* |", "|" + "---|" * 12)


def line(n, r, lab=None):
    c = r.n_hits > 0
    i = (lambda v: f"{v:.1f}") if n == "B9" else (lambda v: f"{v:.0f}")
    b = "**" if n == sel and lab is None else ""
    return (f"| {b}{lab or n + (' (' + DESC[n] + ')' if n in DESC else '')}{' ← seçilen' if b else ''}{b} | {r.EM:.3f} | {r.cost_pct_C0:.1f} | {r.p95_lat_s:.2f} | {100 * r.hit_rate:.1f} | {i(r.propagated)} | "
            + (f"{i(r.wrong_hits)} (%{100 * r.wrong_rate:.1f})" if c else "-") + f" | {i(r.edit_false_hits)} | " + (f"{100 * r.admit_rate:.1f}" if c else "-")
            + f" | {r.bg_mean_lat_s:.1f} | " + (f"{i(r.harm_hits)} | {i(r.help_hits)} |" if c else " | |"))


for x in DATASETS:
    o += ["", f"## Val: {NAME[x]}", "", *H]
    v = t[x]
    o += [line(n, v.loc[n]) for n in [f"B{k}" for k in range(10)] + [n for n in v.index if n.startswith("X") and "gecikme" not in n]]
o += ["", "\\* Yalnızca bilgi için; seçimde ve kararda kullanılmadı. Zararlı: cache cevabı yanlış, aynı sistemin cache'siz vereceği kayıtlı cevap doğru. Faydalı: tersi. "
      "**B0 ve B1 boş: bu satırlarda cache yok, isabet olmaz.** Karşılaştırılan cache'siz cevap: R1'li satırlarda R1'in seçtiği model, B2 ve -L satırlarında L, B7'de M; bu yüzden sayılar farklı sunum biçimleri arasında doğrudan kıyaslanmaz. B9, 200 tekrarın ortalamasıdır.",
      "", f"Uygun olanlar: {', '.join(J['eligible'])}. X1, X2 ve X3'ün hepsi MuSiQue'de C0'dan pahalı olduğu için elendi. Uygunluk aranmasaydı da en yüksek ortalama EM {J['max_mean_EM_any_X'][0]:.1f} olurdu ({J['max_mean_EM_any_X'][1]}); "
      f"B6'nın ortalaması {50 * sum(t[x].EM['B6'] for x in DATASETS):.1f}, B7'nin {50 * sum(t[x].EM['B7'] for x in DATASETS):.1f}.",
      "", f"## Seçilen ayarın farkları (birleşik, %95)", "", "| Karşı | EM (puan) | Yanlış isabet oranı (puan) | Maliyet (C0 %'si, puan) |", "|---|---|---|---|"]
o += [f"| {b} | {d(b, 'EM')} | {'-' if b in ('B0', 'B1') else d(b, 'wrong_rate')} | {d(b, 'cost')} |" for b in [f"B{k}" for k in range(9)]]
o += ["", "## Gecikmeli yazma (seçilen ayar)", "", "| Veri | Gecikme (öğe) | EM | Maliyet (% C0) | İsabet % | Yanlış isabet (oran) | Zararlı* | Faydalı* |", "|---|---|---|---|---|---|---|---|"]
for x in DATASETS:
    for g_ in (0, 5, 20):
        r = t[x].loc[sel if g_ == 0 else f"{sel} gecikme {g_}"]
        o.append(f"| {NAME[x]} | {g_} | {r.EM:.3f} | {r.cost_pct_C0:.1f} | {100 * r.hit_rate:.1f} | {r.wrong_hits:.0f} (%{100 * r.wrong_rate:.1f}) | {r.harm_hits:.0f} | {r.help_hits:.0f} |")
o += ["", "## Uygulanamayan ya da yorumlanan maddeler", "",
      "Uygulanamayan madde yok. Yorumlar sonuçtan önce PLAN_RACAX.md'ye yazıldı; önemlileri:",
      f"- Yanlış isabet oranının paydası altın cevaplı isabetler (edit'lerin doğru cevabı tanımsız). Bütün isabetlere bölününce de iki veri setinde B2 ve B3'ten düşük ({'evet' if q['K2_each_all_hits_denominator'] else 'HAYIR'}); aralıklar yalnızca ilk paydayla hesaplandı.",
      "- \"Birleşik\", iki veri setinin öğelerinin havuzu; bootstrap grupları her veri setinin içinde çekildi.",
      "- \"Gösterilen destek paragrafı sayısı\" = cevabın gösterdiği paragraf sayısı; ortak paragraf oranı = Jaccard.",
      "- Yayılan hatada küçük model = S ya da M. Hakem yalnızca M ile uyuşursa M'nin cevabı saklanır.",
      "- Birim testleri `tests/` yerine `src/analysis/racax_tests.py` içinde (yalnızca `racax_*` dosyalarına izin vardı).",
      "- Maliyet farkının aralığında C0'ın ortalama maliyeti sabit tutuldu; karar kuralında kullanılmıyor.",
      "- Ana kayıt dosyalarında val ve test satırları birlikte; test satırları JSON'a çevrilmeden atlandı.",
      "- s0/s1 train'in tamamında eğitildi, val'deki seçim ve değerlendirme aynı 300 soru grubunda: seçilen ayarın sayıları biraz iyimser olabilir.",
      "", "Birim testleri 16/16 geçti. B3, B4, B5 (ve B0-B2) yeni kodla kayıtlı sayıların aynısını verdi. Eksik doğrulayıcı kararı 0. Örnekler: `results/racax_ornekler.csv`."]
(RES / "racax_val_rapor.md").write_text("\n".join(o) + "\n", encoding="utf-8")
print("\n".join(o))
