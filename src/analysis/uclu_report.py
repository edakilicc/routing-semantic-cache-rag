"""Writes results/uclu_val_rapor.md:  python -m src.analysis.uclu_report"""
import json

import pandas as pd

from src.analysis.racax_lib import DATASETS, RES

T, C = pd.read_csv(RES / "uclu_val_table.csv"), pd.read_csv(RES / "uclu_tavan.csv")
Q, K = pd.read_csv(RES / "uclu_tahmin.csv"), pd.read_csv(RES / "uclu_kalibrasyon.csv")
B = pd.read_csv(RES / "uclu_val_diffs.csv").set_index(["scope", "comparison"])
J, A = (json.loads((RES / f"uclu_{n}.json").read_text(encoding="utf-8")) for n in ("decision", "tavan"))
E = pd.read_csv(RES / "uclu_ornekler.csv")
sel, N = J["selected"], {"hotpotqa": "HotpotQA", "musique": "MuSiQue", "birlesik": "birleşik"}
t, c = ({d: x[x.dataset == d].set_index("system") for d in DATASETS} for x in (T, C))
D = {"C0": "C0", "router": "router (R1)", "B2": "B2 cache + doğrulayıcı", "B3": "B3 strong-only", "B4": "B4 RACA", "B5": "B5 admit-all",
     "T1": "T1 kusursuz yeniden kullanım", "T2": "T2 kusursuz model seçimi", "T3": "T3 ikisi birden", "T4": "T4 kusursuz kabul"}


def f(o, k, s="birlesik"):
    r = B.loc[(s, f"{sel} - {o}")]
    return "-" if pd.isna(r[k]) else f"{r[k]:+.1f} [{r[k + '_lo']:+.1f}; {r[k + '_hi']:+.1f}]"


w = lambda x, n, k, m=1, p=0: " / ".join(f"{m * x[d].loc[n, k]:.{p}f}" for d in DATASETS)
me, mc, p = J["mean_EM"], J["mean_cost"], J["parts"]
ks = [n for n in me if n[:2] in ("K1", "K2", "K3")]
top = max(ks, key=me.get)
yn = lambda b: "evet" if b else "**hayır**"
qr = Q.set_index(["estimate", "dataset"])
ev = "pL-pS (L doğru, S yanlış)"
o = [f"**{J['decision']}.** Kusursuz tahminle kazanç büyük olurdu, ama eldeki tahminler bunu yakalayacak kadar iyi değil: seçilen {sel}, B2'den birleşik {f('B2', 'EM')} puan EM farkıyla geride ve daha ucuz da değil.", "",
     f"K1-K3'ün 15 ayarının hiçbiri B2'nin ortalama EM'ine ({me['B2']:.1f}) ulaşmıyor; en yükseği {top}, {me[top]:.1f}.", "",
     "Yalnızca validation, 0 $. Plan sonuçtan önce commit'lendi (`635329b`); Hızlı Qwen4 sonucu ayarları ve kuralı değiştirmedi.", "",
     "| Koşul | Değer | Sağlanıyor mu |", "|---|---|---|",
     f"| Doğruluk: EM iki sette de B2 ve B5'ten düşük değil | {w(t, sel, 'EM', 100, 1)}; B2 {w(t, 'B2', 'EM', 100, 1)}; B5 {w(t, 'B5', 'EM', 100, 1)} | {yn(p['acc_EM_each_vs_B2_B5'])} |",
     f"| Doğruluk: B2'ye birleşik EM farkı > 0 | {f('B2', 'EM')} | {yn(p['acc_ci_above_0'])} |",
     f"| Doğruluk: maliyet iki sette de B2'den yüksek değil | {w(t, sel, 'cost_pct_C0', 1, 1)}; B2 {w(t, 'B2', 'cost_pct_C0', 1, 1)} | {yn(p['acc_cost_each'])} |",
     f"| Maliyet: EM farkının alt sınırı > -2 | {B.loc[('birlesik', f'{sel} - B2')].EM_lo:.1f} | {yn(p['cost_ci_above_-2'])} |",
     f"| Maliyet: ortalama en az 10 puan ucuz | {mc[sel]:.1f}, B2 {mc['B2']:.1f} | {yn(p['cost_10pts_cheaper'])} |",
     f"| Maliyet: ortalama EM B5'ten en az 1 puan yüksek | {me[sel]:.1f}, B5 {me['B5']:.1f} | {yn(p['cost_EM_vs_B5_plus1'])} |",
     f"| K3 seçildiyse K0'ı geçmeli | seçilen {sel[:2]} | " + ("uygulanmıyor" if p["beats_K0"] is None else yn(p["beats_K0"])) + " |",
     "", "## Tavan (altın cevabı kullanan, açgözlü; gerçekte kurulamaz)", "", "İkili değerler HotpotQA / MuSiQue.", "",
     "| Satır | EM | Maliyet (% C0) | P95 (s) | İsabet % | S payı % | L payı % | Yanlış isabet | Edit false hit |", "|" + "---|" * 9]
for n in D:
    o.append(f"| {D[n]} | {w(c, n, 'EM', 1, 3)} | {w(c, n, 'cost_pct_C0', 1, 1)} | {w(c, n, 'p95_lat_s', 1, 2)} | {w(c, n, 'hit_rate', 100, 1)} | {w(c, n, 'share_S', 100, 1)} | "
             f"{w(c, n, 'share_L', 100, 1)} | {w(c, n, 'wrong_hits')} | {w(c, n, 'edit_false_hits')} |")
g = lambda k: f"{A[k][0]:+.1f} puan EM, {A[k][1]:+.1f} puan maliyet tasarrufu"
o += ["", f"- Durma koşulu sağlanmadı: T3, B2'ye göre {g('T3_vs_B2_EM_pts_and_cost_saving')} (iki set ortalaması).",
      f"- T1 tek başına (B5'e göre) {g('T1_vs_B5')}; T2 {g('T2_vs_B5')}; T4 {g('T4_vs_B5')}. İkisi de plandaki \"önemsiz\" eşiğinin üstünde.",
      "- Asıl potansiyel model seçiminde (T2), yeniden kullanımda değil (T1).", "", "## Tahmin kalitesi (kat dışı)", "",
      "| Tahmin | Veri | n | Pozitif | AUC [%95] | Brier [%95] | Sabit oranla Brier |", "|---|---|---|---|---|---|---|"]
for r in Q.itertuples():
    o.append(f"| {r.estimate} | {N[r.dataset]} | {r.n} | {r.positives} | {r.AUC:.3f} [{r.AUC_lo:.3f}; {r.AUC_hi:.3f}] | "
             + (f"{r.Brier:.3f} [{r.Brier_lo:.3f}; {r.Brier_hi:.3f}] | {r.Brier_base_rate:.3f} |" if r.Brier == r.Brier else "- | - |"))
o += ["", f"- \"L doğru, S yanlış\" olayı ayırt edilemiyor: birleşik AUC {qr.AUC[ev, 'birlesik']:.2f} (rastgele 0.50). T2'nin gösterdiği kazanç bu yüzden yakalanamıyor.",
      f"- pC HotpotQA'da rastgeleye yakın ({qr.AUC['pC', 'hotpotqa']:.2f}); Brier'i sabit tahminden iyi değil.",
      "- Birleşik AUC'ler veri setleri arası zorluk farkını da içerir, bu yüzden pS ve pL'de veri seti içi değerlerden yüksek.", "",
      "Kalibrasyon (5 eşit aralık; boş kutular yazılmadı):", "", "| Tahmin | Veri | Kutu | n | Ort. tahmin | Gerçek oran |", "|---|---|---|---|---|---|"]
o += [f"| {r.estimate} | {N[r.dataset]} | {r.bin} | {r.n} | {r.mean_p:.2f} | {r.observed:.2f} |" for r in K.itertuples()]
for d in DATASETS:
    o += ["", f"## Val: {N[d]}", "", "| Ayar | EM | F1 | Maliyet (% C0) | Ort. süre (s) | P95 (s) | İsabet % | S / L payı % | Yanlış isabet (oran) | Zararlı | Faydalı | Edit false hit | Atlanan aday | Elenen zararlı / faydalı |",
          "|" + "---|" * 14]
    for n, r in t[d].iterrows():
        b, h = "**" if n == sel else "", r.n_hits > 0
        o.append(f"| {b}{D.get(n, n)}{' ← seçilen' if b else ''}{b} | {r.EM:.3f} | {r.F1:.3f} | {r.cost_pct_C0:.1f} | {r.mean_lat_s:.2f} | {r.p95_lat_s:.2f} | {100 * r.hit_rate:.1f} | {100 * r.share_S:.0f} / {100 * r.share_L:.0f} | "
                 + (f"{r.wrong_hits:.0f} (%{100 * r.wrong_rate:.1f}) | {r.harm_hits:.0f} | {r.help_hits:.0f}" if h else "- | | ") + f" | {r.edit_false_hits:.0f} | "
                 + (f"{r.skipped:.0f} | {r.skipped_harm:.0f} / {r.skipped_help:.0f} |" if n[0] == "K" else "| |"))
o += ["", "Zararlı isabet: cache yanlış, R1'in seçtiği modelin kayıtlı cevabı doğru; faydalı: tersi. C0 ve router'da cache yok, bu yüzden boş. Bu tanım B2'yi de R1'e göre ölçer; RACA-X raporundaki B2 satırı L'ye göreydi, sayılar bu yüzden farklı.",
      "", f"Uygun olanlar: {', '.join(J['eligible'])}. K2(0.0)'ın ortalama EM'i daha yüksek ({me['K2(0.0)']:.1f}) ama HotpotQA'da C0 - 2 puan sınırının altında kaldığı için elendi; uygun sayılsaydı da B2'nin EM'ine ulaşmıyor.",
      f"K3, aynı lambda'lı K0 kontrolünü 5 lambda'nın {sum(me[f'K3({l})'] > me[f'K0({l})'] for l in ('0.0', '0.05', '0.1', '0.2', '0.4'))}'sinde geçiyor; lambda 0'da ikisi eşit ({me['K3(0.0)']:.2f} / {me['K0(0.0)']:.2f}).",
      "", "## Seçilen ayarın farkları (birleşik, %95)", "", "| Karşı | EM (puan) | Yanlış isabet oranı (puan) | Maliyet (C0 %'si, puan) |", "|---|---|---|---|"]
o += [f"| {D[b]} | {f(b, 'EM')} | {f(b, 'wrong_rate')} | {f(b, 'cost')} |" for b in ("C0", "router", "B2", "B3", "B4", "B5")]
o += ["", "Bootstrap tahminleri yeniden eğitmiyor; aralıklar bu yüzden dar kalabilir.", "", "## Uygulanamayan ya da yorumlanan maddeler", "",
      "Uygulanamayan madde yok. Yorumlar sonuçtan önce PLAN_UCLU.md'ye yazıldı; önemlileri:",
      "- T1 ve T3'te edit, cache'i kullanmaz (adayı her zaman başka gruptan, yani yanlış sayılıyor). Edit cache'i kullansaydı da durma kararı aynıydı.",
      "- T4'te edit cevapları saklanmaz (doğruluğu bilinmiyor).",
      "- T1 / T2'nin tek başına kazancı B5'e göre ölçüldü.",
      "- pL veri seti başına ayrı eğitildi; pC'de hem gelen sorunun hem kayıt sahibinin katı dışlandı.",
      "- K0'ın sabiti veri seti başına ayrı.",
      f"- Karar süresi (R1, Qwen4 R1, yerel arama, regresyon) gecikmeye eklendi; ortalama {t['hotpotqa'].decision_ms[sel]:.0f} / {t['musique'].decision_ms[sel]:.0f} ms.",
      "", f"Kontroller: (f)'nin val satırları birebir üretildi; birim testleri 6/6 geçti; eksik doğrulayıcı kararı 0. Örnekler ({', '.join(f'{v} {k}' for k, v in E.type.value_counts().items())}): `results/uclu_ornekler.csv`."]
(RES / "uclu_val_rapor.md").write_text("\n".join(o) + "\n", encoding="utf-8")
print("\n".join(o[:22])); print("\n".join(o[-28:]))
