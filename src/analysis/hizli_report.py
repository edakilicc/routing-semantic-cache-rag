"""Writes results/hizli_val_rapor.md:  python -m src.analysis.hizli_report"""
import json

import pandas as pd

from src.analysis.hizli_run import Ledger
from src.analysis.racax_lib import DATASETS, RES

T = pd.read_csv(RES / "hizli_val_table.csv")
D = pd.read_csv(RES / "hizli_val_diffs.csv").set_index(["scope", "comparison"])
A, C = pd.read_csv(RES / "hizli_a.csv"), pd.read_csv(RES / "hizli_c3.csv")
J = json.loads((RES / "hizli_decision.json").read_text(encoding="utf-8"))
CH = json.loads((RES / "hizli_choice.json").read_text(encoding="utf-8"))
sel, N = J["selected"], {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}
t = {d: T[T.dataset == d].set_index("system") for d in DATASETS}
LAB = {"router": "router (R1)", "LC": "L + cache + doğrulayıcı", "strong-only": "router + strong-only", "M": "eski Qwen4 tek başına",
       "M + cache": "eski Qwen4 + cache", "H": "hızlı Qwen4 tek başına", "H + cache": "hızlı Qwen4 + cache"}


def f(o, k, sc="birlesik"):
    r = D.loc[(sc, f"{sel} - {o}")]
    return "-" if pd.isna(r[k]) else f"{r[k]:+.1f} [{r[k + '_lo']:+.1f}; {r[k + '_hi']:+.1f}]"


both = lambda n, k, m=100, p=1: " / ".join(f"{m * t[d].loc[n, k]:.{p}f}" for d in DATASETS)
o = [f"**{J['decision']}.** Seçilen: hızlı Qwen4 (düşünme kapalı, PrimeIntellect fast) + cache + doğrulayıcı. L + cache + doğrulayıcıya karşı birleşik EM farkı {f('LC', 'EM')} puan, "
     f"maliyet {both(sel, 'cost_pct_C0', 1, 0)} (C0'ın %'si; L + cache {both('LC', 'cost_pct_C0', 1, 0)}), P95 {both(sel, 'p95_lat_s', 1)} s ({both('LC', 'p95_lat_s', 1)} s).", "",
     "**Yedek kuralının ek katkısı yok:** seçilen ayar yalnızca \"hızlı Qwen4 + cache\". T = 6 s'de yedek hiç başlamıyor; daha kısa süreler iki setin EM ortalamasını en çok 0.5 puan artırıyor, maliyetleri ise daha yüksek.",
     f"**Kazanç model değişikliğinden geliyor, cache'ten değil:** cache, hızlı Qwen4'ün EM'ini anlamlı değiştirmiyor ({f('H', 'EM')}), ama maliyetini düşürüyor ({f('H', 'cost')} puan).",
     f"**HotpotQA'da L + cache'e üstünlük tek başına belirsiz:** {f('LC', 'EM', 'hotpotqa')}; MuSiQue'de net: {f('LC', 'EM', 'musique')}.", "",
     "Yalnızca validation. Plan sonuçtan önce commit'lendi (`85dcdc0`).", "", "| Koşul | Sayı | Sonuç |", "|---|---|---|",
     f"| 1. EM iki sette de L + cache'ten düşük değil, birleşik fark > 0 | {both(sel, 'EM')} / L + cache {both('LC', 'EM')}; {f('LC', 'EM')} | {'geçti' if J['K']['1'] else 'KALDI'} |",
     f"| 2. Maliyet iki sette de yüksek değil | {both(sel, 'cost_pct_C0', 1)} / L + cache {both('LC', 'cost_pct_C0', 1)} | {'geçti' if J['K']['2'] else 'KALDI'} |",
     f"| 3. Yanlış isabet oranı iki sette de yüksek değil | %{both(sel, 'wrong_rate')} / L + cache %{both('LC', 'wrong_rate')} | {'geçti' if J['K']['3'] else 'KALDI'} |",
     "", "## A. Eski Qwen4 neden yavaş?", "",
     "**Neden düşünme token'ları.** Çağrı süresinin değişiminin %96'sı çıktı token'ıyla açıklanıyor (100 token yaklaşık 1 s); kısa çağrılarda uzun bekleme yok. Çıktının %66'sı (HotpotQA) ve %86'sı (MuSiQue) düşünme.", "",
     "| | " + " | ".join(f"{N[r.dataset]} {r.model}" for r in A.itertuples()) + " |", "|---|" + "---|" * len(A)]
for k, l, p in (("provider", "Sağlayıcı", None), ("reasoning", "Düşünme ayarı", None), ("calls_mean", "LLM çağrısı, ort.", 1), ("calls_p95", "LLM çağrısı, P95", 0),
                ("out_mean", "Çıktı token, ort.", 0), ("out_p95", "Çıktı token, P95", 0), ("reas_mean", "Düşünme token, ort.", 0), ("reas_p95", "Düşünme token, P95", 0),
                ("tok_s_median", "Token/s, medyan", 0), ("tok_s_p5", "Token/s, P5", 0), ("slope_s_per_100tok", "100 token başına ek süre (s)", 2), ("r2", "Süre-token R²", 2),
                ("few_median_s", "≤100 token'lı çağrı, medyan (s)", 2), ("few_p95_s", "≤100 token'lı çağrı, P95 (s)", 2), ("few_over5_pct", "≤100 token'lı çağrıda >5 s (%)", 1),
                ("lat_p95", "Soru süresi P95 (s)", 1), *((f"done_{s}s", f"{s} s'de biten (%)", 1) for s in (1, 2, 3, 4, 6, 10))):
    o.append(f"| {l} | " + " | ".join(str(v) if p is None else f"{v:.{p}f}" for v in A[k]) + " |")
E = CH["mean_llm_s"]
top = {e["tag"]: e for e in json.loads((RES / "hizli_endpoints.json").read_text(encoding="utf-8"))["top3"]}
o += ["", "## C. Sağlayıcı ve düşünme ayarı", "", "| Sağlayıcı | Bit | OpenRouter hızı (token/s, p50) | 5 soruda ort. LLM süresi (s) | Hata | |", "|---|---|---|---|---|---|"]
o += [f"| {k} | {top[k]['quantization']} | {top[k]['throughput_last_30m']['p50']:.0f} | {v:.2f} | 0 | {'sabitlendi' if k == CH['endpoint']['tag'] else ''} |" for k, v in E.items()]
o += ["", "Aynı 100 özgün soru (veri seti başına). Ana koşu zaten low olduğu için iki yeni ayar denendi.", "",
      "| Veri | Ayar | EM | Eski Qwen4'ten fark [%95] | Maliyet (% C0) | Ort. süre (s) | P95 (s) | P95 sınırı | Düşünme token, ort. | Hata | Geçti mi |", "|" + "---|" * 11]
SN = {"M": "eski Qwen4 (low)", "S": "20b", "L": "120b (C0)", "low": "hızlı, low", "off": "hızlı, kapalı"}
for r in C.itertuples():
    new = r.setting in ("low", "off")
    o.append(f"| {N[r.dataset]} | {SN[r.setting]} | {r.EM:.0f} | " + ("-" if r.setting == "M" else f"{r.diff:+.0f} [{r.diff_lo:+.0f}; {r.diff_hi:+.0f}]")
             + f" | {r.cost_pct_C0:.0f} | {r.mean_lat_s:.2f} | {r.p95_lat_s:.2f} | {r.p95_limit:.2f} | " + (f"{r.reas_tokens:.0f} | {r.errors:.0f} | {'evet' if r[C.columns.get_loc('pass') + 1] else 'HAYIR (P95)'} |" if new else "| | |"))
o += ["", "\"Kapalı\" gerçekten uygulandı: hiçbir çağrıda düşünme token'ı yok. low, MuSiQue'de P95 sınırını aştığı için elendi."]
H = "| Ayar | EM | Maliyet (% C0) | P95 (s) | İsabet % | Yanlış isabet (oran) | Edit false hit | Yedek başlama % | Zararlı* | Faydalı* |"


def line(n, r):
    c = r.n_hits > 0
    b = "**" if n == sel else ""
    fb = "" if pd.isna(r.fallback_started) or " T=" not in n else f"{100 * r.fallback_started:.0f}"
    return (f"| {b}{LAB.get(n, n)}{' ← seçilen' if b else ''}{b} | {r.EM:.3f} | {r.cost_pct_C0:.1f} | {r.p95_lat_s:.2f} | {100 * r.hit_rate:.1f} | "
            + (f"{r.wrong_hits:.0f} (%{100 * r.wrong_rate:.1f})" if c else "-") + f" | {r.edit_false_hits:.0f} | {fb} | " + (f"{r.harm_hits:.0f} | {r.help_hits:.0f} |" if c else " | |"))


for d in DATASETS:
    o += ["", f"## D ve B: {N[d]}", "", H, "|" + "---|" * 10] + [line(n, t[d].loc[n]) for n in t[d].index]
o += ["", "Ad: `M/H T=süre F saklanan`. M eski, H hızlı Qwen4; F yedek model (L ya da S); saklanan M = her zaman Qwen4'ün cevabı, V = kullanıcıya verilen cevap. \"gecikme d\": kayıt d öğe sonra kullanılabilir.",
      "\\* Yalnızca bilgi için; seçimde ve kararda kullanılmadı. **C0, router ve tek başına Qwen4 satırları boş: cache yok, isabet olmaz.** Her satır kendi cache'siz haliyle karşılaştırılır (yedekli ayarlarda aynı yarışın sonucu).",
      "", "## Seçilen ayarın farkları (birleşik, %95)", "", "| Karşı | EM (puan) | Yanlış isabet oranı (puan) | Maliyet (C0 %'si, puan) |", "|---|---|---|---|"]
o += [f"| {LAB.get(b, b)} | {f(b, 'EM')} | {f(b, 'wrong_rate')} | {f(b, 'cost')} |" for b in ("C0", "router", "LC", "strong-only", "M", "M + cache", "H")]
o += ["", "## Harcama", "", f"Toplam {Ledger().spent:.2f} $ (sınır 2 $).", "", "## Uygulanamayan, yorumlanan ve bilinmesi gerekenler", "",
      "Uygulanamayan madde yok.",
      "- Ana koşu zaten low kullandığı için C2'de üç değil iki ayar koşuldu (komuttaki kural).",
      "- \"En hızlı 3 sağlayıcı\": her sağlayıcının en hızlı ucu alındı. PrimeIntellect fast'in liste fiyatı eski uçtan (Alibaba) 2 kat pahalı; maliyetler bu fiyatla.",
      "- C5'te internet kesildi: MuSiQue'de 30 iş bağlantı hatası aldı, plandaki kuralla bir kez yeniden koşuldu ve hepsi tamamlandı. Son kayıtlarda hata ve boş cevap 0.",
      "- Süreler farklı günlerde ölçüldü: eski kayıtlar 17 Aralık, yenileri 28 Aralık. Yeniden ölçülen arama bugün çağrı başına 4-26 ms daha hızlıydı; P95 farklarının yanında küçük. Sağlayıcı hızı ileride değişebilir.",
      "- Düşünme ayarı 100'er val sorusunda seçildi ve bu sorular son tabloda da var; seçilen ayarın sayıları biraz iyimser olabilir.",
      "- Yanlış isabet oranının paydası altın cevaplı isabetler; bütün isabetlere bölününce de 3. koşul geçiyor." if J["K3_all_hits_denominator"] else "- DİKKAT: bütün isabetlere bölününce 3. koşul geçmiyor.",
      "- Test satırları ayrıştırılmadan atlandı; test sorusu için çağrı yapılmadı."]
(RES / "hizli_val_rapor.md").write_text("\n".join(o) + "\n", encoding="utf-8")
print("\n".join(o))
