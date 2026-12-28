# Doğrulama raporu (test açılmadan önce; yalnızca val, API yok)

Üretildi: 2026-12-16 · `python -m src.analysis.verification_report` · git: 724a314. Tüm sayılar data/, logs/ ve config.yaml'dan hesaplandı; test kayıtlarından yalnızca süreç sağlığı okundu, test skoru okunmadı.

## 1. Veri ayrımı ve sızıntı kontrolü

| veri seti | router_train | val | test | parafraz val/test | düzenleme val/test | doğal çift val/test |
|---|---|---|---|---|---|---|
| hotpotqa | 220 | 90 | 190 | 54 / 112 | 4 / 10 | 0 / 0 |
| musique | 120 | 90 | 90 | 53 / 53 | 7 / 5 | 0 / 2 |

Parafraz ve düzenlemeler özgün sorularının bölümündedir; doğal çiftlerin iki sorusu da aynı bölümdedir (aşağıdaki kontrol).

| veri seti | bölümler arası ortak qid | bölümü özgününden farklı cache öğesi | partner'ı başka bölümde doğal çift | router eğitiminde router_train dışı soru | router eğitim soruları | bölümler arası aynı (normalize) metin | bölümler arası kosinüs ≥ 0,95 çift | bölümler arası en yüksek kosinüs |
|---|---|---|---|---|---|---|---|---|
| hotpotqa | 0 | 0 | 0 | 0 | 220 | 0 | 0 | 0.702 |
| musique | 0 | 0 | 0 | 0 | 120 | 0 | 4 | 0.981 |

Diğer güvenceler (kod ile): `src.routing`/`src.routing_v2` log okurken test kayıtlarını atlar; router yalnızca router_train ile eğitildi (`trained_on`), cascade güven modeli router_train 20b koşularıyla; `src.replay` yalnızca val kayıtlarını tutar ve `--split test` için `--unlock-test` ister; tüm eşikler val replay'inden (`results/replay_<ad>_val_selected.json`, `meta.test_read = false`). Bölümler arası benzer metin cache sızıntısı değildir: her akışın cache'i boş başlar ve yalnızca kendi bölümünün sorularını görür.

## 2. Koşu sayıları ve süreç sağlığı (skor okunmadan)

Anahtar başına son kayıt (qid × model). Red = sağlayıcının reddettiği çağrı / tüm LLM çağrıları; llm_error = API hatasıyla biten iş; cevapsız = boş cevap.

| veri seti | log | model | bölüm | iş | llm_error | red | cevapsız | maliyet $ |
|---|---|---|---|---|---|---|---|---|
| hotpotqa | main | gpt-oss-120b | router_train | 220 | 0 (0.0%) | 7/666 (1.1%) | 0 | 0.2006 |
| hotpotqa | main | gpt-oss-120b | test | 190 | 0 (0.0%) | 4/578 (0.7%) | 1 | 0.1737 |
| hotpotqa | main | gpt-oss-120b | val | 90 | 0 (0.0%) | 1/266 (0.4%) | 0 | 0.0799 |
| hotpotqa | main | gpt-oss-20b | router_train | 220 | 0 (0.0%) | 6/641 (0.9%) | 0 | 0.0990 |
| hotpotqa | main | gpt-oss-20b | test | 190 | 0 (0.0%) | 7/543 (1.3%) | 0 | 0.0824 |
| hotpotqa | main | gpt-oss-20b | val | 90 | 0 (0.0%) | 3/263 (1.1%) | 0 | 0.0416 |
| hotpotqa | cache_eval | gpt-oss-120b | test | 122 | 0 (0.0%) | 1/365 (0.3%) | 0 | 0.1118 |
| hotpotqa | cache_eval | gpt-oss-120b | val | 58 | 0 (0.0%) | 5/200 (2.5%) | 1 | 0.0641 |
| hotpotqa | cache_eval | gpt-oss-20b | test | 122 | 0 (0.0%) | 4/352 (1.1%) | 0 | 0.0576 |
| hotpotqa | cache_eval | gpt-oss-20b | val | 58 | 0 (0.0%) | 2/182 (1.1%) | 0 | 0.0292 |
| hotpotqa | step_routing | schedule:P1 (düzeltme öncesi, analizde yok) | val | 90 | 0 (0.0%) | 44/374 (11.8%) | 9 | 0.0857 |
| hotpotqa | step_routing | schedule:P2 | val | 90 | 0 (0.0%) | 3/259 (1.2%) | 0 | 0.0469 |
| hotpotqa | step_routing (P1 yeniden koşu) | schedule:P1 | val | 90 | 0 (0.0%) | 4/340 (1.2%) | 0 | 0.0722 |
| musique | main | gpt-oss-120b | router_train | 120 | 0 (0.0%) | 7/480 (1.5%) | 0 | 0.1940 |
| musique | main | gpt-oss-120b | test | 90 | 0 (0.0%) | 5/352 (1.4%) | 0 | 0.1356 |
| musique | main | gpt-oss-120b | val | 90 | 0 (0.0%) | 2/353 (0.6%) | 0 | 0.1362 |
| musique | main | gpt-oss-20b | router_train | 120 | 0 (0.0%) | 2/445 (0.4%) | 0 | 0.0908 |
| musique | main | gpt-oss-20b | test | 90 | 0 (0.0%) | 0/328 (0.0%) | 0 | 0.0643 |
| musique | main | gpt-oss-20b | val | 90 | 0 (0.0%) | 0/334 (0.0%) | 0 | 0.0658 |
| musique | cache_eval | gpt-oss-120b | test | 58 | 0 (0.0%) | 4/244 (1.6%) | 0 | 0.0993 |
| musique | cache_eval | gpt-oss-120b | val | 60 | 0 (0.0%) | 1/220 (0.5%) | 0 | 0.0785 |
| musique | cache_eval | gpt-oss-20b | test | 58 | 0 (0.0%) | 0/228 (0.0%) | 0 | 0.0489 |
| musique | cache_eval | gpt-oss-20b | val | 60 | 0 (0.0%) | 1/217 (0.5%) | 0 | 0.0414 |
| musique | step_routing | schedule:P1 | val | 90 | 0 (0.0%) | 4/395 (1.0%) | 1 | 0.1018 |
| musique | step_routing | schedule:P2 | val | 90 | 0 (0.0%) | 0/322 (0.0%) | 0 | 0.0727 |

## 3. Konfigürasyonlar ve kilitli eşikler (val, karar 24–25)

| veri seti | konf. | tanım | kilitli eşikler |
|---|---|---|---|
| hotpotqa | C0 | Her soru güçlü modele (gpt-oss-120b); cache yok. | – |
| hotpotqa | C1 | Router v2: p̂ ≥ τ_r ise küçük model (gpt-oss-20b), değilse güçlü; cache yok. | τ_r=0.512 |
| hotpotqa | C2 | Cache (`cache_all`); miss → güçlü model; hit: kosinüs ≥ τ_c (+ varlık kontrolü). | τ_c=0.89, varlık=kapalı |
| hotpotqa | C3 | Router + cache, naif: miss → router; her model cevabı cache'e girer. | τ_r=0.5077, τ_c=0.89, varlık=kapalı |
| hotpotqa | C4 | Router + cache + RACA: küçük cevap yalnızca p̂ ≥ τ_adm ise girer; küçük kaydın hit'i, p̂(q) < τ_r ise atlanır; güçlü cevap yakın küçük kaydın yerine geçer. | τ_r=0.5077, τ_c=0.89, τ_adm=0.5077, varlık=kapalı |
| hotpotqa | C4-strong-only | C4, τ_adm = ∞ (yalnızca güçlü model cevapları cache'e girer). | τ_r=0.5249, τ_c=0.89, τ_adm=∞, varlık=kapalı |
| hotpotqa | C5 | Cascading: önce 20b; güven skoru < τ_casc ya da boş cevap ise 120b de koşar; cache yok. | τ_casc=0.6224 |
| musique | C0 | Her soru güçlü modele (gpt-oss-120b); cache yok. | – |
| musique | C1 | Router v2: p̂ ≥ τ_r ise küçük model (gpt-oss-20b), değilse güçlü; cache yok. | τ_r=0.1404 |
| musique | C2 | Cache (`cache_all`); miss → güçlü model; hit: kosinüs ≥ τ_c (+ varlık kontrolü). | τ_c=0.97, varlık=açık |
| musique | C3 | Router + cache, naif: miss → router; her model cevabı cache'e girer. | τ_r=0.1378, τ_c=0.97, varlık=açık |
| musique | C4 | Router + cache + RACA: küçük cevap yalnızca p̂ ≥ τ_adm ise girer; küçük kaydın hit'i, p̂(q) < τ_r ise atlanır; güçlü cevap yakın küçük kaydın yerine geçer. | τ_r=0.1378, τ_c=0.97, τ_adm=0.1404, varlık=açık |
| musique | C4-strong-only | C4, τ_adm = ∞ (yalnızca güçlü model cevapları cache'e girer). | τ_r=0.1682, τ_c=0.97, τ_adm=∞, varlık=açık |
| musique | C5 | Cascading: önce 20b; güven skoru < τ_casc ya da boş cevap ise 120b de koşar; cache yok. | τ_casc=0.1104 |

Durum: HotpotQA `LOCKED`, MuSiQue `LOCKED`.

## 4. Cache tablosu (val akışı, kilitli eşikler)

lookup = cache'e bakılan öğe; doğru hit = altın cevaplı öğede servis edilen cevabın EM=1 olduğu hit; false hit = hit kaydının niyet grubu sorununkinden farklı (Wilson %95 GA); RACA kabul reddi = küçük modelin cevabı τ_adm altında kaldığı için cache'e alınmadı (parantezde: altın cevaplı olanlardan kaçı aslında doğruydu); RACA atlama = küçük modelin kaydı hit oldu ama soru zor (p̂ < τ_r) olduğu için kullanılmadı (parantezde: atlanan kayıt soru için doğru muydu). Yük = gömme + varlık + lookup + router (ölçülen).

| veri seti | konf. | lookup | hit | hit oranı | doğru hit | yanlış cevaplı hit (altın) | false hit (GA) | düzenleme false hit (GA) | hata yayılımı | RACA kabul reddi (doğru olan) | RACA atlama (atlanan kayıt doğruydu) | EM | maliyet m$/soru | P95 s | lookup ms (ort.) | toplam yük ms (ort.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | C0 | – | – |  |  |  |  |  |  |  |  | 0.597 |  |  |  |  |
| hotpotqa | C2 | 148 | 46 | 31.1% | 29/46 | 17 | 0/46 [0; 8]% | 0/4 [0; 49]% | 0 | 0 | 0 | 0.632 | 0.642 | 3.15 | 0.025 | 52.4 |
| hotpotqa | C3 | 148 | 46 | 31.1% | 28/46 | 18 | 0/46 [0; 8]% | 0/4 [0; 49]% | 3 | 0 | 0 | 0.590 | 0.529 | 3.28 | 0.024 | 137.5 |
| hotpotqa | C4 | 148 | 40 | 27.0% | 24/40 | 16 | 0/40 [0; 9]% | 0/4 [0; 49]% | 1 | 0 | 5 (4/5) | 0.583 | 0.565 | 3.37 | 0.032 | 151.6 |
| hotpotqa | C4-strong-only | 148 | 35 | 23.6% | 20/35 | 15 | 0/35 [0; 10]% | 0/4 [0; 49]% | 0 | 37 (21/35 altınlı doğru) | 0 | 0.597 | 0.610 | 3.28 | 0.030 | 146.2 |
| musique | C0 | – | – |  |  |  |  |  |  |  |  | 0.420 |  |  |  |  |
| musique | C2 | 150 | 9 | 6.0% | 4/8 | 4 | 1/9 [2; 44]% | 1/7 [3; 51]% | 0 | 0 | 0 | 0.434 | 1.348 | 4.26 | 0.066 | 74.7 |
| musique | C3 | 150 | 9 | 6.0% | 4/8 | 4 | 1/9 [2; 44]% | 1/7 [3; 51]% | 4 | 0 | 0 | 0.406 | 0.900 | 4.64 | 0.040 | 192.0 |
| musique | C4 | 150 | 9 | 6.0% | 4/8 | 4 | 1/9 [2; 44]% | 1/7 [3; 51]% | 4 | 4 (1/3 altınlı doğru) | 0 | 0.406 | 0.900 | 4.64 | 0.032 | 197.3 |
| musique | C4-strong-only | 150 | 3 | 2.0% | 2/2 | 0 | 1/3 [6; 79]% | 1/7 [3; 51]% | 0 | 84 (30/79 altınlı doğru) | 0 | 0.406 | 1.050 | 4.53 | 0.021 | 196.6 |

## 5. Hata yayılımı: tanım ve '23 → 0' sonucu

**Tanım (`src/replay.py`, `summarise`):** val akışında, altın cevabı olan bir öğe cache'ten servis edildiğinde, (i) hit kaydı sorunun kendi niyet grubundan (özgün soru ve parafrazları; false hit değil), (ii) kaydı küçük model (gpt-oss-20b) üretmiş ve (iii) servis edilen cevap bu öğe için yanlışsa (EM = 0), bir **yayılan hata** sayılır. Güçlü modelin yanlış kaydının tekrarı ayrı sayılır (`strong_entry_reuse`), false hit'ler ayrı sayılır. Sayım C0'ın da yanlış olduğu öğeleri içerir (EM kaybı ayrıştırması ayrıca: `decomposition_vs_C0`).

| ayar | τ_r | τ_c | varlık | τ_adm | yayılan hata (yeniden hesap) | yayılan hata (json) | küçük model payı | EM |
|---|---|---|---|---|---|---|---|---|
| C3, karar 24 ilk kuralı | 0.1682 | 0.9 | kapalı | – | 23 | 23 | 39.3% | 0.406 |
| C4, karar 24 ilk kuralı | 0.3716 | 0.8 | kapalı | ∞ | 0 | 0 | 14.7% | 0.406 |
| C3, kilitli (karar 25 + ek) | 0.1378 | 0.97 | açık | – | 4 | 4 | 65.3% | 0.406 |
| C4, kilitli (karar 25 + ek) | 0.1378 | 0.97 | açık | 0.1404 | 4 | 4 | 65.3% | 0.406 |

**'23 → 0' nereden geliyor:** MuSiQue val'de karar 24'ün ilk kuralıyla seçilen C3'te 23 yayılan hata, C4'te 0. C4'teki 0'ın nedeni seçilen τ_adm = ∞ (küçük model cevabı hiç cache'e girmiyor); yani bu karşılaştırma RACA'nın kabul kuralının en uç ayarını gösterir. Kilitli eşiklerde (karar 25 + ek, τ_c 0,97, varlık açık) hit oranı %6'ya düştüğü için C3 ve C4'te yayılan hata 4'tür; '23 → 0' kilitli eşiklerin sonucu değildir.

**Komutlar:**

```
python -m src.replay musique                    # grid + seçim; json: selected.C3__rule_v1 / C4__rule_v1
python -m src.analysis.verification_report       # bu tablo (aynı ayarlarla yeniden simülasyon)
```
