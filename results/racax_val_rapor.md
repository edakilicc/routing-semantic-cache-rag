**DUR.** Seçilen X4(0.6), yanlış isabeti azaltıyor ama EM'i artırmıyor: cache + doğrulayıcıya (B2) karşı birleşik EM farkı +0.0 [-1.6; +1.6] puan ve MuSiQue'de EM daha düşük (57.5 / 36.0 / B2 56.4 / 37.2).

Aynı ya da daha yüksek EM'e daha ucuza ulaşan satırlar: **B7** (her zaman Qwen4 + cache) iki veri setinde de seçilen ayardan yüksek EM veriyor (60.9 / 43.7; seçilen 57.5 / 36.0) ve maliyeti C0'ın %16 / 26'i (seçilen 65 / 73); ama yavaş (P95 12.3 / 34.9 s). **B2** aynı birleşik EM'i (46.8) ortalamada daha ucuza veriyor (65.5 / 68.3; seçilen 65.1 / 73.4). HotpotQA'da B6 da daha ucuz ve daha doğru.

Yalnızca validation, yalnızca replay, 0 $. Plan sonuçtan önce commit'lendi (`c5b58a1`).

## K1-K4

| Koşul | Sayı | Sonuç |
|---|---|---|
| K1 sinyal p_hat'ten iyi (AUC >= 0.70, fark > 0) | s1: HotpotQA AUC 0.788, fark +0.204 [+0.121; +0.284]; MuSiQue AUC 0.898, fark +0.285 [+0.220; +0.354]. uyum: HotpotQA AUC 0.767, fark +0.182 [+0.101; +0.259]; MuSiQue AUC 0.829, fark +0.216 [+0.139; +0.295] | geçti |
| K2 yanlış isabet oranı B2 ve B3'ten düşük | seçilen 38.9 / 59.3; B2 44.6 / 60.9; B3 51.9 / 63.6 (%). Birleşik fark B2'ye -3.8 [-6.3; -1.3], B3'e -11.2 [-16.8; -5.9] | geçti |
| K3 EM B2 ve B3'ten düşük değil; B2'ye fark > 0 | seçilen 57.5 / 36.0; B2 56.4 / 37.2; B3 54.8 / 35.5. Birleşik fark B2'ye +0.0 [-1.6; +1.6] | **KALDI** (iki parçası da) |
| K4 birleşik EM B6 ve B8'den yüksek; yanlış isabet B9 aralığının altında | EM: seçilen 46.8, B6 48.0, B8 46.1. Yanlış isabet: seçilen %48.8, B9 [50.9; 53.3] | **KALDI** (B6'yı geçemedi; rastgele kabulden iyi) |

## Sinyal: S'nin cevabı doğru mu?

Train'de seçilen uyum kuralı: normalize eşitlik (`exact`). Val: 300 özgün soru.

| Veri | Sinyal | Train AUC (5 kat) | Val AUC [%95] | p_hat'ten fark [%95] |
|---|---|---|---|---|
| HotpotQA | a) p_hat | 0.572 | 0.584 [0.519; 0.651] | - |
| HotpotQA | b) s0 | 0.707 | 0.696 [0.638; 0.753] | +0.112 [+0.035; +0.188] |
| HotpotQA | c) uyum | 0.771 | 0.767 [0.719; 0.811] | +0.182 [+0.101; +0.259] |
| HotpotQA | d) s1 | 0.811 | 0.788 [0.730; 0.837] | +0.204 [+0.121; +0.284] |
| MuSiQue | a) p_hat | 0.597 | 0.613 [0.543; 0.675] | - |
| MuSiQue | b) s0 | 0.786 | 0.825 [0.776; 0.870] | +0.212 [+0.149; +0.278] |
| MuSiQue | c) uyum | 0.806 | 0.829 [0.778; 0.877] | +0.216 [+0.139; +0.295] |
| MuSiQue | d) s1 | 0.878 | 0.898 [0.858; 0.933] | +0.285 [+0.220; +0.354] |

| Veri | Çift | Uyuşma oranı | P(ilk model doğru, uyuşuyor) | P(ilk model doğru, uyuşmuyor) |
|---|---|---|---|---|
| HotpotQA | S-M | %65.7 | %72.6 | %13.6 |
| HotpotQA | L-M | %73.7 | %68.8 | %19.0 |
| MuSiQue | S-M | %31.7 | %70.5 | %8.8 |
| MuSiQue | L-M | %44.7 | %70.9 | %9.6 |

## Val: HotpotQA

| Ayar | EM | Maliyet (% C0) | P95 (s) | İsabet % | Yayılan hata | Yanlış isabet (oran) | Edit false hit | Kabul % | Arka plan süresi (s) | Zararlı isabet* | Faydalı isabet* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 (C0) | 0.570 | 100.0 | 4.17 | 0.0 | 0 | - | 0 | - | 0.0 |  | |
| B1 (yalnız router) | 0.545 | 67.2 | 3.76 | 0.0 | 0 | - | 0 | - | 0.0 |  | |
| B2 (cache + doğrulayıcı) | 0.564 | 65.5 | 4.01 | 37.6 | 0 | 107 (%44.6) | 10 | 100.0 | 0.0 | 12 | 8 |
| B3 (strong-only) | 0.548 | 56.7 | 3.57 | 11.7 | 0 | 40 (%51.9) | 1 | 26.7 | 0.0 | 3 | 5 |
| B4 (RACA) | 0.543 | 47.5 | 3.57 | 34.0 | 63 | 104 (%48.1) | 10 | 100.0 | 0.0 | 12 | 11 |
| B5 (admit-all) | 0.550 | 44.9 | 3.57 | 37.6 | 74 | 112 (%46.7) | 10 | 100.0 | 0.0 | 13 | 16 |
| B6 (router, M'nin cevabı saklanır) | 0.577 | 59.2 | 3.57 | 37.6 | 94 | 96 (%40.0) | 10 | 99.8 | 6.2 | 12 | 31 |
| B7 (her zaman M + cache) | 0.609 | 15.8 | 12.27 | 37.6 | 94 | 96 (%40.0) | 10 | 99.8 | 0.0 | 11 | 12 |
| B8 (router, L'nin cevabı saklanır) | 0.559 | 85.3 | 3.57 | 37.6 | 0 | 107 (%44.6) | 10 | 100.0 | 2.2 | 9 | 17 |
| B9 (rastgele kabul) | 0.564 | 63.7 | 3.58 | 36.1 | 62.2 | 98.9 (%42.9) | 9.6 | 93.9 | 8.5 | 7.8 | 19.2 |
| X1-R | 0.559 | 70.2 | 3.58 | 27.2 | 32 | 56 (%32.0) | 6 | 61.4 | 6.5 | 2 | 10 |
| X1-L | 0.582 | 91.5 | 4.04 | 30.2 | 0 | 66 (%33.8) | 6 | 67.9 | 6.7 | 2 | 9 |
| X2-R | 0.577 | 85.9 | 3.58 | 34.7 | 50 | 84 (%37.5) | 7 | 85.9 | 7.3 | 4 | 23 |
| X2-L | 0.584 | 97.1 | 4.04 | 34.7 | 0 | 84 (%37.5) | 7 | 85.9 | 7.0 | 5 | 13 |
| X3(0.6) | 0.577 | 79.5 | 3.58 | 34.7 | 50 | 84 (%37.5) | 7 | 86.9 | 8.9 | 5 | 24 |
| X3(0.7) | 0.577 | 84.1 | 3.58 | 34.7 | 50 | 84 (%37.5) | 7 | 85.9 | 7.7 | 4 | 23 |
| X3(0.8) | 0.577 | 85.3 | 3.58 | 34.7 | 50 | 84 (%37.5) | 7 | 85.9 | 7.5 | 4 | 23 |
| X3(0.9) | 0.577 | 85.9 | 3.58 | 34.7 | 50 | 84 (%37.5) | 7 | 85.9 | 7.3 | 4 | 23 |
| **X4(0.6) ← seçilen** | 0.575 | 65.1 | 3.57 | 35.6 | 50 | 89 (%38.9) | 8 | 93.9 | 8.4 | 5 | 23 |
| X4(0.7) | 0.575 | 69.6 | 3.57 | 35.6 | 50 | 89 (%38.9) | 8 | 93.0 | 6.7 | 4 | 22 |
| X4(0.8) | 0.575 | 70.8 | 3.57 | 35.6 | 50 | 89 (%38.9) | 8 | 93.0 | 6.5 | 4 | 22 |
| X4(0.9) | 0.575 | 71.4 | 3.57 | 35.6 | 50 | 89 (%38.9) | 8 | 93.0 | 6.3 | 4 | 22 |
| X0(0.5) | 0.557 | 48.7 | 3.56 | 31.4 | 43 | 82 (%40.6) | 7 | 77.6 | 0.0 | 8 | 15 |
| X0(0.6) | 0.554 | 50.9 | 3.58 | 27.4 | 30 | 69 (%39.4) | 7 | 64.0 | 0.0 | 5 | 10 |
| X0(0.7) | 0.552 | 54.9 | 3.57 | 16.2 | 4 | 44 (%41.5) | 2 | 37.0 | 0.0 | 3 | 7 |
| X0(0.8) | 0.552 | 55.5 | 3.57 | 14.0 | 0 | 40 (%43.5) | 1 | 31.8 | 0.0 | 3 | 7 |

## Val: MuSiQue

| Ayar | EM | Maliyet (% C0) | P95 (s) | İsabet % | Yayılan hata | Yanlış isabet (oran) | Edit false hit | Kabul % | Arka plan süresi (s) | Zararlı isabet* | Faydalı isabet* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 (C0) | 0.359 | 100.0 | 5.19 | 0.0 | 0 | - | 0 | - | 0.0 |  | |
| B1 (yalnız router) | 0.349 | 91.6 | 5.20 | 0.0 | 0 | - | 0 | - | 0.0 |  | |
| B2 (cache + doğrulayıcı) | 0.372 | 68.3 | 5.21 | 33.8 | 0 | 140 (%60.9) | 3 | 99.6 | 0.0 | 10 | 18 |
| B3 (strong-only) | 0.355 | 66.8 | 5.22 | 25.5 | 0 | 110 (%63.6) | 3 | 74.9 | 0.0 | 10 | 14 |
| B4 (RACA) | 0.357 | 65.0 | 5.25 | 30.6 | 21 | 130 (%62.5) | 3 | 99.8 | 0.0 | 11 | 16 |
| B5 (admit-all) | 0.350 | 62.2 | 5.23 | 33.8 | 41 | 147 (%63.9) | 3 | 99.8 | 0.0 | 15 | 16 |
| B6 (router, M'nin cevabı saklanır) | 0.382 | 87.3 | 5.23 | 33.6 | 123 | 127 (%55.5) | 3 | 99.6 | 14.6 | 18 | 38 |
| B7 (her zaman M + cache) | 0.437 | 26.0 | 34.91 | 33.6 | 123 | 127 (%55.5) | 3 | 99.6 | 0.0 | 21 | 9 |
| B8 (router, L'nin cevabı saklanır) | 0.362 | 73.5 | 5.23 | 33.8 | 0 | 140 (%60.9) | 3 | 99.6 | 2.8 | 12 | 20 |
| B9 (rastgele kabul) | 0.358 | 72.1 | 5.23 | 32.4 | 34.5 | 136.3 (%61.8) | 3.0 | 94.1 | 12.6 | 13.5 | 19.1 |
| X1-R | 0.362 | 112.7 | 5.22 | 16.5 | 14 | 40 (%36.4) | 4 | 35.4 | 15.3 | 3 | 11 |
| X1-L | 0.376 | 119.4 | 5.21 | 17.2 | 0 | 39 (%33.9) | 4 | 35.9 | 15.4 | 3 | 13 |
| X2-R | 0.386 | 137.0 | 5.23 | 21.4 | 20 | 51 (%35.4) | 4 | 53.1 | 17.1 | 3 | 25 |
| X2-L | 0.394 | 138.8 | 5.23 | 21.4 | 5 | 51 (%35.4) | 4 | 53.1 | 17.0 | 3 | 24 |
| X3(0.6) | 0.382 | 135.5 | 5.23 | 21.6 | 23 | 54 (%37.2) | 4 | 53.6 | 17.9 | 5 | 25 |
| X3(0.7) | 0.382 | 136.1 | 5.23 | 21.6 | 23 | 54 (%37.2) | 4 | 53.4 | 17.6 | 5 | 25 |
| X3(0.8) | 0.386 | 136.8 | 5.23 | 21.4 | 20 | 51 (%35.4) | 4 | 53.3 | 17.2 | 3 | 25 |
| X3(0.9) | 0.386 | 137.0 | 5.23 | 21.4 | 20 | 51 (%35.4) | 4 | 53.1 | 17.1 | 3 | 25 |
| **X4(0.6) ← seçilen** | 0.360 | 73.4 | 5.23 | 31.7 | 20 | 128 (%59.3) | 3 | 94.3 | 12.5 | 13 | 20 |
| X4(0.7) | 0.360 | 74.0 | 5.23 | 31.7 | 20 | 128 (%59.3) | 3 | 94.1 | 11.2 | 13 | 20 |
| X4(0.8) | 0.364 | 74.7 | 5.23 | 31.6 | 17 | 125 (%58.1) | 3 | 93.9 | 10.2 | 11 | 20 |
| X4(0.9) | 0.364 | 74.9 | 5.23 | 31.6 | 17 | 125 (%58.1) | 3 | 93.6 | 10.0 | 11 | 20 |
| X0(0.5) | 0.352 | 65.0 | 5.23 | 30.4 | 19 | 128 (%61.8) | 3 | 88.5 | 0.0 | 14 | 16 |
| X0(0.6) | 0.354 | 65.5 | 5.22 | 29.3 | 12 | 121 (%60.8) | 3 | 85.0 | 0.0 | 13 | 16 |
| X0(0.7) | 0.352 | 66.3 | 5.22 | 27.4 | 9 | 119 (%64.0) | 3 | 80.4 | 0.0 | 13 | 15 |
| X0(0.8) | 0.355 | 66.8 | 5.22 | 25.7 | 1 | 111 (%63.8) | 3 | 76.2 | 0.0 | 10 | 14 |

\* Yalnızca bilgi için; seçimde ve kararda kullanılmadı. Zararlı: cache cevabı yanlış, aynı sistemin cache'siz vereceği kayıtlı cevap doğru. Faydalı: tersi. **B0 ve B1 boş: bu satırlarda cache yok, isabet olmaz.** Karşılaştırılan cache'siz cevap: R1'li satırlarda R1'in seçtiği model, B2 ve -L satırlarında L, B7'de M; bu yüzden sayılar farklı sunum biçimleri arasında doğrudan kıyaslanmaz. B9, 200 tekrarın ortalamasıdır.

Uygun olanlar: X4(0.6), X4(0.7), X4(0.8), X4(0.9), X0(0.5), X0(0.6), X0(0.7), X0(0.8). X1, X2 ve X3'ün hepsi MuSiQue'de C0'dan pahalı olduğu için elendi. Uygunluk aranmasaydı da en yüksek ortalama EM 48.9 olurdu (X2-L); B6'nın ortalaması 48.0, B7'nin 52.3.

## Seçilen ayarın farkları (birleşik, %95)

| Karşı | EM (puan) | Yanlış isabet oranı (puan) | Maliyet (C0 %'si, puan) |
|---|---|---|---|
| B0 | +0.3 [-1.5; +2.3] | - | -30.7 [-34.3; -26.9] |
| B1 | +2.1 [+0.7; +3.6] | - | -10.3 [-14.4; -6.0] |
| B2 | +0.0 [-1.6; +1.6] | -3.8 [-6.3; -1.3] | +2.4 [-0.3; +5.0] |
| B3 | +1.6 [+0.6; +2.6] | -11.2 [-16.8; -5.9] | +7.5 [+4.6; +10.6] |
| B4 | +1.8 [+0.7; +3.0] | -6.4 [-9.8; -3.4] | +12.9 [+9.8; +16.1] |
| B5 | +1.8 [+0.7; +3.0] | -6.3 [-9.4; -3.5] | +15.6 [+12.4; +18.8] |
| B6 | -1.2 [-3.1; +0.8] | +1.2 [-4.0; +6.4] | -4.2 [-7.5; -1.0] |
| B7 | -5.5 [-8.9; -2.1] | +1.2 [-4.0; +6.4] | +48.3 [+44.4; +52.2] |
| B8 | +0.8 [-0.1; +1.7] | -3.8 [-6.3; -1.3] | -10.0 [-12.6; -7.5] |

## Gecikmeli yazma (seçilen ayar)

| Veri | Gecikme (öğe) | EM | Maliyet (% C0) | İsabet % | Yanlış isabet (oran) | Zararlı* | Faydalı* |
|---|---|---|---|---|---|---|---|
| HotpotQA | 0 | 0.575 | 65.1 | 35.6 | 89 (%38.9) | 5 | 23 |
| HotpotQA | 5 | 0.574 | 66.8 | 34.9 | 87 (%38.7) | 5 | 22 |
| HotpotQA | 20 | 0.570 | 70.2 | 31.3 | 76 (%37.4) | 5 | 20 |
| MuSiQue | 0 | 0.360 | 73.4 | 31.7 | 128 (%59.3) | 13 | 20 |
| MuSiQue | 5 | 0.362 | 74.2 | 30.9 | 124 (%59.0) | 11 | 19 |
| MuSiQue | 20 | 0.357 | 76.3 | 28.7 | 120 (%61.5) | 11 | 16 |

## Uygulanamayan ya da yorumlanan maddeler

Uygulanamayan madde yok. Yorumlar sonuçtan önce PLAN_RACAX.md'ye yazıldı; önemlileri:
- Yanlış isabet oranının paydası altın cevaplı isabetler (edit'lerin doğru cevabı tanımsız). Bütün isabetlere bölününce de iki veri setinde B2 ve B3'ten düşük (evet); aralıklar yalnızca ilk paydayla hesaplandı.
- "Birleşik", iki veri setinin öğelerinin havuzu; bootstrap grupları her veri setinin içinde çekildi.
- "Gösterilen destek paragrafı sayısı" = cevabın gösterdiği paragraf sayısı; ortak paragraf oranı = Jaccard.
- Yayılan hatada küçük model = S ya da M. Hakem yalnızca M ile uyuşursa M'nin cevabı saklanır.
- Birim testleri `tests/` yerine `src/analysis/racax_tests.py` içinde (yalnızca `racax_*` dosyalarına izin vardı).
- Maliyet farkının aralığında C0'ın ortalama maliyeti sabit tutuldu; karar kuralında kullanılmıyor.
- Ana kayıt dosyalarında val ve test satırları birlikte; test satırları JSON'a çevrilmeden atlandı.
- s0/s1 train'in tamamında eğitildi, val'deki seçim ve değerlendirme aynı 300 soru grubunda: seçilen ayarın sayıları biraz iyimser olabilir.

Birim testleri 16/16 geçti. B3, B4, B5 (ve B0-B2) yeni kodla kayıtlı sayıların aynısını verdi. Eksik doğrulayıcı kararı 0. Örnekler: `results/racax_ornekler.csv`.
