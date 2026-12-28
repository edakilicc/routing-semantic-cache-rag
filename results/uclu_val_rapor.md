**DUR.** Kusursuz tahminle kazanç büyük olurdu, ama eldeki tahminler bunu yakalayacak kadar iyi değil: seçilen K1(0.0), B2'den birleşik -1.2 [-3.1; +0.7] puan EM farkıyla geride ve daha ucuz da değil.

K1-K3'ün 15 ayarının hiçbiri B2'nin ortalama EM'ine (46.8) ulaşmıyor; en yükseği K2(0.0), 46.0.

Yalnızca validation, 0 $. Plan sonuçtan önce commit'lendi (`635329b`); Hızlı Qwen4 sonucu ayarları ve kuralı değiştirmedi.

| Koşul | Değer | Sağlanıyor mu |
|---|---|---|
| Doğruluk: EM iki sette de B2 ve B5'ten düşük değil | 55.4 / 35.9; B2 56.4 / 37.2; B5 55.0 / 35.0 | **hayır** |
| Doğruluk: B2'ye birleşik EM farkı > 0 | -1.2 [-3.1; +0.7] | **hayır** |
| Doğruluk: maliyet iki sette de B2'den yüksek değil | 58.4 / 78.5; B2 65.5 / 68.3 | **hayır** |
| Maliyet: EM farkının alt sınırı > -2 | -3.1 | **hayır** |
| Maliyet: ortalama en az 10 puan ucuz | 68.5, B2 66.9 | **hayır** |
| Maliyet: ortalama EM B5'ten en az 1 puan yüksek | 45.6, B5 45.0 | **hayır** |
| K3 seçildiyse K0'ı geçmeli | seçilen K1 | uygulanmıyor |

## Tavan (altın cevabı kullanan, açgözlü; gerçekte kurulamaz)

İkili değerler HotpotQA / MuSiQue.

| Satır | EM | Maliyet (% C0) | P95 (s) | İsabet % | S payı % | L payı % | Yanlış isabet | Edit false hit |
|---|---|---|---|---|---|---|---|---|
| C0 | 0.570 / 0.359 | 100.0 / 100.0 | 4.17 / 5.19 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0 / 0 | 0 / 0 |
| router (R1) | 0.545 / 0.349 | 67.2 / 91.6 | 3.76 / 5.20 | 0.0 / 0.0 | 68.4 / 20.0 | 31.6 / 80.0 | 0 / 0 | 0 / 0 |
| B2 cache + doğrulayıcı | 0.564 / 0.372 | 65.5 / 68.3 | 4.01 / 5.21 | 37.6 / 33.8 | 0.0 / 0.0 | 62.4 / 66.2 | 107 / 140 | 10 / 3 |
| B3 strong-only | 0.548 / 0.355 | 56.7 / 66.8 | 3.57 / 5.22 | 11.7 / 25.5 | 64.7 / 18.6 | 23.6 / 55.9 | 40 / 110 | 1 / 3 |
| B4 RACA | 0.543 / 0.357 | 47.5 / 65.0 | 3.57 / 5.25 | 34.0 / 30.6 | 42.4 / 13.5 | 23.6 / 55.9 | 104 / 130 | 10 / 3 |
| B5 admit-all | 0.550 / 0.350 | 44.9 / 62.2 | 3.57 / 5.23 | 37.6 / 33.8 | 42.0 / 12.9 | 20.5 / 53.3 | 112 / 147 | 10 / 3 |
| T1 kusursuz yeniden kullanım | 0.574 / 0.377 | 47.1 / 64.0 | 3.79 / 5.26 | 34.6 / 31.4 | 44.5 / 13.6 | 20.9 / 54.9 | 98 / 131 | 0 / 0 |
| T2 kusursuz model seçimi | 0.614 / 0.433 | 38.3 / 42.9 | 3.34 / 4.25 | 37.6 / 33.8 | 53.8 / 47.1 | 8.6 / 19.1 | 97 / 123 | 10 / 3 |
| T3 ikisi birden | 0.635 / 0.460 | 41.0 / 44.6 | 3.57 / 4.32 | 34.7 / 30.9 | 55.8 / 49.0 | 9.5 / 20.1 | 84 / 107 | 0 / 0 |
| T4 kusursuz kabul | 0.574 / 0.377 | 56.2 / 81.7 | 3.58 / 5.23 | 20.8 / 13.0 | 53.5 / 16.8 | 25.7 / 70.1 | 0 / 0 | 6 / 2 |

- Durma koşulu sağlanmadı: T3, B2'ye göre +8.0 puan EM, +24.1 puan maliyet tasarrufu (iki set ortalaması).
- T1 tek başına (B5'e göre) +2.5 puan EM, -2.0 puan maliyet tasarrufu; T2 +7.3 puan EM, +12.9 puan maliyet tasarrufu; T4 +2.5 puan EM, -15.4 puan maliyet tasarrufu. İkisi de plandaki "önemsiz" eşiğinin üstünde.
- Asıl potansiyel model seçiminde (T2), yeniden kullanımda değil (T1).

## Tahmin kalitesi (kat dışı)

| Tahmin | Veri | n | Pozitif | AUC [%95] | Brier [%95] | Sabit oranla Brier |
|---|---|---|---|---|---|---|
| pS | HotpotQA | 598 | 313 | 0.606 [0.547; 0.665] | 0.241 [0.234; 0.249] | 0.249 |
| pS | MuSiQue | 591 | 171 | 0.620 [0.550; 0.684] | 0.201 [0.184; 0.219] | 0.206 |
| pS | birleşik | 1189 | 484 | 0.675 [0.633; 0.715] | 0.221 [0.211; 0.230] | 0.241 |
| pL | HotpotQA | 598 | 341 | 0.536 [0.477; 0.597] | 0.247 [0.234; 0.260] | 0.245 |
| pL | MuSiQue | 591 | 212 | 0.612 [0.544; 0.675] | 0.223 [0.205; 0.241] | 0.230 |
| pL | birleşik | 1189 | 553 | 0.632 [0.588; 0.678] | 0.235 [0.224; 0.245] | 0.249 |
| pC | HotpotQA | 250 | 128 | 0.524 [0.430; 0.613] | 0.258 [0.241; 0.275] | 0.250 |
| pC | MuSiQue | 233 | 82 | 0.645 [0.545; 0.743] | 0.217 [0.191; 0.246] | 0.228 |
| pC | birleşik | 483 | 210 | 0.616 [0.551; 0.678] | 0.238 [0.222; 0.255] | 0.246 |
| pL-pS (L doğru, S yanlış) | HotpotQA | 598 | 55 | 0.424 [0.322; 0.523] | - | - |
| pL-pS (L doğru, S yanlış) | MuSiQue | 591 | 79 | 0.545 [0.467; 0.618] | - | - |
| pL-pS (L doğru, S yanlış) | birleşik | 1189 | 134 | 0.480 [0.419; 0.539] | - | - |

- "L doğru, S yanlış" olayı ayırt edilemiyor: birleşik AUC 0.48 (rastgele 0.50). T2'nin gösterdiği kazanç bu yüzden yakalanamıyor.
- pC HotpotQA'da rastgeleye yakın (0.52); Brier'i sabit tahminden iyi değil.
- Birleşik AUC'ler veri setleri arası zorluk farkını da içerir, bu yüzden pS ve pL'de veri seti içi değerlerden yüksek.

Kalibrasyon (5 eşit aralık; boş kutular yazılmadı):

| Tahmin | Veri | Kutu | n | Ort. tahmin | Gerçek oran |
|---|---|---|---|---|---|
| pS | HotpotQA | 0.2-0.4 | 10 | 0.33 | 0.30 |
| pS | HotpotQA | 0.4-0.6 | 466 | 0.51 | 0.48 |
| pS | HotpotQA | 0.6-0.8 | 122 | 0.64 | 0.70 |
| pS | MuSiQue | 0.0-0.2 | 34 | 0.17 | 0.18 |
| pS | MuSiQue | 0.2-0.4 | 419 | 0.31 | 0.27 |
| pS | MuSiQue | 0.4-0.6 | 138 | 0.44 | 0.38 |
| pS | birleşik | 0.0-0.2 | 34 | 0.17 | 0.18 |
| pS | birleşik | 0.2-0.4 | 429 | 0.31 | 0.27 |
| pS | birleşik | 0.4-0.6 | 604 | 0.50 | 0.46 |
| pS | birleşik | 0.6-0.8 | 122 | 0.64 | 0.70 |
| pL | HotpotQA | 0.2-0.4 | 24 | 0.36 | 0.58 |
| pL | HotpotQA | 0.4-0.6 | 395 | 0.52 | 0.52 |
| pL | HotpotQA | 0.6-0.8 | 166 | 0.69 | 0.68 |
| pL | HotpotQA | 0.8-1.0 | 13 | 0.83 | 0.69 |
| pL | MuSiQue | 0.0-0.2 | 20 | 0.16 | 0.25 |
| pL | MuSiQue | 0.2-0.4 | 361 | 0.31 | 0.31 |
| pL | MuSiQue | 0.4-0.6 | 210 | 0.46 | 0.46 |
| pL | birleşik | 0.0-0.2 | 20 | 0.16 | 0.25 |
| pL | birleşik | 0.2-0.4 | 385 | 0.32 | 0.32 |
| pL | birleşik | 0.4-0.6 | 605 | 0.50 | 0.50 |
| pL | birleşik | 0.6-0.8 | 166 | 0.69 | 0.68 |
| pL | birleşik | 0.8-1.0 | 13 | 0.83 | 0.69 |
| pC | HotpotQA | 0.2-0.4 | 30 | 0.33 | 0.47 |
| pC | HotpotQA | 0.4-0.6 | 160 | 0.49 | 0.53 |
| pC | HotpotQA | 0.6-0.8 | 60 | 0.65 | 0.50 |
| pC | MuSiQue | 0.0-0.2 | 23 | 0.18 | 0.30 |
| pC | MuSiQue | 0.2-0.4 | 133 | 0.31 | 0.28 |
| pC | MuSiQue | 0.4-0.6 | 76 | 0.47 | 0.50 |
| pC | MuSiQue | 0.6-0.8 | 1 | 0.60 | 0.00 |
| pC | birleşik | 0.0-0.2 | 23 | 0.18 | 0.30 |
| pC | birleşik | 0.2-0.4 | 163 | 0.31 | 0.31 |
| pC | birleşik | 0.4-0.6 | 236 | 0.48 | 0.52 |
| pC | birleşik | 0.6-0.8 | 61 | 0.65 | 0.49 |

## Val: HotpotQA

| Ayar | EM | F1 | Maliyet (% C0) | Ort. süre (s) | P95 (s) | İsabet % | S / L payı % | Yanlış isabet (oran) | Zararlı | Faydalı | Edit false hit | Atlanan aday | Elenen zararlı / faydalı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 0.570 | 0.717 | 100.0 | 2.14 | 4.17 | 0.0 | 0 / 100 | - | |  | 0 | | |
| router (R1) | 0.545 | 0.688 | 67.2 | 1.93 | 3.76 | 0.0 | 68 / 32 | - | |  | 0 | | |
| B2 cache + doğrulayıcı | 0.564 | 0.710 | 65.5 | 1.71 | 4.01 | 37.6 | 0 / 62 | 107 (%44.6) | 9 | 17 | 10 | | |
| B3 strong-only | 0.548 | 0.696 | 56.7 | 1.80 | 3.57 | 11.7 | 65 / 24 | 40 (%51.9) | 3 | 5 | 1 | | |
| B4 RACA | 0.543 | 0.694 | 47.5 | 1.63 | 3.57 | 34.0 | 42 / 24 | 104 (%48.1) | 12 | 11 | 10 | | |
| B5 admit-all | 0.550 | 0.700 | 44.9 | 1.55 | 3.57 | 37.6 | 42 / 20 | 112 (%46.7) | 13 | 16 | 10 | | |
| **K1(0.0) ← seçilen** | 0.554 | 0.699 | 58.4 | 1.98 | 3.98 | 18.0 | 57 / 25 | 48 (%41.4) | 2 | 7 | 4 | 134 | 11 / 9 |
| K1(0.05) | 0.554 | 0.700 | 56.1 | 1.92 | 3.89 | 20.8 | 56 / 23 | 55 (%41.4) | 3 | 8 | 5 | 116 | 10 / 8 |
| K1(0.1) | 0.550 | 0.696 | 53.5 | 1.86 | 3.85 | 23.3 | 54 / 22 | 66 (%44.6) | 6 | 9 | 7 | 98 | 7 / 7 |
| K1(0.2) | 0.555 | 0.701 | 49.7 | 1.76 | 3.83 | 29.3 | 50 / 20 | 84 (%45.4) | 7 | 13 | 10 | 56 | 5 / 4 |
| K1(0.4) | 0.547 | 0.697 | 46.3 | 1.64 | 3.79 | 35.8 | 44 / 20 | 108 (%47.2) | 13 | 14 | 9 | 12 | 0 / 2 |
| K2(0.0) | 0.547 | 0.694 | 57.1 | 1.68 | 3.88 | 37.6 | 15 / 47 | 112 (%46.7) | 13 | 16 | 10 | 0 | 0 / 0 |
| K2(0.05) | 0.533 | 0.682 | 52.0 | 1.64 | 3.80 | 37.6 | 26 / 37 | 114 (%47.5) | 13 | 14 | 10 | 0 | 0 / 0 |
| K2(0.1) | 0.528 | 0.682 | 45.6 | 1.57 | 3.74 | 37.6 | 39 / 23 | 116 (%48.3) | 15 | 14 | 10 | 0 | 0 / 0 |
| K2(0.2) | 0.537 | 0.687 | 36.6 | 1.48 | 3.51 | 37.6 | 56 / 6 | 112 (%46.7) | 14 | 17 | 10 | 0 | 0 / 0 |
| K2(0.4) | 0.530 | 0.679 | 33.0 | 1.44 | 3.31 | 37.6 | 62 / 0 | 116 (%48.3) | 16 | 15 | 10 | 0 | 0 / 0 |
| K3(0.0) | 0.559 | 0.705 | 74.0 | 2.09 | 4.20 | 19.5 | 19 / 61 | 53 (%42.7) | 4 | 6 | 6 | 122 | 7 / 10 |
| K3(0.05) | 0.542 | 0.691 | 64.7 | 1.97 | 3.97 | 22.7 | 32 / 45 | 62 (%43.1) | 4 | 9 | 7 | 100 | 8 / 5 |
| K3(0.1) | 0.530 | 0.683 | 55.6 | 1.89 | 3.88 | 22.9 | 50 / 27 | 64 (%45.1) | 5 | 7 | 10 | 99 | 9 / 8 |
| K3(0.2) | 0.547 | 0.694 | 42.5 | 1.71 | 3.71 | 28.0 | 65 / 7 | 75 (%42.4) | 5 | 16 | 9 | 65 | 7 / 2 |
| K3(0.4) | 0.527 | 0.676 | 35.0 | 1.56 | 3.42 | 34.3 | 66 / 0 | 103 (%47.0) | 14 | 13 | 9 | 22 | 2 / 2 |
| K0(0.0) | 0.557 | 0.704 | 83.4 | 2.27 | 4.29 | 7.2 | 20 / 73 | 23 (%50.0) | 4 | 4 | 2 | 206 | 9 / 12 |
| K0(0.05) | 0.538 | 0.689 | 67.2 | 2.01 | 4.11 | 19.7 | 30 / 50 | 69 (%53.9) | 7 | 10 | 3 | 121 | 6 / 4 |
| K0(0.1) | 0.538 | 0.692 | 54.8 | 1.82 | 3.88 | 26.2 | 42 / 31 | 90 (%52.9) | 10 | 12 | 4 | 77 | 4 / 3 |
| K0(0.2) | 0.540 | 0.691 | 40.0 | 1.61 | 3.61 | 31.9 | 60 / 8 | 101 (%48.6) | 12 | 15 | 4 | 38 | 1 / 2 |
| K0(0.4) | 0.530 | 0.679 | 33.0 | 1.48 | 3.31 | 37.6 | 62 / 0 | 116 (%48.3) | 16 | 15 | 10 | 0 | 0 / 0 |

## Val: MuSiQue

| Ayar | EM | F1 | Maliyet (% C0) | Ort. süre (s) | P95 (s) | İsabet % | S / L payı % | Yanlış isabet (oran) | Zararlı | Faydalı | Edit false hit | Atlanan aday | Elenen zararlı / faydalı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 0.359 | 0.468 | 100.0 | 2.79 | 5.19 | 0.0 | 0 / 100 | - | |  | 0 | | |
| router (R1) | 0.349 | 0.457 | 91.6 | 2.79 | 5.20 | 0.0 | 20 / 80 | - | |  | 0 | | |
| B2 cache + doğrulayıcı | 0.372 | 0.487 | 68.3 | 2.34 | 5.21 | 33.8 | 0 / 66 | 140 (%60.9) | 12 | 20 | 3 | | |
| B3 strong-only | 0.355 | 0.470 | 66.8 | 2.42 | 5.22 | 25.5 | 19 / 56 | 110 (%63.6) | 10 | 14 | 3 | | |
| B4 RACA | 0.357 | 0.471 | 65.0 | 2.39 | 5.25 | 30.6 | 13 / 56 | 130 (%62.5) | 11 | 16 | 3 | | |
| B5 admit-all | 0.350 | 0.465 | 62.2 | 2.32 | 5.23 | 33.8 | 13 / 53 | 147 (%63.9) | 15 | 16 | 3 | | |
| **K1(0.0) ← seçilen** | 0.359 | 0.469 | 78.5 | 2.78 | 5.30 | 16.7 | 17 / 66 | 66 (%58.9) | 5 | 11 | 3 | 119 | 9 / 5 |
| K1(0.05) | 0.357 | 0.467 | 72.6 | 2.63 | 5.26 | 22.5 | 16 / 61 | 92 (%60.5) | 9 | 14 | 3 | 78 | 5 / 2 |
| K1(0.1) | 0.354 | 0.463 | 68.4 | 2.53 | 5.25 | 26.7 | 16 / 57 | 115 (%63.5) | 12 | 15 | 3 | 49 | 3 / 1 |
| K1(0.2) | 0.352 | 0.467 | 64.1 | 2.42 | 5.23 | 31.0 | 15 / 54 | 135 (%64.0) | 13 | 15 | 3 | 19 | 2 / 1 |
| K1(0.4) | 0.350 | 0.466 | 62.5 | 2.38 | 5.23 | 32.9 | 14 / 53 | 144 (%64.3) | 14 | 15 | 3 | 6 | 1 / 1 |
| K2(0.0) | 0.372 | 0.472 | 61.3 | 2.29 | 5.11 | 33.8 | 12 / 54 | 138 (%60.0) | 13 | 23 | 3 | 0 | 0 / 0 |
| K2(0.05) | 0.349 | 0.453 | 48.6 | 2.16 | 4.47 | 33.8 | 35 / 31 | 141 (%61.3) | 15 | 22 | 3 | 0 | 0 / 0 |
| K2(0.1) | 0.306 | 0.415 | 40.0 | 2.06 | 4.21 | 33.8 | 52 / 14 | 156 (%67.8) | 26 | 18 | 3 | 0 | 0 / 0 |
| K2(0.2) | 0.291 | 0.395 | 34.4 | 1.98 | 3.91 | 33.8 | 62 / 4 | 160 (%69.6) | 32 | 20 | 3 | 0 | 0 / 0 |
| K2(0.4) | 0.289 | 0.396 | 32.6 | 1.96 | 3.89 | 33.8 | 66 / 0 | 158 (%68.7) | 32 | 22 | 3 | 0 | 0 / 0 |
| K3(0.0) | 0.359 | 0.460 | 77.2 | 2.75 | 5.12 | 16.2 | 17 / 67 | 59 (%54.6) | 2 | 13 | 4 | 123 | 11 / 10 |
| K3(0.05) | 0.343 | 0.447 | 59.8 | 2.55 | 4.64 | 17.4 | 47 / 36 | 67 (%57.3) | 4 | 15 | 3 | 115 | 11 / 7 |
| K3(0.1) | 0.303 | 0.408 | 48.3 | 2.41 | 4.46 | 19.1 | 65 / 16 | 86 (%66.7) | 13 | 11 | 3 | 101 | 13 / 7 |
| K3(0.2) | 0.294 | 0.400 | 38.6 | 2.21 | 4.16 | 24.9 | 71 / 4 | 117 (%69.2) | 23 | 18 | 3 | 62 | 10 / 2 |
| K3(0.4) | 0.288 | 0.396 | 33.7 | 2.05 | 3.90 | 31.4 | 69 / 0 | 150 (%70.1) | 30 | 21 | 3 | 16 | 2 / 1 |
| K0(0.0) | 0.360 | 0.461 | 76.0 | 2.70 | 5.12 | 15.5 | 15 / 69 | 72 (%68.6) | 6 | 9 | 2 | 126 | 9 / 13 |
| K0(0.05) | 0.335 | 0.441 | 57.4 | 2.46 | 4.60 | 20.4 | 42 / 38 | 92 (%66.2) | 11 | 14 | 2 | 92 | 5 / 8 |
| K0(0.1) | 0.310 | 0.417 | 43.5 | 2.22 | 4.35 | 26.7 | 57 / 16 | 126 (%69.6) | 22 | 16 | 3 | 49 | 4 / 2 |
| K0(0.2) | 0.289 | 0.394 | 35.3 | 2.06 | 3.92 | 30.9 | 65 / 4 | 149 (%71.0) | 32 | 19 | 3 | 20 | 0 / 1 |
| K0(0.4) | 0.289 | 0.396 | 32.6 | 1.99 | 3.89 | 33.8 | 66 / 0 | 158 (%68.7) | 32 | 22 | 3 | 0 | 0 / 0 |

Zararlı isabet: cache yanlış, R1'in seçtiği modelin kayıtlı cevabı doğru; faydalı: tersi. C0 ve router'da cache yok, bu yüzden boş. Bu tanım B2'yi de R1'e göre ölçer; RACA-X raporundaki B2 satırı L'ye göreydi, sayılar bu yüzden farklı.

Uygun olanlar: K1(0.0), K1(0.05), K1(0.2), K3(0.0). K2(0.0)'ın ortalama EM'i daha yüksek (46.0) ama HotpotQA'da C0 - 2 puan sınırının altında kaldığı için elendi; uygun sayılsaydı da B2'nin EM'ine ulaşmıyor.
K3, aynı lambda'lı K0 kontrolünü 5 lambda'nın 2'sinde geçiyor; lambda 0'da ikisi eşit (45.86 / 45.86).

## Seçilen ayarın farkları (birleşik, %95)

| Karşı | EM (puan) | Yanlış isabet oranı (puan) | Maliyet (C0 %'si, puan) |
|---|---|---|---|
| C0 | -0.8 [-2.7; +1.0] | - | -31.3 [-34.0; -28.7] |
| router (R1) | +0.9 [+0.0; +1.9] | - | -10.9 [-12.9; -9.0] |
| B2 cache + doğrulayıcı | -1.2 [-3.1; +0.7] | -2.6 [-8.3; +3.6] | +1.8 [-1.2; +4.7] |
| B3 strong-only | +0.4 [-0.3; +1.2] | -10.0 [-17.1; -3.0] | +6.8 [+4.7; +8.9] |
| B4 RACA | +0.6 [-0.4; +1.6] | -5.2 [-10.8; +0.7] | +12.2 [+10.1; +14.3] |
| B5 admit-all | +0.6 [-0.4; +1.8] | -5.1 [-10.9; +0.8] | +15.0 [+12.8; +17.1] |

Bootstrap tahminleri yeniden eğitmiyor; aralıklar bu yüzden dar kalabilir.

## Uygulanamayan ya da yorumlanan maddeler

Uygulanamayan madde yok. Yorumlar sonuçtan önce PLAN_UCLU.md'ye yazıldı; önemlileri:
- T1 ve T3'te edit, cache'i kullanmaz (adayı her zaman başka gruptan, yani yanlış sayılıyor). Edit cache'i kullansaydı da durma kararı aynıydı.
- T4'te edit cevapları saklanmaz (doğruluğu bilinmiyor).
- T1 / T2'nin tek başına kazancı B5'e göre ölçüldü.
- pL veri seti başına ayrı eğitildi; pC'de hem gelen sorunun hem kayıt sahibinin katı dışlandı.
- K0'ın sabiti veri seti başına ayrı.
- Karar süresi (R1, Qwen4 R1, yerel arama, regresyon) gecikmeye eklendi; ortalama 93 / 100 ms.

Kontroller: (f)'nin val satırları birebir üretildi; birim testleri 6/6 geçti; eksik doğrulayıcı kararı 0. Örnekler (10 dogru_atlanan, 10 yanlis_atlanan): `results/uclu_ornekler.csv`.
