# Test sonuçları (PLAN.md karar 27)

Üretildi: `python -m src.evaluate_test report` (dosyalardan; sayılar elle yazılmadı). Eşikler `config.yaml` `thresholds` (LOCKED, yalnızca val'de seçildi); testte grid ya da seçim yok.

**Tanımlar.** EM/F1: akıştaki altın cevaplı öğelerin ortalaması. ΔEM: aynı öğelerde C0'a göre fark (eşleştirilmiş). Maliyet: soru başına ortalama, m$ (tüm öğeler; Groq liste fiyatı; hit = 0; post-hoc doğrulayıcı çağrısı dahil). P95: öğe gecikmelerinin 95. yüzdeliği, s (başarılı istek süresi + ölçülen gömme/varlık/lookup/router yükü; karar 18 geçersizleri hariç). Hit oranı: hit / lookup. False hit: hit kaydının niyet grubu sorununkinden farklı. Düzenleme false hit: cache'ten servis edilen düzenleme / düzenleme. Yayılan hata: aynı niyet grubundan, küçük modelin ürettiği kaydın yanlış (EM = 0) cevabının servis edilmesi (sayı ve altınlı öğeye oran).

**%95 GA.** EM, F1, ΔEM, maliyet, P95, hit oranı: niyet grubuna göre küme bootstrap (özgün + parafrazları bir küme, her düzenleme ayrı; 2000 tekrar, seed 42, yüzdelik). False hit, düzenleme false hit, yayılan hata oranı: Wilson (öğeler bağımsız varsayıldı). Rastgele router: 1000 çekilişin ortalaması; aralık çekilişlerin 2,5–97,5. yüzdelikleri (yalnızca routing rastgeleliği, örnekleme belirsizliği değil). Oracle dağıtılamaz bir üst sınırdır.

## hotpotqa: test akışı

Öğe 312 (original 190, paraphrase 112, edit 10), altınlı 302, niyet grubu (bootstrap kümesi) 200.

| konf. | EM [GA] | ΔEM vs C0 [GA] | F1 [GA] | maliyet m$/soru [GA] | P95 s [GA] | küçük model payı |
|---|---|---|---|---|---|---|
| C0 | 0.530 [0.457; 0.606] | 0.000 [0.000; 0.000] | 0.678 [0.621; 0.736] | 0.915 [0.845; 0.991] | 3.40 [3.06; 3.85] | 0.000 |
| C1 | 0.510 [0.439; 0.587] | -0.020 [-0.051; 0.004] | 0.660 [0.602; 0.720] | 0.793 [0.729; 0.864] | 3.54 [3.19; 4.01] | 0.269 |
| C2 | 0.533 [0.458; 0.617] | 0.003 [-0.027; 0.033] | 0.681 [0.618; 0.744] | 0.610 [0.546; 0.690] | 3.23 [3.01; 3.53] | 0.000 |
| C3 | 0.523 [0.446; 0.600] | -0.007 [-0.059; 0.047] | 0.665 [0.600; 0.729] | 0.513 [0.454; 0.586] | 3.30 [3.12; 3.79] | 0.224 |
| C4 | 0.526 [0.452; 0.604] | -0.003 [-0.046; 0.038] | 0.669 [0.606; 0.732] | 0.535 [0.476; 0.605] | 3.30 [3.12; 3.79] | 0.224 |
| C4_strong_admission | 0.513 [0.439; 0.591] | -0.017 [-0.054; 0.020] | 0.665 [0.601; 0.729] | 0.559 [0.502; 0.631] | 3.54 [3.18; 3.89] | 0.202 |
| C5 | 0.523 [0.451; 0.597] | -0.007 [-0.028; 0.016] | 0.670 [0.610; 0.728] | 1.246 [1.147; 1.352] | 6.18 [5.70; 6.76] | 0.167 |
| small_only | 0.487 [0.414; 0.563] | -0.043 [-0.100; 0.014] | 0.623 [0.559; 0.689] | 0.449 [0.416; 0.485] | 3.44 [2.89; 3.71] | 1.000 |
| oracle | 0.603 [0.528; 0.676] | 0.073 [0.041; 0.107] | 0.724 [0.665; 0.780] | 0.693 [0.631; 0.764] | 3.42 [3.05; 3.89] | 0.471 |
| random_same_share_as_C1 | 0.519 [0.497; 0.540] | -0.011 [-0.033; 0.010] | – – | 0.790 [0.766; 0.811] | 3.51 [3.28; 3.72] | 0.269 |

Gecikmesi geçersiz öğe (karar 18), C0: 0.

| konf. | lookup | hit oranı [GA] | hit | false hit [Wilson] | düzenleme false hit [Wilson] | yayılan hata (oran [Wilson]) | RACA atlama | kabul reddi |
|---|---|---|---|---|---|---|---|---|
| C2 | 312 | 0.340 [0.285; 0.385] | 106 | 5/106 [0.020; 0.106] | 5/10 [0.237; 0.763] | 0 (0.000 [0.000; 0.013]) | 0 | 1 |
| C3 | 312 | 0.340 [0.285; 0.385] | 106 | 5/106 [0.020; 0.106] | 5/10 [0.237; 0.763] | 12 (0.040 [0.023; 0.068]) | 0 | 1 |
| C4 | 312 | 0.311 [0.259; 0.354] | 97 | 5/97 [0.022; 0.115] | 5/10 [0.237; 0.763] | 4 (0.013 [0.005; 0.034]) | 9 | 1 |
| C4_strong_admission | 312 | 0.288 [0.232; 0.338] | 90 | 5/90 [0.024; 0.124] | 5/10 [0.237; 0.763] | 0 (0.000 [0.000; 0.013]) | 0 | 64 |

### hotpotqa: τ_adm eğrisi (val ve test; diğer eşikler kilitli; seçim yok)

| bölüm | nokta | yayılan hata [Wilson oran] | EM [GA] | maliyet m$/soru [GA] | hit oranı [GA] | false hit | küçük pay | kabul reddi |
|---|---|---|---|---|---|---|---|---|
| val | C3 (cache_all, locked) | 3 [0.007; 0.059] | 0.590 [0.476; 0.712] | 0.529 [0.444; 0.631] | 0.311 [0.232; 0.373] | 0/46 | 0.270 | 0 |
| val | cache_strong_only | 0 [0.000; 0.026] | 0.569 [0.460; 0.684] | 0.616 [0.530; 0.715] | 0.189 [0.114; 0.259] | 0/28 | 0.358 | 54 |
| val | C4 tau_adm=0.5077 (kilitli C4) | 1 [0.001; 0.038] | 0.583 [0.471; 0.697] | 0.565 [0.479; 0.660] | 0.270 [0.193; 0.337] | 0/40 | 0.277 | 1 |
| val | C4 tau_adm=0.5133 | 1 [0.001; 0.038] | 0.583 [0.471; 0.697] | 0.566 [0.481; 0.660] | 0.264 [0.185; 0.331] | 0/39 | 0.284 | 6 |
| val | C4 tau_adm=0.5192 | 1 [0.001; 0.038] | 0.583 [0.471; 0.697] | 0.581 [0.496; 0.676] | 0.243 [0.167; 0.310] | 0/36 | 0.304 | 12 |
| val | C4 tau_adm=0.5314 | 1 [0.001; 0.038] | 0.583 [0.471; 0.697] | 0.588 [0.501; 0.688] | 0.236 [0.162; 0.304] | 0/35 | 0.311 | 17 |
| val | C4 tau_adm=0.5415 | 1 [0.001; 0.038] | 0.569 [0.460; 0.684] | 0.596 [0.511; 0.693] | 0.223 [0.148; 0.294] | 0/33 | 0.324 | 23 |
| val | C4 tau_adm=0.5504 | 1 [0.001; 0.038] | 0.569 [0.460; 0.684] | 0.599 [0.515; 0.697] | 0.216 [0.138; 0.288] | 0/32 | 0.331 | 29 |
| val | C4 tau_adm=0.5558 | 1 [0.001; 0.038] | 0.569 [0.460; 0.684] | 0.604 [0.519; 0.702] | 0.209 [0.133; 0.281] | 0/31 | 0.338 | 34 |
| val | C4 tau_adm=0.5676 | 0 [0.000; 0.026] | 0.569 [0.460; 0.684] | 0.605 [0.520; 0.704] | 0.203 [0.127; 0.274] | 0/30 | 0.345 | 39 |
| val | C4 tau_adm=0.5867 | 0 [0.000; 0.026] | 0.569 [0.460; 0.684] | 0.605 [0.520; 0.704] | 0.203 [0.127; 0.274] | 0/30 | 0.345 | 42 |
| val | C4 tau_adm=0.6033 | 0 [0.000; 0.026] | 0.569 [0.460; 0.684] | 0.616 [0.530; 0.715] | 0.189 [0.114; 0.259] | 0/28 | 0.358 | 48 |
| val | C4 tau_adm=inf | 0 [0.000; 0.026] | 0.569 [0.460; 0.684] | 0.616 [0.530; 0.715] | 0.189 [0.114; 0.259] | 0/28 | 0.358 | 54 |
| test | C3 (cache_all, locked) | 12 [0.023; 0.068] | 0.523 [0.446; 0.600] | 0.513 [0.454; 0.586] | 0.340 [0.285; 0.385] | 5/106 | 0.224 | 1 |
| test | cache_strong_only | 0 [0.000; 0.013] | 0.520 [0.445; 0.598] | 0.562 [0.506; 0.634] | 0.266 [0.211; 0.314] | 5/83 | 0.269 | 85 |
| test | C4 tau_adm=0.5077 (kilitli C4) | 4 [0.005; 0.034] | 0.526 [0.452; 0.604] | 0.535 [0.476; 0.605] | 0.311 [0.259; 0.354] | 5/97 | 0.224 | 1 |
| test | C4 tau_adm=0.5133 | 4 [0.005; 0.034] | 0.526 [0.452; 0.604] | 0.535 [0.476; 0.605] | 0.311 [0.259; 0.354] | 5/97 | 0.224 | 10 |
| test | C4 tau_adm=0.5192 | 4 [0.005; 0.034] | 0.526 [0.452; 0.604] | 0.538 [0.479; 0.607] | 0.304 [0.252; 0.348] | 5/95 | 0.231 | 18 |
| test | C4 tau_adm=0.5314 | 3 [0.003; 0.029] | 0.523 [0.448; 0.600] | 0.546 [0.491; 0.616] | 0.298 [0.245; 0.342] | 5/93 | 0.237 | 24 |
| test | C4 tau_adm=0.5415 | 2 [0.002; 0.024] | 0.523 [0.448; 0.600] | 0.548 [0.493; 0.618] | 0.295 [0.240; 0.340] | 5/92 | 0.240 | 33 |
| test | C4 tau_adm=0.5504 | 2 [0.002; 0.024] | 0.526 [0.452; 0.605] | 0.547 [0.492; 0.618] | 0.295 [0.240; 0.340] | 5/92 | 0.240 | 40 |
| test | C4 tau_adm=0.5558 | 0 [0.000; 0.013] | 0.523 [0.448; 0.600] | 0.551 [0.495; 0.620] | 0.285 [0.229; 0.331] | 5/89 | 0.250 | 47 |
| test | C4 tau_adm=0.5676 | 0 [0.000; 0.013] | 0.523 [0.448; 0.600] | 0.551 [0.495; 0.620] | 0.285 [0.229; 0.331] | 5/89 | 0.250 | 56 |
| test | C4 tau_adm=0.5867 | 0 [0.000; 0.013] | 0.523 [0.448; 0.600] | 0.559 [0.503; 0.631] | 0.276 [0.219; 0.323] | 5/86 | 0.260 | 66 |
| test | C4 tau_adm=0.6033 | 0 [0.000; 0.013] | 0.520 [0.445; 0.598] | 0.562 [0.506; 0.634] | 0.266 [0.211; 0.314] | 5/83 | 0.269 | 82 |
| test | C4 tau_adm=inf | 0 [0.000; 0.013] | 0.520 [0.445; 0.598] | 0.562 [0.506; 0.634] | 0.266 [0.211; 0.314] | 5/83 | 0.269 | 85 |

### hotpotqa: POST-HOC keşif analizleri (karar 26; kilitli eşiklerde, testte ayrı)

Doğrulayıcı: 158 test çifti (kosinüs ≥ kilitli τ_c), 154 'aynı', 0.0062 $, ort. 322 ms.

| analiz | konf. | EM [GA] | maliyet m$/soru | hit | false hit [Wilson] | düzenleme false hit | yayılan hata | P95 s |
|---|---|---|---|---|---|---|---|---|
| ordinal check (post-hoc) | C2 | 0.533 [0.458; 0.617] | 0.611 | 105 | 5/105 [0.021; 0.107] | 5/10 | 0 | 3.23 |
| ordinal check (post-hoc) | C3 | 0.526 [0.450; 0.605] | 0.515 | 105 | 5/105 [0.021; 0.107] | 5/10 | 11 | 3.30 |
| ordinal check (post-hoc) | C4 | 0.526 [0.452; 0.604] | 0.537 | 96 | 5/96 [0.022; 0.116] | 5/10 | 4 | 3.30 |
| verifier (post-hoc) | C2 | 0.533 [0.458; 0.617] | 0.635 | 104 | 4/104 [0.015; 0.095] | 3/10 | 0 | 3.23 |
| verifier (post-hoc) | C3 | 0.523 [0.446; 0.600] | 0.538 | 104 | 4/104 [0.015; 0.095] | 3/10 | 12 | 3.30 |
| verifier (post-hoc) | C4 | 0.526 [0.452; 0.604] | 0.560 | 95 | 4/95 [0.016; 0.103] | 3/10 | 4 | 3.36 |

## musique: test akışı

Öğe 148 (original 90, paraphrase 53, edit 5), altınlı 143, niyet grubu (bootstrap kümesi) 95.

| konf. | EM [GA] | ΔEM vs C0 [GA] | F1 [GA] | maliyet m$/soru [GA] | P95 s [GA] | küçük model payı |
|---|---|---|---|---|---|---|
| C0 | 0.399 [0.308; 0.497] | 0.000 [0.000; 0.000] | 0.468 [0.373; 0.566] | 1.587 [1.444; 1.734] | 5.09 [4.17; 5.98] | 0.000 |
| C1 | 0.329 [0.237; 0.421] | -0.070 [-0.136; -0.006] | 0.404 [0.314; 0.496] | 0.992 [0.862; 1.142] | 4.55 [3.89; 5.29] | 0.750 |
| C2 | 0.406 [0.315; 0.503] | 0.007 [0.000; 0.022] | 0.475 [0.380; 0.572] | 1.498 [1.364; 1.648] | 4.90 [4.19; 5.95] | 0.000 |
| C3 | 0.315 [0.221; 0.409] | -0.084 [-0.157; -0.014] | 0.393 [0.302; 0.488] | 0.947 [0.816; 1.092] | 4.52 [3.95; 5.24] | 0.703 |
| C4 | 0.315 [0.221; 0.409] | -0.084 [-0.157; -0.014] | 0.393 [0.302; 0.488] | 0.947 [0.816; 1.092] | 4.52 [3.95; 5.24] | 0.703 |
| C4_strong_admission | 0.336 [0.243; 0.431] | -0.063 [-0.131; 0.007] | 0.404 [0.312; 0.499] | 1.048 [0.911; 1.213] | 4.52 [3.95; 5.36] | 0.669 |
| C5 | 0.364 [0.271; 0.464] | -0.035 [-0.109; 0.041] | 0.445 [0.353; 0.541] | 1.403 [1.196; 1.633] | 7.91 [6.93; 8.50] | 0.655 |
| small_only | 0.315 [0.227; 0.411] | -0.084 [-0.161; 0.000] | 0.398 [0.307; 0.493] | 0.765 [0.694; 0.839] | 4.35 [3.86; 5.14] | 1.000 |
| oracle | 0.469 [0.371; 0.569] | 0.070 [0.027; 0.123] | 0.536 [0.443; 0.631] | 1.322 [1.162; 1.486] | 4.82 [4.08; 5.72] | 0.304 |
| random_same_share_as_C1 | 0.335 [0.301; 0.371] | -0.063 [-0.098; -0.028] | – – | 0.971 [0.926; 1.016] | 4.65 [4.22; 5.21] | 0.750 |

Gecikmesi geçersiz öğe (karar 18), C0: 1.

| konf. | lookup | hit oranı [GA] | hit | false hit [Wilson] | düzenleme false hit [Wilson] | yayılan hata (oran [Wilson]) | RACA atlama | kabul reddi |
|---|---|---|---|---|---|---|---|---|
| C2 | 148 | 0.054 [0.021; 0.088] | 8 | 0/8 [0.000; 0.324] | 0/5 [0.000; 0.434] | 0 (0.000 [0.000; 0.026]) | 0 | 0 |
| C3 | 148 | 0.054 [0.021; 0.088] | 8 | 0/8 [0.000; 0.324] | 0/5 [0.000; 0.434] | 6 (0.042 [0.019; 0.089]) | 0 | 0 |
| C4 | 148 | 0.054 [0.021; 0.088] | 8 | 0/8 [0.000; 0.324] | 0/5 [0.000; 0.434] | 6 (0.042 [0.019; 0.089]) | 0 | 0 |
| C4_strong_admission | 148 | 0.014 [0.000; 0.034] | 2 | 0/2 [0.000; 0.658] | 0/5 [0.000; 0.434] | 0 (0.000 [0.000; 0.026]) | 0 | 99 |

### musique: τ_adm eğrisi (val ve test; diğer eşikler kilitli; seçim yok)

| bölüm | nokta | yayılan hata [Wilson oran] | EM [GA] | maliyet m$/soru [GA] | hit oranı [GA] | false hit | küçük pay | kabul reddi |
|---|---|---|---|---|---|---|---|---|
| val | C3 (cache_all, locked) | 4 [0.011; 0.070] | 0.406 [0.304; 0.512] | 0.900 [0.785; 1.025] | 0.060 [0.027; 0.095] | 1/9 | 0.653 | 0 |
| val | cache_strong_only | 0 [0.000; 0.026] | 0.399 [0.299; 0.506] | 0.935 [0.823; 1.059] | 0.013 [0.000; 0.034] | 1/2 | 0.700 | 105 |
| val | C4 tau_adm=0.1378 | 4 [0.011; 0.070] | 0.406 [0.304; 0.512] | 0.900 [0.785; 1.025] | 0.060 [0.027; 0.095] | 1/9 | 0.653 | 0 |
| val | C4 tau_adm=0.1404 (kilitli C4) | 4 [0.011; 0.070] | 0.406 [0.304; 0.512] | 0.900 [0.785; 1.025] | 0.060 [0.027; 0.095] | 1/9 | 0.653 | 4 |
| val | C4 tau_adm=0.1586 | 4 [0.011; 0.070] | 0.406 [0.304; 0.512] | 0.900 [0.785; 1.025] | 0.060 [0.027; 0.095] | 1/9 | 0.653 | 15 |
| val | C4 tau_adm=0.1731 | 4 [0.011; 0.070] | 0.399 [0.299; 0.506] | 0.906 [0.793; 1.029] | 0.047 [0.019; 0.080] | 1/7 | 0.667 | 25 |
| val | C4 tau_adm=0.1975 | 3 [0.007; 0.060] | 0.399 [0.299; 0.506] | 0.912 [0.802; 1.040] | 0.040 [0.013; 0.072] | 1/6 | 0.673 | 33 |
| val | C4 tau_adm=0.2174 | 2 [0.004; 0.050] | 0.399 [0.299; 0.506] | 0.919 [0.807; 1.043] | 0.033 [0.007; 0.062] | 1/5 | 0.680 | 47 |
| val | C4 tau_adm=0.2777 | 2 [0.004; 0.050] | 0.399 [0.299; 0.506] | 0.919 [0.807; 1.043] | 0.033 [0.007; 0.062] | 1/5 | 0.680 | 59 |
| val | C4 tau_adm=0.3335 | 1 [0.001; 0.039] | 0.399 [0.299; 0.506] | 0.927 [0.810; 1.050] | 0.027 [0.006; 0.055] | 1/4 | 0.687 | 69 |
| val | C4 tau_adm=0.3708 | 1 [0.001; 0.039] | 0.399 [0.299; 0.506] | 0.927 [0.810; 1.050] | 0.027 [0.006; 0.055] | 1/4 | 0.687 | 78 |
| val | C4 tau_adm=0.4035 | 1 [0.001; 0.039] | 0.399 [0.299; 0.506] | 0.929 [0.813; 1.051] | 0.020 [0.000; 0.043] | 1/3 | 0.693 | 86 |
| val | C4 tau_adm=0.4702 | 1 [0.001; 0.039] | 0.399 [0.299; 0.506] | 0.929 [0.813; 1.051] | 0.020 [0.000; 0.043] | 1/3 | 0.693 | 95 |
| val | C4 tau_adm=inf | 0 [0.000; 0.026] | 0.399 [0.299; 0.506] | 0.935 [0.823; 1.059] | 0.013 [0.000; 0.034] | 1/2 | 0.700 | 105 |
| test | C3 (cache_all, locked) | 6 [0.019; 0.089] | 0.315 [0.221; 0.409] | 0.947 [0.816; 1.092] | 0.054 [0.021; 0.088] | 0/8 | 0.703 | 0 |
| test | cache_strong_only | 0 [0.000; 0.026] | 0.329 [0.237; 0.421] | 0.978 [0.852; 1.117] | 0.007 [0.000; 0.021] | 0/1 | 0.750 | 111 |
| test | C4 tau_adm=0.1378 | 6 [0.019; 0.089] | 0.315 [0.221; 0.409] | 0.947 [0.816; 1.092] | 0.054 [0.021; 0.088] | 0/8 | 0.703 | 0 |
| test | C4 tau_adm=0.1404 (kilitli C4) | 6 [0.019; 0.089] | 0.315 [0.221; 0.409] | 0.947 [0.816; 1.092] | 0.054 [0.021; 0.088] | 0/8 | 0.703 | 0 |
| test | C4 tau_adm=0.1586 | 6 [0.019; 0.089] | 0.315 [0.221; 0.409] | 0.947 [0.816; 1.092] | 0.054 [0.021; 0.088] | 0/8 | 0.703 | 4 |
| test | C4 tau_adm=0.1731 | 5 [0.015; 0.079] | 0.322 [0.230; 0.415] | 0.950 [0.820; 1.096] | 0.047 [0.016; 0.081] | 0/7 | 0.709 | 17 |
| test | C4 tau_adm=0.1975 | 5 [0.015; 0.079] | 0.322 [0.230; 0.415] | 0.950 [0.820; 1.096] | 0.047 [0.016; 0.081] | 0/7 | 0.709 | 23 |
| test | C4 tau_adm=0.2174 | 5 [0.015; 0.079] | 0.322 [0.230; 0.415] | 0.950 [0.820; 1.096] | 0.047 [0.016; 0.081] | 0/7 | 0.709 | 35 |
| test | C4 tau_adm=0.2777 | 1 [0.001; 0.039] | 0.329 [0.237; 0.421] | 0.968 [0.841; 1.110] | 0.020 [0.000; 0.045] | 0/3 | 0.736 | 60 |
| test | C4 tau_adm=0.3335 | 1 [0.001; 0.039] | 0.329 [0.237; 0.421] | 0.968 [0.841; 1.110] | 0.020 [0.000; 0.045] | 0/3 | 0.736 | 74 |
| test | C4 tau_adm=0.3708 | 1 [0.001; 0.039] | 0.329 [0.237; 0.421] | 0.968 [0.841; 1.110] | 0.020 [0.000; 0.045] | 0/3 | 0.736 | 75 |
| test | C4 tau_adm=0.4035 | 1 [0.001; 0.039] | 0.329 [0.237; 0.421] | 0.968 [0.841; 1.110] | 0.020 [0.000; 0.045] | 0/3 | 0.736 | 79 |
| test | C4 tau_adm=0.4702 | 0 [0.000; 0.026] | 0.329 [0.237; 0.421] | 0.973 [0.845; 1.115] | 0.014 [0.000; 0.034] | 0/2 | 0.743 | 94 |
| test | C4 tau_adm=inf | 0 [0.000; 0.026] | 0.329 [0.237; 0.421] | 0.978 [0.852; 1.117] | 0.007 [0.000; 0.021] | 0/1 | 0.750 | 111 |

### musique: POST-HOC keşif analizleri (karar 26; kilitli eşiklerde, testte ayrı)

Doğrulayıcı: 13 test çifti (kosinüs ≥ kilitli τ_c), 13 'aynı', 0.0005 $, ort. 304 ms.

| analiz | konf. | EM [GA] | maliyet m$/soru | hit | false hit [Wilson] | düzenleme false hit | yayılan hata | P95 s |
|---|---|---|---|---|---|---|---|---|
| ordinal check (post-hoc) | C2 | 0.406 [0.315; 0.503] | 1.498 | 8 | 0/8 [0.000; 0.324] | 0/5 | 0 | 4.90 |
| ordinal check (post-hoc) | C3 | 0.315 [0.221; 0.409] | 0.947 | 8 | 0/8 [0.000; 0.324] | 0/5 | 6 | 4.52 |
| ordinal check (post-hoc) | C4 | 0.315 [0.221; 0.409] | 0.947 | 8 | 0/8 [0.000; 0.324] | 0/5 | 6 | 4.52 |
| verifier (post-hoc) | C2 | 0.406 [0.315; 0.503] | 1.500 | 8 | 0/8 [0.000; 0.324] | 0/5 | 0 | 4.90 |
| verifier (post-hoc) | C3 | 0.315 [0.221; 0.409] | 0.949 | 8 | 0/8 [0.000; 0.324] | 0/5 | 6 | 4.52 |
| verifier (post-hoc) | C4 | 0.315 [0.221; 0.409] | 0.949 | 8 | 0/8 [0.000; 0.324] | 0/5 | 6 | 4.52 |

## Adım bazlı routing (P1/P2): YALNIZCA VAL

Test kaydı yok; **testte ölçülemedi** (karar 27 (7): test koşusu ≈ 0,43 $, kalan bütçeyi aşıyor, onaysız koşulmadı). Val 90 özgün soru (akış ve cache yok); aynı sorularda C0/C1/C5. GA: soru düzeyinde bootstrap (2000, seed 42), ΔEM eşleştirilmiş. P1/P2 koşuları ana koşulardan farklı zamanda yapıldı; gecikme karşılaştırması API zaman varyansı içerir. HotpotQA P1 = düzeltilmiş yeniden koşu.

| veri seti | konf. | n | EM [GA] | ΔEM vs C0 [GA] | F1 [GA] | maliyet m$/soru [GA] | P95 s [GA] | ort. çağrı | cevapsız | red |
|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | C0 | 90 | 0.611 [0.511; 0.711] | 0.000 [0.000; 0.000] | 0.741 [0.659; 0.817] | 0.888 [0.784; 0.997] | 3.45 [2.76; 4.04] | – |  |  |
| hotpotqa | small_only | 90 | 0.489 [0.389; 0.589] | -0.122 [-0.189; -0.056] | 0.601 [0.510; 0.693] | 0.462 [0.403; 0.526] | 3.95 [2.91; 5.57] | – |  |  |
| hotpotqa | C1 | 90 | 0.600 [0.500; 0.700] | -0.011 [-0.033; 0.000] | 0.727 [0.641; 0.809] | 0.740 [0.642; 0.843] | 3.56 [2.99; 4.16] | – |  |  |
| hotpotqa | C5 | 90 | 0.600 [0.500; 0.700] | -0.011 [-0.033; 0.000] | 0.718 [0.634; 0.801] | 1.298 [1.134; 1.468] | 7.12 [5.56; 8.36] | – |  |  |
| hotpotqa | P1 | 90 | 0.544 [0.444; 0.644] | -0.067 [-0.133; 0.000] | 0.648 [0.559; 0.738] | 0.802 [0.735; 0.868] | 2.70 [2.12; 3.04] | 3.78 | 0 | 4/340 |
| hotpotqa | P2 | 90 | 0.556 [0.456; 0.656] | -0.056 [-0.122; 0.000] | 0.653 [0.560; 0.747] | 0.521 [0.469; 0.578] | 2.94 [2.20; 3.82] | 2.88 | 0 | 3/259 |
| musique | C0 | 90 | 0.422 [0.322; 0.522] | 0.000 [0.000; 0.000] | 0.496 [0.398; 0.591] | 1.514 [1.376; 1.659] | 4.23 [3.68; 4.89] | – |  |  |
| musique | small_only | 90 | 0.389 [0.289; 0.500] | -0.033 [-0.133; 0.067] | 0.464 [0.367; 0.564] | 0.731 [0.658; 0.806] | 3.89 [3.49; 4.50] | – |  |  |
| musique | C1 | 90 | 0.411 [0.311; 0.511] | -0.011 [-0.089; 0.067] | 0.477 [0.380; 0.575] | 0.992 [0.856; 1.134] | 4.43 [3.88; 5.01] | – |  |  |
| musique | C5 | 90 | 0.456 [0.356; 0.567] | 0.033 [-0.044; 0.111] | 0.528 [0.431; 0.626] | 1.310 [1.071; 1.543] | 6.80 [6.22; 7.76] | – |  |  |
| musique | P1 | 90 | 0.367 [0.267; 0.467] | -0.056 [-0.156; 0.044] | 0.461 [0.363; 0.559] | 1.131 [1.053; 1.212] | 2.90 [2.44; 2.95] | 4.39 | 1 | 4/395 |
| musique | P2 | 90 | 0.411 [0.311; 0.511] | -0.011 [-0.100; 0.078] | 0.490 [0.390; 0.587] | 0.808 [0.721; 0.898] | 2.98 [2.64; 3.74] | 3.58 | 0 | 0/322 |

<!-- posthoc-28 begin -->

## Ek: POST-HOC, yalnızca raporlama (karar 28)

Test sonuçları görüldükten sonra planlandı. Eşikler ve karar 27 tabloları değişmedi; API çağrısı yok. `python -m src.analysis.posthoc_test`: test akışı kilitli eşiklerle bir kez yeniden simüle edildi (cevap, EM, maliyet, hit karar 27 satırlarıyla birebir aynı; kontrol edildi). Yerel ek yükler (gömme, varlık, lookup, router) bu koşuda yeniden ölçüldü, bu yüzden gecikmeler karar 27 tablosundan ms düzeyinde farklı olabilir; LLM gecikmeleri loglardan.

**Sıra bağımlılığı.** Akış bir kez kilitli sırayla (seed 42) simüle edilir; her öğenin sonucu (o andaki cache durumu dahil) sabitlenir. Bootstrap bu öğe sonuçlarını küme düzeyinde yeniden örnekler, akışı yeniden simüle etmez. Bu yüzden aralıklar gözlenen akış sırasına koşulludur: farklı sıralardan ya da başka kümelerden gelen cache kayıtlarının değişmesinden doğan belirsizliği içermez (false hit'ler bir kümenin cevabını başka kümeye taşıdığı için kümeler tam bağımsız değildir).

### hotpotqa (test, 312 öğe, 302 altınlı; genişletilmiş küme 190, karar 27 kümesi 200)

**(1) Gecikme** (s; %95 GA genişletilmiş küme bootstrap'i, C0 farkı aynı örneklerde eşleştirilmiş):

| konf. | ortalama [GA] | Δ ortalama vs C0 [GA] | P95 [GA] | Δ P95 vs C0 [GA] | geçersiz (karar 18) |
|---|---|---|---|---|---|
| C0 | 1.74 [1.60; 1.91] | 0.00 [0.00; 0.00] | 3.40 [3.04; 3.87] | 0.00 [0.00; 0.00] | 0 |
| C1 | 1.97 [1.84; 2.13] | 0.23 [0.17; 0.29] | 3.64 [3.25; 4.11] | 0.24 [-0.08; 0.62] | 0 |
| C2 | 1.26 [1.15; 1.39] | -0.47 [-0.62; -0.35] | 3.27 [3.02; 3.51] | -0.13 [-0.49; 0.07] | 0 |
| C3 | 1.40 [1.27; 1.54] | -0.34 [-0.49; -0.20] | 3.46 [3.18; 3.84] | 0.05 [-0.32; 0.38] | 0 |
| C4 | 1.45 [1.34; 1.58] | -0.28 [-0.44; -0.15] | 3.46 [3.18; 3.84] | 0.05 [-0.32; 0.38] | 0 |
| C4_strong_admission | 1.52 [1.39; 1.66] | -0.22 [-0.38; -0.07] | 3.65 [3.28; 3.97] | 0.25 [-0.15; 0.55] | 0 |
| C5 | 3.35 [3.13; 3.59] | 1.62 [1.49; 1.75] | 6.30 [5.71; 6.90] | 2.90 [2.35; 3.46] | 0 |

Ek yükler (ms, bu koşuda ölçülen; öğe başına):

- Router (özellik çıkarımı: bir arama + spaCy + tahmin), bir çağrı: ortalama 222.6, medyan 201.2, P95 353.8.
- Cache lookup bileşenleri: gömme ortalama 82.3 (P95 144.2); varlık çıkarımı (yalnızca varlık kontrolü açıksa) ortalama 43.4; benzerlik + kontroller aşağıda.

| konf. | router ms/öğe (ort.) | router çağrılan öğe | gömme+varlık ms/öğe | benzerlik+kontrol ms/lookup (ort. / P95) | toplam ek yük ms/öğe |
|---|---|---|---|---|---|
| C0 | 0.0 | 0 | 0.0 | – | 0.0 |
| C1 | 222.6 | 312 | 0.0 | – | 222.6 |
| C2 | 0.0 | 0 | 82.3 | 0.102 / 0.171 | 82.4 |
| C3 | 143.0 | 206 | 82.3 | 0.090 / 0.151 | 225.3 |
| C4 | 158.6 | 230 | 82.3 | 0.089 / 0.146 | 240.9 |
| C4_strong_admission | 153.0 | 222 | 82.3 | 0.080 / 0.129 | 235.3 |
| C5 | 222.6 | 312 | 0.0 | – | 222.6 |

**(2) Küme bootstrap: genişletilmiş küme (özgün + parafraz + düzenleme) ile karar 27 aralıkları yan yana.** Karar 27: ΔEM/maliyet küme = özgün + parafraz, düzenleme ayrı küme; false hit Wilson. Genişletilmiş: false hit oranı = Σ false hit / Σ hit (oran tahmincisi), hit içermeyen örnekler tanımsız sayılıp dışarıda bırakıldı (sayısı verildi). Hiç false hit gözlenmediğinde (0/n) bootstrap aralığı yapı gereği [0; 0] olur ve bilgi vermez; o durumda Wilson aralığı esas alınmalı.

| konf. | ΔEM | GA (k.27) | GA (genişl.) | maliyet m$/soru | GA (k.27) | GA (genişl.) | false hit | GA Wilson (k.27) | GA (genişl.) | düzenleme FH | GA Wilson (k.27) | GA (genişl.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | -0.020 | [-0.051; 0.004] | [-0.048; 0.007] | 0.793 | [0.729; 0.864] | [0.724; 0.867] | – | – | – | – | – | – |
| C2 | 0.003 | [-0.027; 0.033] | [-0.025; 0.034] | 0.610 | [0.546; 0.690] | [0.546; 0.680] | 5/106 | [0.020; 0.106] | [0.011; 0.089] | 5/10 | [0.237; 0.763] | [0.167; 0.818] |
| C3 | -0.007 | [-0.059; 0.047] | [-0.060; 0.047] | 0.513 | [0.454; 0.586] | [0.453; 0.577] | 5/106 | [0.020; 0.106] | [0.011; 0.089] | 5/10 | [0.237; 0.763] | [0.167; 0.818] |
| C4 | -0.003 | [-0.046; 0.038] | [-0.045; 0.039] | 0.535 | [0.476; 0.605] | [0.478; 0.599] | 5/97 | [0.022; 0.115] | [0.012; 0.096] | 5/10 | [0.237; 0.763] | [0.167; 0.818] |
| C4_strong_admission | -0.017 | [-0.054; 0.020] | [-0.053; 0.020] | 0.559 | [0.502; 0.631] | [0.499; 0.621] | 5/90 | [0.024; 0.124] | [0.013; 0.105] | 5/10 | [0.237; 0.763] | [0.167; 0.818] |
| C5 | -0.007 | [-0.028; 0.016] | [-0.030; 0.017] | 1.246 | [1.147; 1.352] | [1.141; 1.351] | – | – | – | – | – | – |

**(3) Hata ayrıştırması** (302 altınlı öğe; kayıp = C0 doğru, konf. yanlış; kazanç = tersi). Sınıflar servis yoluna göre ayrık, her öğe tek sınıfta (çift sayım yok); net = 100 × (kazanç − kayıp) / altınlı, toplam ΔEM'e eşit (kontrol edildi).

| konf. | sınıf | kayıp | kazanç | net puan |
|---|---|---|---|---|
| C1 | routing | 9 | 3 | -2.0 |
| C1 | false_hit | 0 | 0 | +0.0 |
| C1 | error_propagation | 0 | 0 | +0.0 |
| C1 | TOTAL | 9 | 3 | -2.0 |
| C2 | routing | 0 | 0 | +0.0 |
| C2 | false_hit | 0 | 0 | +0.0 |
| C2 | error_propagation | 0 | 0 | +0.0 |
| C2 | strong_entry_reuse | 6 | 7 | +0.3 |
| C2 | TOTAL | 6 | 7 | +0.3 |
| C3 | routing | 6 | 5 | -0.3 |
| C3 | false_hit | 0 | 0 | +0.0 |
| C3 | error_propagation | 5 | 4 | -0.3 |
| C3 | strong_entry_reuse | 6 | 6 | +0.0 |
| C3 | TOTAL | 17 | 15 | -0.7 |
| C4 | routing | 6 | 5 | -0.3 |
| C4 | false_hit | 0 | 0 | +0.0 |
| C4 | error_propagation | 2 | 1 | -0.3 |
| C4 | strong_entry_reuse | 6 | 7 | +0.3 |
| C4 | TOTAL | 14 | 13 | -0.3 |
| C4_strong_admission | routing | 8 | 2 | -2.0 |
| C4_strong_admission | false_hit | 0 | 0 | +0.0 |
| C4_strong_admission | error_propagation | 0 | 0 | +0.0 |
| C4_strong_admission | strong_entry_reuse | 6 | 7 | +0.3 |
| C4_strong_admission | TOTAL | 14 | 9 | -1.7 |
| C5 | routing | 0 | 0 | +0.0 |
| C5 | cascade_not_escalated | 7 | 5 | -0.7 |
| C5 | false_hit | 0 | 0 | +0.0 |
| C5 | error_propagation | 0 | 0 | +0.0 |
| C5 | TOTAL | 7 | 5 | -0.7 |

Karar 27 tablosundaki 'yayılan hata' sayısı (aynı niyet, küçük model kaydı, EM = 0) C0'ın da yanlış olduğu öğeleri içerir; yukarıdaki kayıp yalnızca C0'ın doğru olduğu öğelerdir. False hit'ler altınsız düzenlemelerdeyse EM etkileri ölçülemez.

| konf. | yayılan hata (k.27) | C0 doğru (kayıp) | C0 da yanlış | false hit | altınlı öğede | düzenlemede (EM etkisi ölçülemedi) |
|---|---|---|---|---|---|---|
| C1 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 0 | 0 | 0 | 5 | 0 | 5 |
| C3 | 12 | 5 | 7 | 5 | 0 | 5 |
| C4 | 4 | 2 | 2 | 5 | 0 | 5 |
| C4_strong_admission | 0 | 0 | 0 | 5 | 0 | 5 |
| C5 | 0 | 0 | 0 | 0 | 0 | 0 |

Örtüşmeler (cache'ten gelen kayıplarda kaydın kaynağı; bu satırlar yukarıdaki sayılara EKLENMEZ):

| konf. | sınıf | kayıt modeli | kaynak öğe durumu | n |
|---|---|---|---|---|
| C2 | strong_entry_reuse | strong | kaynakta güçlü model yanlış (C0 kaynakta da yanlış) | 6 |
| C3 | error_propagation | small | kaynak öğe de routing kaybı (küçük yanlış, güçlü doğru) | 5 |
| C3 | strong_entry_reuse | strong | kaynakta güçlü model yanlış (C0 kaynakta da yanlış) | 6 |
| C4 | error_propagation | small | kaynak öğe de routing kaybı (küçük yanlış, güçlü doğru) | 2 |
| C4 | strong_entry_reuse | strong | kaynakta güçlü model yanlış (C0 kaynakta da yanlış) | 6 |
| C4_strong_admission | strong_entry_reuse | strong | kaynakta güçlü model yanlış (C0 kaynakta da yanlış) | 6 |

**(4) Güncellik (`version`) ve yetki (`group`) kontrolleri** (karşılaştırma için varlık kontrolü):

| konf. | lookup | hit | version: reddedilen aday / isabetsiz biten lookup | group: aynı | varlık: aynı |
|---|---|---|---|---|---|
| C2 | 312 | 106 | 0 / 0 | 0 / 0 | 0 / 0 |
| C3 | 312 | 106 | 0 / 0 | 0 / 0 | 0 / 0 |
| C4 | 312 | 97 | 0 / 0 | 0 / 0 | 0 / 0 |
| C4_strong_admission | 312 | 90 | 0 / 0 | 0 / 0 | 0 / 0 |

### musique (test, 148 öğe, 143 altınlı; genişletilmiş küme 90, karar 27 kümesi 95)

**(1) Gecikme** (s; %95 GA genişletilmiş küme bootstrap'i, C0 farkı aynı örneklerde eşleştirilmiş):

| konf. | ortalama [GA] | Δ ortalama vs C0 [GA] | P95 [GA] | Δ P95 vs C0 [GA] | geçersiz (karar 18) |
|---|---|---|---|---|---|
| C0 | 2.92 [2.49; 3.52] | 0.00 [0.00; 0.00] | 5.09 [4.17; 5.99] | 0.00 [0.00; 0.00] | 1 |
| C1 | 2.71 [2.52; 2.90] | -0.21 [-0.83; 0.20] | 4.67 [4.05; 5.41] | -0.42 [-1.58; 0.55] | 1 |
| C2 | 2.66 [2.45; 2.87] | -0.26 [-0.81; 0.07] | 4.92 [4.29; 6.03] | -0.17 [-0.72; 0.17] | 1 |
| C3 | 2.68 [2.47; 2.89] | -0.23 [-0.85; 0.20] | 4.74 [4.15; 5.45] | -0.35 [-1.55; 0.42] | 1 |
| C4 | 2.69 [2.49; 2.89] | -0.23 [-0.84; 0.20] | 4.74 [4.15; 5.45] | -0.35 [-1.55; 0.42] | 1 |
| C4_strong_admission | 2.80 [2.61; 2.98] | -0.12 [-0.72; 0.29] | 4.69 [4.14; 5.56] | -0.39 [-1.56; 0.66] | 1 |
| C5 | 3.74 [3.33; 4.15] | 0.82 [0.10; 1.42] | 7.98 [7.03; 8.59] | 2.89 [1.47; 3.77] | 0 |

Ek yükler (ms, bu koşuda ölçülen; öğe başına):

- Router (özellik çıkarımı: bir arama + spaCy + tahmin), bir çağrı: ortalama 216.0, medyan 209.1, P95 295.4.
- Cache lookup bileşenleri: gömme ortalama 87.2 (P95 141.4); varlık çıkarımı (yalnızca varlık kontrolü açıksa) ortalama 43.6; benzerlik + kontroller aşağıda.

| konf. | router ms/öğe (ort.) | router çağrılan öğe | gömme+varlık ms/öğe | benzerlik+kontrol ms/lookup (ort. / P95) | toplam ek yük ms/öğe |
|---|---|---|---|---|---|
| C0 | 0.0 | 0 | 0.0 | – | 0.0 |
| C1 | 216.0 | 148 | 0.0 | – | 216.0 |
| C2 | 0.0 | 0 | 130.8 | 0.124 / 0.765 | 131.0 |
| C3 | 204.8 | 140 | 130.8 | 0.069 / 0.118 | 335.7 |
| C4 | 214.1 | 147 | 130.8 | 0.071 / 0.111 | 345.1 |
| C4_strong_admission | 212.9 | 146 | 130.8 | 0.053 / 0.081 | 343.8 |
| C5 | 216.0 | 148 | 0.0 | – | 216.0 |

**(2) Küme bootstrap: genişletilmiş küme (özgün + parafraz + düzenleme) ile karar 27 aralıkları yan yana.** Karar 27: ΔEM/maliyet küme = özgün + parafraz, düzenleme ayrı küme; false hit Wilson. Genişletilmiş: false hit oranı = Σ false hit / Σ hit (oran tahmincisi), hit içermeyen örnekler tanımsız sayılıp dışarıda bırakıldı (sayısı verildi). Hiç false hit gözlenmediğinde (0/n) bootstrap aralığı yapı gereği [0; 0] olur ve bilgi vermez; o durumda Wilson aralığı esas alınmalı.

| konf. | ΔEM | GA (k.27) | GA (genişl.) | maliyet m$/soru | GA (k.27) | GA (genişl.) | false hit | GA Wilson (k.27) | GA (genişl.) | düzenleme FH | GA Wilson (k.27) | GA (genişl.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | -0.070 | [-0.136; -0.006] | [-0.138; -0.006] | 0.992 | [0.862; 1.142] | [0.854; 1.136] | – | – | – | – | – | – |
| C2 | 0.007 | [0.000; 0.022] | [0.000; 0.022] | 1.498 | [1.364; 1.648] | [1.352; 1.647] | 0/8 | [0.000; 0.324] | [0.000; 0.000] | 0/5 | [0.000; 0.434] | [0.000; 0.000] |
| C3 | -0.084 | [-0.157; -0.014] | [-0.162; -0.013] | 0.947 | [0.816; 1.092] | [0.810; 1.086] | 0/8 | [0.000; 0.324] | [0.000; 0.000] | 0/5 | [0.000; 0.434] | [0.000; 0.000] |
| C4 | -0.084 | [-0.157; -0.014] | [-0.162; -0.013] | 0.947 | [0.816; 1.092] | [0.810; 1.086] | 0/8 | [0.000; 0.324] | [0.000; 0.000] | 0/5 | [0.000; 0.434] | [0.000; 0.000] |
| C4_strong_admission | -0.063 | [-0.131; 0.007] | [-0.134; 0.007] | 1.048 | [0.911; 1.213] | [0.902; 1.204] | 0/2 | [0.000; 0.658] | [0.000; 0.000] (271 tanımsız) | 0/5 | [0.000; 0.434] | [0.000; 0.000] |
| C5 | -0.035 | [-0.109; 0.041] | [-0.110; 0.038] | 1.403 | [1.196; 1.633] | [1.187; 1.622] | – | – | – | – | – | – |

**(3) Hata ayrıştırması** (143 altınlı öğe; kayıp = C0 doğru, konf. yanlış; kazanç = tersi). Sınıflar servis yoluna göre ayrık, her öğe tek sınıfta (çift sayım yok); net = 100 × (kazanç − kayıp) / altınlı, toplam ΔEM'e eşit (kontrol edildi).

| konf. | sınıf | kayıp | kazanç | net puan |
|---|---|---|---|---|
| C1 | routing | 17 | 7 | -7.0 |
| C1 | false_hit | 0 | 0 | +0.0 |
| C1 | error_propagation | 0 | 0 | +0.0 |
| C1 | TOTAL | 17 | 7 | -7.0 |
| C2 | routing | 0 | 0 | +0.0 |
| C2 | false_hit | 0 | 0 | +0.0 |
| C2 | error_propagation | 0 | 0 | +0.0 |
| C2 | strong_entry_reuse | 0 | 1 | +0.7 |
| C2 | TOTAL | 0 | 1 | +0.7 |
| C3 | routing | 17 | 6 | -7.7 |
| C3 | false_hit | 0 | 0 | +0.0 |
| C3 | error_propagation | 1 | 0 | -0.7 |
| C3 | TOTAL | 18 | 6 | -8.4 |
| C4 | routing | 17 | 6 | -7.7 |
| C4 | false_hit | 0 | 0 | +0.0 |
| C4 | error_propagation | 1 | 0 | -0.7 |
| C4 | TOTAL | 18 | 6 | -8.4 |
| C4_strong_admission | routing | 17 | 7 | -7.0 |
| C4_strong_admission | false_hit | 0 | 0 | +0.0 |
| C4_strong_admission | error_propagation | 0 | 0 | +0.0 |
| C4_strong_admission | strong_entry_reuse | 0 | 1 | +0.7 |
| C4_strong_admission | TOTAL | 17 | 8 | -6.3 |
| C5 | routing | 0 | 0 | +0.0 |
| C5 | cascade_not_escalated | 14 | 9 | -3.5 |
| C5 | false_hit | 0 | 0 | +0.0 |
| C5 | error_propagation | 0 | 0 | +0.0 |
| C5 | TOTAL | 14 | 9 | -3.5 |

Karar 27 tablosundaki 'yayılan hata' sayısı (aynı niyet, küçük model kaydı, EM = 0) C0'ın da yanlış olduğu öğeleri içerir; yukarıdaki kayıp yalnızca C0'ın doğru olduğu öğelerdir. False hit'ler altınsız düzenlemelerdeyse EM etkileri ölçülemez.

| konf. | yayılan hata (k.27) | C0 doğru (kayıp) | C0 da yanlış | false hit | altınlı öğede | düzenlemede (EM etkisi ölçülemedi) |
|---|---|---|---|---|---|---|
| C1 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | 6 | 1 | 5 | 0 | 0 | 0 |
| C4 | 6 | 1 | 5 | 0 | 0 | 0 |
| C4_strong_admission | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | 0 | 0 | 0 | 0 | 0 | 0 |

Örtüşmeler (cache'ten gelen kayıplarda kaydın kaynağı; bu satırlar yukarıdaki sayılara EKLENMEZ):

| konf. | sınıf | kayıt modeli | kaynak öğe durumu | n |
|---|---|---|---|---|
| C3 | error_propagation | small | kaynak öğe de routing kaybı (küçük yanlış, güçlü doğru) | 1 |
| C4 | error_propagation | small | kaynak öğe de routing kaybı (küçük yanlış, güçlü doğru) | 1 |

**(4) Güncellik (`version`) ve yetki (`group`) kontrolleri** (karşılaştırma için varlık kontrolü):

| konf. | lookup | hit | version: reddedilen aday / isabetsiz biten lookup | group: aynı | varlık: aynı |
|---|---|---|---|---|---|
| C2 | 148 | 8 | 0 / 0 | 0 / 0 | 3 / 3 |
| C3 | 148 | 8 | 0 / 0 | 0 / 0 | 3 / 3 |
| C4 | 148 | 8 | 0 / 0 | 0 / 0 | 3 / 3 |
| C4_strong_admission | 148 | 2 | 0 / 0 | 0 / 0 | 0 / 0 |

### Yorum sınırları (karar 28)

- **Routing kaybı** yalnızca, cache'e gitmeyen (ya da miss olan) bir öğeyi küçük model yanlış, aynı öğenin güçlü model koşusu doğru cevapladığında sayılır. Karşı-olgusal, öğe başına tek loglu koşuya dayanır (temperature 0, ama API çıktıları tam deterministik değil). Hata yayılımı ve diğer cache kayıpları router'a eklenmez; kaynak öğenin routing kaybı olup olmadığı yalnızca örtüşme tablosunda gösterilir.
- C5'in küçük modelde kalan kayıpları kaskad güven skoruna aittir, router'a değil (`cascade_not_escalated`).
- **Güncellik ve yetki kontrolleri testte ölçülemedi.** Kontroller açık, ama test akışında korpus değişmiyor (`frozen_data`), cache kayıtlarına destek belgesi sürümü eklenmiyor ve tüm sorular tek kullanıcı grubunda ('public'). Bu yüzden 0 yapı gereğidir; kontrollerin etkinliği hakkında bilgi vermez. Bunu ölçmek için belge güncellemesi ve çok gruplu bir akış gerekir; mevcut loglarda yok.

<!-- posthoc-28 end -->
