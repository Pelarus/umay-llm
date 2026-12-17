# UMAY 100M · 1B token · ilk tur sonuçları (2026-12-16)

- Sıfırdan eğitim (V05_AKTAR kapalı), Colab **NVIDIA L4**, 65.105 adım = 1.000.000.000 token (1 tam tur). Hız 2,61 adım/sn · ~40.160 token/sn → ~7 saat.
- Bitiş 2026-12-16 04:03 TSİ. Çalışma zamanı kapatıldı. Kayıtlar Drive `UMAY/v06_1b`: `son.pt` (65.105), `en_iyi.pt` (65.000), `metrics.csv`, `egitim.log`. Metrik kopyası: `kayit/metrics.csv`.
- Yereldeki `kayit/son.pt` **ara kayıttır (62.500. adım)**, son kayıt değil.

## Doğrulama kaybı (alan başına tohum 7, 20 × 1.024 tahmin)

| Adım | eski | wiki | chat | ek_metin | ek_chat | yeni_sohbet | karma |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.000 | 3,813 | 3,646 | 3,581 | 4,196 | 3,450 | 2,925 | 3,700 |
| 30.000 | 3,465 | 3,329 | 3,185 | 3,873 | 3,099 | 2,600 | 3,363 |
| 50.000 | 3,341 | 3,216 | 3,046 | 3,767 | 2,969 | 2,487 | 3,246 |
| 65.000 (en iyi) | 3,289 | 3,169 | 2,977 | 3,702 | 2,904 | 2,416 | **3,1850** |
| 65.105 (son) | 3,291 | 3,172 | 2,980 | 3,702 | 2,910 | 2,417 | 3,1875 |

- Eğitim kaybı son ölçümde 3,22–3,29, doğrulamayla açık yok (ezber yok). Grad norm ortalaması 0,88, kararlı.
- Son 10.000 adımda karma kazancı ~0,06; eğri düzleşiyor ama durmadı.
- Karma ağırlıkları V0.5'ten farklı (%30 wiki, %30 ek_metin, %15 chat, %15 ek_chat, %10 yeni_sohbet); V0.5 karmasıyla doğrudan kıyaslanmaz.

## Ara kayıt örnekleri (62.500. adım, `ornekler_ara.md`)

4-gram tekrarı: sohbet %15,4 · metin %12,6 (V0.5: %12 · %24). "Türkiye'nin başkenti?" → "Ankara". Sohbette döngüye girme hâlâ var.

## Sonraki

1. Son `son.pt` dosyasını indirip `olcut/kayitlar.json` + `olc.py` ile V0.5 kıyası.
2. Karar: 2–4 tura devam (HEDEF 130210 / 260420; kaba tahmin karma ~3,07 / ~2,98–3,03, ~7 sa/tur L4). Erken durma sayacı kayıtta tutulur.
3. Tekrar cezası (üretim ayarı), sonra SFT. Niş fikirleri: Türk tarihi (lise/YKS), Göktürkçe çeviri yardımcısı.
