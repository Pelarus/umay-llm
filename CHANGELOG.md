# Değişiklik günlüğü / Changelog

UMAY'ın kodunu Astra 6.3 modeli yazdı. Deneyleri proje sahibi yürütür, takip ve testleri Claude Code yapar.

## v0.6 · 100M · 1 milyar token (2026-12)

- 1.000.000.000 tokenlik yeni derlem: web (FineWeb-2), Vikipedi, sohbet/talimat, roman, öykü, şiir, masal. YouTube kanal verisi çıkarıldı.
- 100M model sıfırdan eğitildi. Colab NVIDIA L4 üzerinde 65.105 adımlık tam tur yaklaşık 7 saat sürdü.
- Karma doğrulama kaybı 3,185 (65.000. adım). Eğitim ve doğrulama arasında ezber açığı yok.
- Ağırlıklar Hugging Face'te: [Pelarus/umay-100m](https://huggingface.co/Pelarus/umay-100m) (62.500. adım ara kaydı, Apache-2.0, safetensors).
- `uret.py` ile tek komutla üretim, veri gerektirmeyen test paketi ve CI eklendi.

## v0.5 · 100M · yeni sözlük (2026-12)

- 29.584 parçalı yeni UMAY BPE sözlüğü ve 1.024 token bağlam.
- 100M parametreli mimari (8 katman, 14 başlık, 896 boyut).
- 168M token ile ilk tam tur: bit/karakter 1,239, dil bilgisi testinde %95, bilgi testinde %55.

## v0.4 · 10M · genişletilmiş derlem

- 626M token ile eğitim. Dil bilgisi testinde %90.

## v0.1–v0.3 · 10M · ilk sürümler

- 8.192 parçalı ilk UMAY BPE sözlüğü, 6 katmanlı 10M model, 256 bağlam.
- Vikipedi, sohbet ve DergiPark verisiyle ilk eğitim döngüsü ve Colab defterleri.
