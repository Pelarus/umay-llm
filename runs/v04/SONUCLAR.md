# UMAY V0.4 · ek derlem, bir tam tur (batch 256)

Colab Tesla T4, PyTorch 2.14.1+cu130. `deney_10000/son.pt` kaydından devam edildi. Model, 8.192'lik sözlük ve
doğrulama setleri V0.3 ile aynı. Kayıtlar Drive'da `UMAY/v04_b256` altında (`son.pt`, `en_iyi.pt`, `metrics.csv`).
Ek derlem Drive'da `UMAY/ek04`.

## Değişenler

- Ek derlem: 283.278.662 yeni eğitim tokenı (Vikikaynak 10,4M · FineWeb-2 tur_Latn 190,3M · turkish-chat-sft-v3 5,4M ·
  tr-wiki-qa 7,2M · OpenOrca-tr 70,0M). Kaynak, lisans ve revizyonlar `ek04/meta.json` içinde. Eski derlemin hash'leriyle
  tekrar ayıklandı, kişisel veri filtresi sıkılaştırıldı.
- Örnekleme: eski ve yeni tüm 256 tokenlık bloklar tek permütasyonla, her biri bir turda tam bir kez okunur.
- Batch 16 → 256, öğrenme hızı ×4 (√16). Bir tur 8.931 adım (10.000 → 18.931), ~585M token.
- Eğitim algoritması değiştiği için ölçümler 10.000 adımlık V0.3 deneyiyle birebir aynı koşulda değildir.
  Doğrulama setleri ve ölçüm tohumu aynıdır.

## Doğrulama (her alan 5 × 16 × 256 tahmin, tohum 7)

| Adım | Karma | Eski Vikipedi | Yeni Vikipedi | Sohbet | Ek metin | Ek sohbet | grad_norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10.000 | 3,4973 | 3,9995 | 3,4180 | 3,6162 | 4,4926 | 3,9657 | – |
| 14.500 | 3,0563 | 3,5544 | 3,0237 | 3,1052 | 3,6476 | 3,0697 | 0,59 |
| 18.931 | **2,9367** | 3,4341 | 2,9097 | 2,9771 | 3,5274 | 2,9397 | 0,56 |

19 ölçümün hepsinde karma kayıp azaldı, erken durdurma tetiklenmedi. Son 500 adımdaki kazanç ~0,01'e indi.
Süre ~60 dk (saniyede ~2,2 adım, ~144 bin token).

## Örnek üretim (tohum 17, sıcaklık 0,8, top-k 40, 72 token)

- Tur biçimine uyuyor, cümleler çoğunlukla dil bilgisi açısından düzgün.
- İçerik sorudan kopuk: "günün nasıl?" sorusuna "Bir gün bir gün bir gün…" tekrarı; direnç sorusuna anlamsız
  aritmetik; kendini tanıtma sorusunda alakasız metin. "İstanbul hakkında" kısa ama konuyla ilgili.
- Tekrar döngüleri ve OpenOrca'dan gelen "**Dolayısıyla**" gibi biçim kalıpları görülüyor.

20 soruluk ayrıntılı analiz (`runs.analiz`) henüz bu kayıtla çalıştırılmadı; kayıt yerel diske indirilmeli.

## Sonraki adım

10M parametre kapasite sınırında. Öneri: ayrı deney olarak ~100M parametre, 1.024 bağlam, aynı sözlük;
ön eğitim + yalnız asistan cevabında kayıplı sohbet ince ayarı.
