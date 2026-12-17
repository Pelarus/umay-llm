# UMAY 100M · V0.5 · ilk tam tur (10.937 adım)

Colab Tesla T4, PyTorch 2.14.1+cu130, fp16 AMP. Sıfırdan başlatıldı. 0–1.000 adım MIKRO 3, 1.000 kaydından sonra
MIKRO 5 (her güncellemede yine 15 × 1.024 dizi; algoritma aynı). Hız ~1,15–1,24 adım/sn (~18–19 bin token/sn),
GPU ısındıkça düştü. Toplam ~2 sa 40 dk, ~6 işlem birimi. Kayıtlar Drive `UMAY/v05_100m`, yerel `kayit/en_iyi.pt`
(son ölçüm en iyisi olduğu için son.pt ile aynı ağırlık).

## Doğrulama (alan başına 20 × 1.024 tahmin, tohum 7)

| Adım | Karma | Eski Vikipedi | Vikipedi | Sohbet | Ek metin | Ek sohbet | YouTube | train_loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10,447 | 10,431 | 10,451 | 10,443 | 10,449 | 10,422 | 10,447 | – |
| 1.000 | 5,877 | 5,832 | 5,553 | 5,463 | 6,164 | 5,719 | 6,319 | 6,151 |
| 5.000 | 4,334 | 4,079 | 3,900 | 3,733 | 4,569 | 4,010 | 5,204 | 4,310 |
| 10.000 | 4,025 | 3,751 | 3,590 | 3,359 | 4,243 | 3,662 | 4,975 | 3,972 |
| **10.937** | **3,992** | 3,716 | 3,558 | 3,316 | 4,207 | 3,635 | 4,947 | 3,949 |

22 ölçümün hepsinde karma iyileşti. Eğitim ve doğrulama kaybı birbirine yakın: tek turda ezber beklenmez.
Son 1.000 adımdaki kazanç ~0,03. Sözlük farklı olduğu için V0.4'ün (8.192 BPE) kayıplarıyla doğrudan kıyaslanamaz.

## Örnek üretim (`ornek.py`, yerel GTX 1650, sıcaklık 0,8, top-k 40, tohum 17 ve 18)

Ayrıntı `ornekler.md`. 8 sohbet sorusu, 4 düz metin başlangıcı, ikişer örnek.

- Biçim öğrenildi: `UMAY:` rolü, selamlama, madde listesi, kalın başlık; Vikipedi'de "Kaynakça" ve kategori satırları;
  YouTube'da konuşma dili ("Merhaba arkadaşlar… görüyorsunuz").
- Cümleler çoğunlukla dil bilgisi açısından düzgün. İçerik sorudan kopuyor, bilgiler yanlış
  (başkent: "İstanbul", "Bursa"; Osmanlı → uydurma MÖ tarihleri).
- Tekrar döngüleri: ortalama 4-gram tekrarı sohbet %12,1, düz metin %24,1; en kötüleri %94 ("eşdeğeri, eşdeğeri…"),
  %38 ("burası, burası…"). Maskelenmiş numara kalıbı da üretiliyor ("0850 000 00 00").

## Yorum

100M parametre için 168M eğitim tokenı az (parametre başına ~1,7 token; bu boyutta genelde ~20 önerilir, ~2 milyar).
Model veri sınırında, kapasite sınırında değil. Bilgi ve konuya bağlılık için daha fazla ve çeşitli veri gerekiyor.
Tekrar döngüleri için örneklemede tekrar cezası denenebilir; bu eğitim değil, üretim ayarıdır.
