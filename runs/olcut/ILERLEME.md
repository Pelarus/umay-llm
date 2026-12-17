# UMAY ilerleme ölçütleri

Bu dosya `runs/olcut/olc.py` tarafından üretilir, elle düzenleme. Ham değerler `gecmis.csv`, her modelin sohbet
cevapları `cevaplar/` klasöründe. Yeni kayıt için `kayitlar.json`'a satır ekleyip betiği çalıştır.

| Ölçüt | V0.1 · 10M · 1.500 adım | V0.3 · 10M · 10.000 adım | V0.4 · 10M · 18.931 adım | V0.5 · 100M · 10.937 adım | Not |
|---|---:|---:|---:|---:|---|
| Parametre | 10M | 10M | 10M | 100M |  |
| Eğitim adımı | 1.500 | 10.000 | 18.931 | 10.937 |  |
| Görülen eğitim tokenı | 6M | 41M | 626M | 168M | kendi sözlüğüyle |
| Metin kaybı · Vikipedi | 2,094 | 1,504 | 1,264 | 1,173 | bit/karakter ↓ |
| Metin kaybı · Web | 2,340 | 1,800 | 1,408 | 1,294 | bit/karakter ↓ |
| Metin kaybı · Sohbet | 2,619 | 1,602 | 1,310 | 1,089 | bit/karakter ↓ |
| Metin kaybı · YouTube | 2,459 | 1,934 | 1,647 | 1,401 | bit/karakter ↓ |
| **Metin kaybı · ortalama** | **2,378** | **1,710** | **1,407** | **1,239** | bit/karakter ↓ |
| **Bilgi testi doğru** | **%14** | **%50** | **%41** | **%55** | 22 soru, şans %25 ↑ |
| Bilgi testi · doğru cevabın payı | %23 | %37 | %45 | %50 | şans %25 ↑ |
| **Dil bilgisi testi** | **%50** | **%70** | **%90** | **%95** | 20 cümle çifti, şans %50 ↑ |
| Sohbet · konu isabeti | %0 | %6 | %25 | %31 | 16 cevap ↑ |
| Sohbet · 4-gram tekrar | %1 | %9 | %7 | %8 | ↓ |
| Sohbet · döngüye giren cevap | %0 | %12 | %6 | %6 | tekrar > %30 ↓ |

↓ düşük olan iyi, ↑ yüksek olan iyi. Şans düzeyi rastgele seçimin beklenen sonucudur.

## Ölçütler

- **Metin kaybı (bit/karakter):** Hiçbir modelin eğitimde görmediği sabit metinlerde (alan başına 40 belge, en çok
  3.000 karakter, `metinler.jsonl`) karakter başına ortalama şaşkınlık. Sözlükten bağımsızdır, farklı sözlükleri
  kıyaslamanın doğru yoludur. Metin, modelin kendi bağlam uzunluğunda pencerelere bölünür (10M: 256, 100M: 1.024 token);
  uzun bağlamın getirdiği avantaj da ölçüme dahildir.
- **Bilgi testi:** "Türkiye'nin başkenti …" gibi 22 cümle, dört seçenek. Model tam cümle olasılığı en yüksek seçeneği
  seçer. "Doğru cevabın payı", dört seçenek arasında doğru cevaba verilen ortalama olasılıktır.
- **Dil bilgisi testi:** Biri doğru biri hatalı 20 cümle çifti (zaman, şahıs, ünlü uyumu, hal eki, olumsuzluk).
  Model doğru cümleye daha yüksek olasılık veriyorsa doğru sayılır.
- **Sohbet:** 8 soru × 2 tohum, sıcaklık 0,8, top-k 40, en çok 400 karakter. Konu isabeti, cevapta beklenen anahtar
  kelimenin (ör. başkent sorusunda "Ankara") geçmesidir; kaba bir ölçüttür, cevabın doğruluğunu tam göstermez.
  Tekrar, cevaptaki kelime 4-gramlarının kendini tekrar etme oranıdır.

Testler küçüktür: bilgi testinde bir soru 4,5, dil bilgisinde bir çift 5, sohbette bir cevap 6,25 puan oynatır.
Küçük farkları gürültü say. Test metinleri ve soruları hiçbir eğitim verisine eklenmemelidir.
