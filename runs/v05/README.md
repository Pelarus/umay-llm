# UMAY 100M · V0.5

Bu paket sıfırdan Türkçe ön eğitim içindir. Modelde **100.000.000 eğitilebilir parametre**, 8 Transformer katmanı, 14 dikkat başlığı, 896 gizli boyut, 3.264 ara boyut ve 1.024 tokenlık bağlam var. Giriş ve çıkış ağırlıkları ortak. 29.584 parçalık ByteLevel BPE sıfırdan öğrenildi. Girdi olarak metin kullanılır.

## Colab’da başlatma

1. **UMAY_100M.zip** dosyasını açmadan kendi Google Drive alanında **UMAY** klasörüne koy. Aynı pakete ait **UMAY_100M.ipynb** dosyasını Colab'da açıp T4 veya daha büyük bir GPU seç.
2. İlk denetimde **EGIT** kutusunu kapalı bırak. Defter arşiv özetini, veri dosyalarını, sözlüğü ve modeli kontrol eder.
3. Eğitimi başlatmak için **EGIT** kutusunu işaretleyip tümünü çalıştır. İlk toplam hedef 10.000 adım. Bellek yetmezse **MIKRO** değerini 3'ten 1'e indir. Bu ayar her güncellemede kullanılan 15 dizinin sayısını değiştirmez.
4. Son ve en iyi kayıtlar ile metrics.csv kendi Drive alanındaki **UMAY/v05_100m** klasörüne yazılır. Bağlantı kesilirse aynı defteri yeniden çalıştır. Son kayıttan sonraki kaydedilmemiş adımlar yeniden yapılır. AdamW durumu dahil bir kayıt yaklaşık 1,2 GB yer tutar. Geçici kopyalar için de yer bırak.

## Eğitim verisi

| Kaynak | Eğitim tokenı | Pay | Adım başına 1.024 tokenlık dizi |
|---|---:|---:|---:|
| Vikipedi, DergiPark, Vikikaynak ve Türkçe web | 100.792.320 | %60 | 9 |
| Türkçe sohbet ve talimatlar | 33.597.440 | %20 | 3 |
| Türkçe YouTube konuşmaları | 33.597.440 | **%20** | **3** |
| Toplam | **167.987.200** | **%100** | **15** |

Paylar eğitimde tahmin edilen tokenlar üzerinden hesaplanır. Belge sonları sayılır. Doğrulama dosyaları ayrı tutulur. Kaynak kodları, token sayıları, dosya özetleri ve doğrulama sayıları **veri/meta.json** içindedir. Token kimlikleri little-endian uint16 olarak saklanır. Kimlik 0 belge sonudur.

Önce YouTube metinlerinin tamamı kodlandı. Son eksik bloktaki 318 token çıkarıldı. İlk iki gruptan bu hacme uygun miktarda metin örneklendi. Eski derlemlerin geri kalanı korunuyor. 10.000 adımda 153.600.000 tahminin 30.720.000'i YouTube'dan gelir. Her kaynak kendi içinde tekrarsız karıştırılır. İlk 10.936 adımda hiçbir blok yeniden seçilmez. Bu, metinler arasında benzer cümle bulunmadığını göstermez. Uzun eğitim için yeni, çeşitli veri eklemek gerekir.

## YouTube kaynakları

| Derlem | Eğitim videosu | Doğrulama videosu | Eğitim tokenı | YouTube içindeki pay | Seçim |
|---|---:|---:|---:|---:|---|
| [TurkVideoSum](https://huggingface.co/datasets/emirunlu26/turkish-youtube-text-summarization) | 513 | 65 | 1.316.963 | %3,92 | YouTube Türkiye kanalları, yalnızca video metni |
| [atasoglu, YODAS Türkçe](https://huggingface.co/datasets/atasoglu/yodas-tr-whisper-labels) | 13.434 | 226 | 15.319.279 | %45,60 | Kaynağın kabul ettiği Türkçe dökümler, zaman sırasıyla |
| [ESPnet YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1) | 8.964 | 198 | 16.961.198 | %50,48 | Hem altyazı hem yükleyen dil etiketi tr |
| Toplam | 22.911 | 489 | 33.597.440 | %100 | |

Türkiye ölçütü ilk kaynakta doğrudan kanal seçimine, diğerlerinde Türkçe konuşma ve dil etiketlerine dayanır. Tüm kanalların fiziksel konumu veya izleyici ülkesi doğrulanamadı. YODAS 3.1 anonim video kimliği sağlar. Bu kimliklerin farklı veri kümelerindeki aynı videolarla eşleşmesini tam olarak kontrol etmek mümkün değil.

İlk iki kaynağın eğitim ve doğrulama ayrımı korundu. Test bölümleri kullanılmadı. YODAS 3.1'de video kimliği özetine göre yaklaşık %2 doğrulama ayrıldı. Aynı kimlik iki bölümde yer almaz. Tekrar eden metinler, müzik işaretleri ve bazı tanıtım kalıpları ayıklandı. E-posta, bağlantı ve bazı uzun numaralar maskelendi. Otomatik dökümlerde yazım hatası, eksik noktalama, kişisel bilgi veya yakın tekrar kalabilir. Konuşmalar düz metindir. Video veya ses dosyası, yabancı model ağırlığı ya da harici sözlük kullanılmadı.

Kaynak revizyonları, dosya özetleri ve video kayıtları **veri/atif** klasöründe. TurkVideoSum kartı Apache 2.0, Atasoğlu dökümleri CC BY 3.0, ESPnet 3.1 kartı CC BY 4.0 ve asıl içerik CC BY 3.0 belirtir. YODAS atfı Xinjian Li, Shinnosuke Takamichi, Takaaki Saeki, William Chen, Sayaka Shiota ve Shinji Watanabe, *YODAS: YouTube-Oriented Dataset for Audio and Speech*, ASRU 2023. Kişisel deney için hazırlanan bu paketi yayımlamadan önce kaynakların koşullarını ayrıca incele.

## Sözlük ve ölçüm

Yeni sözlük V0.3 ve YouTube eğitiminden seçilmiş 50.033.879 karakterle öğrenildi. Doğrulama belgeleri ve test verileri sözlük eğitiminde kullanılmadı. BPE öncesinde NFC normalizasyonu uygulanır. V0.4'teki 18.931 adımlık 10M kayıt ve 8.192'lik sözlük kendi sürümlerinde çalışır. Bu modelin eğitimi 0'dan başlar. V0.4 adımını veya optimizer durumunu devralmaz.

| Aynı doğrulama metinleri | 8.192 BPE | 29.584 BPE | Token azalması |
|---|---:|---:|---:|
| Vikipedi | 2.563.081 | 2.080.129 | %18,84 |
| Sohbet | 604.797 | 443.764 | %26,63 |
| YouTube | 1.001.371 | 731.407 | %26,96 |

Bu ölçüm belge sonlarını ve ek V0.4 kaynaklarını dışarıda bırakır. İki sözlükte de aynı metinler kullanıldı. Token azalması modelin yanıt kalitesini ölçmez. Farklı sözlüklerin token başına kayıpları da doğrudan kıyaslanamaz.

## Eğitim ve karşılaştırma

Yerel komut ve Colab aynı umay.py ve model.py dosyalarını çalıştırır. V0.3'teki 16 × 256 yerine 15 × 1.024 tahmin kullanılır. AdamW tepe öğrenme hızı 0,0003, ısınma 300 adım, gradyan kırpma sınırı 1. Her 500 adımda ve hedefte alan başına sabit tohum 7 ile 20 × 1.024 doğrulama tahmini ölçülür. Karma kayıp %32 yeni Vikipedi, %28 ek metin, %13 ilk sohbet, %7 ek sohbet ve %20 YouTube'dur. Eski Vikipedi ayrıca ölçülür. Altı ölçümde iyileşme olmazsa eğitim durur. 1.000.000 adım yazılımsal üst sınırdır.

10.000 adımda son ve en iyi kaydın ayrı alan kayıplarını, eğitim eğrisini, aynı sorulardaki yanıtlarını, tekrarları ve bağlam takibini incele. Eğitim tüm tokenlara kayıp uygular. Yalnız asistan yanıtlarını hedefleyen ince ayar ayrı deneydir.

## Yerel denetim

Bu klasörde Python 3.12, PyTorch 2.8, NumPy ve tokenizers 0.23.3 ile çalıştırılabilir. Proje kökünde kurulu ortamı kullanmak için önce runs/v05 klasörüne geç.

~~~powershell
& ../.venv/Scripts/python.exe umay.py check
& ../.venv/Scripts/python.exe -m unittest -v test_umay
& ../.venv/Scripts/python.exe umay.py smoke --device cpu --micro 1
~~~

Geçici test 5 × 128 tahminle bir güncelleme yapar, alan başına 1 × 128 doğrulama tahmini ölçer, geçici kaydı açarak ağırlıkları sınar. Kalıcı eğitim komutu uygun CUDA cihazında aşağıdaki gibidir.

~~~sh
python umay.py train --device cuda --target 10000 --micro 3
~~~
