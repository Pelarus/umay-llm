# UMAY 100M · 1 milyar token ile ön eğitim

## Colab kullanımı

1. UMAY_100M_1B.zip dosyasını açmadan Drive ana dizinindeki UMAY klasörüne koy. Kayıtlar ve geçici kopyalar için ZIP dışında en az 4 GB boş yer bırak.
2. UMAY_100M_1B.ipynb dosyasını Colab’a yükle. T4 veya daha büyük bir GPU seç. İlk çalıştırmada EGIT kapalıyken tüm hücreleri çalıştır. ZIP özeti, veri, sözlük ve model denetlenir.
3. EGIT kutusunu aç ve tümünü çalıştır. HEDEF 65.105 adımdır. Daha düşük değerler otomatik yükseltilir. 10.000. adımda eğitim devam eder. Bağlantı kesilirse aynı ayarlarla yeniden çalıştır. Kayıtlar UMAY/v06_1b altında son.pt, en_iyi.pt ve metrics.csv dosyalarına yazılır. Her 500 adımda ve hedefte kayıt alınır. MIKRO varsayılanı 3, bellek yetmezse 1 seçilebilir.
4. Bir tam tur 65.105 adım, üst sınır 1.000.000. Altı ölçüm üst üste iyileşmezse eğitim ancak ilk tur tamamlandığında durabilir. Son hücre son ve en iyi kayıtları ölçer, son.pt üzerinden örnek üretir. en_iyi.pt daha erken bir adıma ait olabilir. İlk turun sonunda metrics.csv içinde tokens değeri 1000000000 olur.

## Başlangıç ve devam

Varsayılan olarak model sıfırdan eğitilir. 100 milyon parametreli mimari ve UMAY'ın 29.584 parçalı BPE sözlüğü değişmedi. Önceki sözlük eğitiminde YouTube örnekleri de vardı. Yeni derlem YouTube kanal verisini içermez.

V05_AKTAR seçeneği mevcut UMAY/v05_100m/en_iyi.pt içinden yalnız ağırlıkları alır. Önceki model YouTube örnekleri de gördü. Yeni adım sayacı sıfırdan, yeni AdamW durumu ve yeni doğrulama geçmişiyle başlar. Çıktılar UMAY/v06_1b_aktarim altında tutulur. Devam ederken aynı seçimi koru. Yeni deney kaydı varsa önce son.pt, yoksa en_iyi.pt yüklenir. Bu durumda iyileştirici ve adım da geri gelir.

## Örnekleme ve ölçüm

Yerel ve Colab sürümleri aynı umay.py ve model.py dosyalarını çalıştırır. Belge sonları dahil 1 milyar hedef token, meta.json sırasıyla birleştirilen eğitim dosyalarından gelir. Her turda 976.562 tam blok sabit tohumla tekrarsız karıştırılır. Son 512 token turun sonunda kalır. İlk 65.104 adımda 15 × 1.024, son adımda 2.560 geçerli tahmin yapılır. Dolgu kayba girmez.

Karma doğrulama puanı %30 wiki, %30 ek_metin, %15 chat, %15 ek_chat ve %10 yeni_sohbet kaybıdır. Doğal sohbet hedefi için sohbet ağırlığı %40 tutuldu. Eski Vikipedi ayrıca ölçülür. Edebiyata özel doğrulama yoktur. Puanı V0.5 karma kaybıyla doğrudan kıyaslama. Alan başına tohum 7 ile 20 × 1.024 tahmin ölçülür. train_loss son ölçümden beri ortalama, grad_norm son güncellemenin kırpma öncesi normudur.

## Yerel kontroller

~~~sh
python umay.py check
python test_umay.py
python umay.py smoke --device cpu
~~~

Derlem ve kaynak notları README.md içindedir. ZIP yalnız kod, belgeler ve veri içerir. Ağırlıklar ayrıca saklanır.
