# UMAY V0.3 (10M) · yerel ve Colab kullanımı


## Yerel kullanım

Python 3.11 veya 3.12 ile proje kökünde çalıştır.

~~~sh
python -m venv .venv
~~~

Linux veya macOS'ta `source .venv/bin/activate`, Windows PowerShell'de `.venv\Scripts\Activate.ps1` komutuyla ortamı etkinleştir. PyTorch için CUDA kullanacaksan uyumlu sürümü seç. CPU testinde torch 2.8.0+cpu kullanıldı.

~~~sh
python -m pip install -r requirements.txt
python umay.py check
python umay.py smoke --device cpu
python umay.py eval
python umay.py generate --prompt "Bugün üniversiteye ilk kez gittim."
~~~

check orijinal iki dosyanın SHA-256 değerini, veri boyutlarını ve ağırlıkları kontrol eder. smoke geçici dizinde bir eğitim adımı ve yeniden yükleme yapar. Hız için tek doğrulama grubu kullanır. eval her alan için beş grup kullanır. İki ölçümün değerlerini doğrudan kıyaslama. generate örnekleme yapar, içerik hatalı olabilir.

## Kalıcı eğitim

CUDA'lı ortamda ilk hedef için aşağıdaki komutu çalıştır. Hedef toplam adımdır. Sonraki çağrıda hedefi artırarak devam et.

~~~sh
python umay.py train --target 10000 --device cuda
~~~

Varsayılan sıra runs/v03/son.pt, ardından runs/v03/en_iyi.pt ve son olarak assets/UMAY_01.pt. Daha yeni bir Colab kaydın varsa boş bir çalışma klasörü seç. Aşağıdaki örnek hedefi kayıt adımından büyük bir değere ayarla.

~~~sh
python umay.py check --checkpoint son.pt
python umay.py train --checkpoint son.pt --out runs/devam --target 20000 --device cuda
python umay.py eval --out runs/devam
~~~

Devamında yalnızca aynı --out seçeneğini kullan. Bir önceki çalışmanın en iyi kaydı farklı bir dosyadaysa onu ayrıca sakla. Son kayıttan geçmiş en iyi ağırlıklar geri üretilemez. Eğitim yarıda kesilirse son kayıt sonrasındaki adımlar kaybolur. Komut açıkça CPU ile de çalışır, uzun eğitim çok yavaş olabilir.

## Colab

1. Google Drive ana dizininde UMAY klasörü oluştur. assets içindeki UMAY_01.pt ve UMAY_Derlem.zip dosyalarını buraya kopyala.
2. notebooks/UMAY_03.ipynb dosyasını Colab'a yükle. GPU seç. Yalnızca sayım için EGIT kutusunu kapat. Tümünü çalıştır ve Drive'ı bağla.
3. Defter önce UMAY/v03, sonra UMAY/v02 kayıtlarını arar. Kayıt yoksa 1.500. adımdan başlar. Varsayılan üst sınır 1.000.000. İlk deneme için HEDEF satırını 10000 yapabilirsin.
4. Sonuçlar UMAY/v03 altındadır. Yerel Python ile Drive otomatik senkronize edilmez. Geçişte son.pt ile varsa en_iyi.pt dosyalarını aynı çalışma klasörüne taşı.

## İçerik ve lisans

notebooks altındaki 01 ve 02 önceki aşamaların arşividir. Güncel defter 03'tür. Model kaydı ilk Vikipedi verisini de içerir. Derlem içindeki KAYNAKLAR.txt, atif.json, URL listeleri, lisans ve NOTICE belgelerini sakla. Kaynaklar arasında Marul-SFT-TR by Ahmet Karakuş (Marul AI), SoAp9035, cisimcik, Türkçe Vikipedi katkıcıları ve üç DergiPark makalesi bulunur. Sohbetlerde sentetik metinler vardır. Kişisel veri filtreleri sınırlıdır. Yayın öncesinde kaynakların paylaşım koşullarını incele.
