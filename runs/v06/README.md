# UMAY V0.6 Türkçe veri paketi

Bu klasör yalnız veri hazırlığı içindir. V0.5 metin ve sohbet dosyaları, eski doğrulama bölümleri ve 29.584 parçalık UMAY sözlüğü korunur. YouTube derlemi, kanal listeleri, sesler ve altyazılar eklenmez. V0.5 ağırlıkları ile sözlüğünün geçmişinde YouTube örnekleri vardır. Genel web metinlerinde platforma atıf bulunabilir.

## Yeni kaynaklar

- [Turkish Daily Dialogues 5K](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k) günlük senaryolardan üretilmiş sentetik diyaloglar. Özgün eğitim ve doğrulama ayrımı korunur. Test bölümü indirilmez.
- [Turkish Chat SFT v4](https://huggingface.co/datasets/serhatkagans/turkish-chat-sft-v4) sentetik sohbetler. Araç çağrıları ve düşünme bölümleri elenir.
- [Turkish Alpaca](https://huggingface.co/datasets/TFLai/Turkish-Alpaca) Türkçe talimatlar ve yanıtlar.

Son iki kaynağın ilk kullanıcı mesajının SHA-256 özetine göre yaklaşık yüzde bir doğrulama ayrılır. Aynı açılışın bölümler arasında geçişi engellenir. Boşluklar normalleştirilerek birebir belgeler ve eski sohbetlerle çakışan açılışlar elenir. Benzer cümleler, yanlış yanıtlar ve kişisel bilgiler kalabilir. Kaynak kartları ve eski atıflar veri/atif klasöründedir. Sürümler, sayımlar ve özetler veri/meta.json içindedir.

## Yeniden üretme

runs/v06 klasöründe PowerShell ile çalıştırılır. Yerel V0.5 dosyaları gerekir.

~~~powershell
../.venv/Scripts/python indir.py
../.venv/Scripts/python hazirla.py
../.venv/Scripts/python kontrol.py
~~~

İkili dosyalar little-endian uint16 biçimindedir. Yeni sohbetlerde 0 belge sonudur. Yalnız yeni örnekler için yeni_sohbet_train.bin ile yeni_sohbet_val.bin kullanılır. V0.5 eğitim kodu sabit YouTube oranı ve derlem imzası bekler. Bu paketi kullanmak için ayrı bir veri yükleyici yapılandırması gerekir. Eski kayıtların denetimleri değiştirilmedi.
