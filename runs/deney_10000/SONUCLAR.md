# UMAY · 10.000 adım

Colab Tesla T4 üzerinde `UMAY_01.pt` kaydının 1.500. adımından devam edildi. 8.500 güncellemede 34.816.000 token tahmini yapıldı. Model, sözlük, veri ayrımı ve eğitim algoritması korunuyor. Colab, PyTorch 2.14.1+cu130 ile çalıştı. [Defter](https://colab.research.google.com/drive/12mQdh8Tvc0un-Gqxh5Yh3J1mCSKsEKFu) ve [Drive kayıtları](https://drive.google.com/drive/folders/1jEMc75Nov7iIJOwa5Mo7cu1w-wEbX9WZ) ayrı tutuldu.

## Hangi kaydı kullanmalı?

`son.pt` ve `en_iyi.pt` 10.000 adımdadır. Tüm model tensörleri eşit ve iki test sonucu aynıdır. Sonraki eğitim için bu klasördeki `son.pt` kullanılabilir. İlk karşılaştırma kaydı `assets/UMAY_01.pt` ve varsayılan kayıt seçimi korunmuştur. Bu klasördeki dosyaları sabit tutmak için ileride yeni bir eğitim yapılırsa boş bir çıktı klasöründe `--checkpoint runs/deney_10000/son.pt` ile başlanabilir.

## Aynı koşullarda ölçüm

[Karşılaştırma raporu](../raporlar/deney-10000/rapor.html) ve [JSON](../raporlar/deney-10000/sonuc.json) üç kayıt için yeniden üretilmiştir. CPU üzerinde Python 3.12.14 ve PyTorch 2.8.0+cpu kullanıldı. Alan başına 5 × 16 × 256 doğrulama tahmini, kayıp tohumu 7. Serbest üretimde 20 sabit soru, ilk tohum 17, sıcaklık 0,8, en olası 40 token ve 72 token sınırı kullanıldı.

| Ölçüm | 1.500 | 10.000 |
|---|---:|---:|
| Karma doğrulama kaybı | 5,3918 | 3,4973 |
| Sohbet doğrulama kaybı | 5,8294 | 3,6162 |
| Yeni Vikipedi doğrulama kaybı | 5,1001 | 3,4180 |
| Eski Vikipedi doğrulama kaybı | 5,0526 | 3,9995 |
| Tur biçimi | 0/20 | 10/20 |
| Dil bilgisi | 11/20 | 12/20 |
| İki yönü doğru dil bilgisi çifti | 1/10 | 2/10 |
| Bağlamda beklenen anahtar kelime | 0/12 | 2/12 |
| Dört kelimelik tekrar | 0/387 | 0/400 |
| Dört tokenlık tekrar | 15/1.380 | 40/1.053 |

Karma doğrulama kaybı 17 ölçüm aralığının tamamında azaldı. Yanıtlar daha sık uygun yerde duruyor. İçerik hâlâ çoğunlukla sorudan kopuyor. Örneğin seri direnç sorusuna bir hesaplama kuralı verilmedi. Bağlamdaki iki anahtar kelime isabeti de tutarlı yanıt üretildiğini göstermiyor. Kısa token dizilerinin daha sık tekrarlanmasını izlemek gerekiyor. Her kayıtta 24 tokenlık başlangıçtan sonra 16 tokenın tümüyle eşleştiği eğitim ve kontrol örneği sayısı ayrı ayrı 0/96. Bu küçük örneklemle ezberleme dışlanamaz.

## Yerel kullanım

Proje kökünde PowerShell ile çalıştırılır. İkinci komut doğrudan bu kaydı kullanır.

```powershell
$python = ".\runs\.venv\Scripts\python.exe"
& $python umay.py generate --out runs/deney_10000 --device cpu --prompt "Bugün okul nasıl geçti?"
& $python -m runs.analiz --out runs/deney_10000 --checkpoint assets/UMAY_01.pt --checkpoint runs/deney_10000/son.pt --checkpoint runs/deney_10000/en_iyi.pt --device cpu
```
