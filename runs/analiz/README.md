# UMAY değerlendirme aracı

Tüm komutlar proje kökünden PowerShell ile çalışır. Kurulan ortam Python 3.12.14 ve PyTorch 2.8.0+cpu kullanıyor. Aracın ek bağımlılığı yok. Başka makinede kökteki requirements.txt yeterli. Bu ortamda CUDA eğitimi açılmadı.

```powershell
$python = ".\runs\.venv\Scripts\python.exe"
& $python -m runs.analiz
& $python -m unittest runs.analiz.test_analiz -v
```

Her çalıştırma `runs/raporlar` altında ayrı bir klasörde çevrimdışı `rapor.html` ve makineyle okunabilir `sonuc.json` oluşturur. Kayıtları, eğitim geçmişini ve veri dosyalarını yalnızca okur. HTML içinde sorulara tıklayarak yanıtları açabilirsin. Modelin ürettiği metinler yanlış veya kişisel bilgi içerebilir. Raporları yerelde tut. Kod da proje talimatı gereği Git'in yok saydığı `runs/analiz` içinde. Temizlik yaparken bu klasörü koru.

## İlk karşılaştırma

10.000. adımda aynı eğitimden gelen son.pt, en_iyi.pt ve varsa günlükleri aynı klasörde tut. Varsayılan klasör `runs/v03`. İki kayıt da varsa araç ikisini aynı sorular, tohumlar ve belge pencereleriyle ölçer. Tek kayıt varsa onu, ikisi de yoksa assets/UMAY_01.pt dosyasını kullanır. Farklı çalışma klasörlerinden kayıtları elle seçmek için --checkpoint tekrarlanabilir.

```powershell
& $python -m runs.analiz --out runs/v03
& $python -m runs.analiz --checkpoint assets/UMAY_01.pt --checkpoint runs/v03/son.pt --checkpoint runs/v03/en_iyi.pt
& $python -m runs.analiz --graphs-only --out runs/v03
& $python -m runs.analiz --graphs-only --csv runs/v03/olcum.csv
```

--out girdi klasörüdür. --report ile runs altında yeni bir çıktı klasörü seçilebilir. --graphs-only model açmaz. Python metrics.csv ve Colab olcum.csv aynı klasördeyse ayrı çizilir. Aynı adımın son dolu değerleri kullanılır. Başlangıçtaki boş eğitim kaybı ve gradyan normu sıfır kabul edilmez. Colab yalnızca doğrulama kayıplarını sağlar.

## Sonuçları okuma

- Kayıp ölçümleri her alan ve bölüm için 7 tohumuyla 5 × 16 × 256 tahmin kullanır. JSON içindeki kayıp çiftinin ilk değeri eğitim, ikincisi doğrulamadır. Karma kayıp yeni Vikipedi ve sohbet doğrulama kayıplarının %60 ve %40 ağırlıklı ortalamasıdır. Günlükteki train_loss farklı karışımla ve güncellenen ağırlıklarla hesaplanır.
- Birebir devam için her alanda 32 eğitim ve 32 kontrol belgesi seçilir. Her belgeden rastgele bir konumda 24 token verilip sıradaki 16 token sınanır. Belge sınırı aşılmaz. Kontrol hedefi tüm eğitim bölümlerinde, DergiPark dahil, taranır. Tam kopyalar elenir. Yakın kopyalar kalabilir. İlk hataya kadar her konumda en olası token sayılır. JSON yalnızca toplu istatistik ve örnek kümesinin özet değerini saklar. --samples ile örnek sayısı artırılabilir.
- Doğrulama kaybı artarken aynı alanın eğitim kaybı düşüyorsa ve eğitim devamları kontrollere göre daha sık aynen üretiliyorsa örnek sayısını artırarak araştır. Eğitim bölümünde yer almak o pencerenin daha önce modele gösterildiğini kanıtlamaz. Özellikle ilk 1.500 adımda yeni derlem için bu varsayımı yapma.
- Sekiz sohbet ve on iki iki turlu bağlam sorusunda her soru için ayrı üreteç kullanılır. Tohum 17 artı sıfırdan başlayan soru sırasıdır. En olası 40 token arasından 0,8 sıcaklıkla en çok 72 token üretilir. --seed ve --length ile ayarlanır. Karşılaştırmada cihaz ve yazılım sürümünü sabit tut.
- Tekrar için yalnızca ilk yanıt kullanılır. Her yanıttaki dört kelimelik ve dört tokenlık pencerelerin ilk kullanımdan sonraki tekrarları sayılır. Payda tüm uygun pencerelerin toplamıdır. Payda sıfırsa sonuç boş kalır. Harfler Türkçe kurallarıyla küçültülür. BPE için üretilen tokenlar, yeni rol etiketi görülürse kesilmiş yanıtın UMAY ile yeniden kodlanmış hali kullanılır.
- Biçim testi dolu bir yanıttan sonra son tokenı veya yeni kullanıcı sırasını arar. Bağlam sorularında beklenen kelime bulunmalı ve karşı seçenek geçmemelidir. Dil bilgisi testinde aynı iki devam ters bağlamlarda karşılaştırılır. Bir çifti iki yönde de çözmek, hep aynı seçeneği tercih etmekten daha güçlü bir işarettir. Bu küçük testler doğallık puanı vermez. Örnekleri ayrıca anlam, tutarlılık ve Türkçe akıcılık yönünden oku.
