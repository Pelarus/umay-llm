# UMAY · 1 milyar Türkçe eğitim tokenı

Eğitim için 1.000.000.000 token ve ayrı doğrulama için 4.816.347 token var. Bu sayım belge sonlarını içerir. Edebiyat toplamı 199.999.979 token. Sayım bir eğitim turu öncesindeki veri hacmidir.

| Bölüm | Eğitim tokenı | Yüzde |
|---|---:|---:|
| sohbet | 199.999.981 | 20.000 |
| deneme | 1.223.413 | 0.122 |
| bilgi | 193.583.372 | 19.358 |
| web | 406.416.668 | 40.642 |
| oyku | 65.477.311 | 6.548 |
| masal | 3.475.885 | 0.348 |
| roman | 128.414.412 | 12.841 |
| siir | 1.408.958 | 0.141 |

## Kaynak ve yöntem

- V0.5 için ayrılan kotaları kaldırarak Vikipedi, DergiPark, sohbet, talimat ve FineWeb Türkçe belgelerini mevcut yerel metinlerden yeniden kodladık. Eski eğitim paketlerini bu pakete ayrıca eklemeyin. V0.6 yeni sohbetleri bir kez yer alır.
- Şiir kaynağı beratcmn/turkish-poems-cleaned. Masallar umutphp/masallar ve ceyyyh/turkce_masallar_extended kaynaklarından gelir.
- denyser/Turkish_Books arşivinin ilk 1 GiB bölümünde biten eserler tarandı. Adaylar arasından başlıklarına göre seçilen kitaplar atif/kitaplar.jsonl dosyasında. Deneme grubunda felsefe, düşünce ve günlük, öykü grubunda roman parçaları da vardır. Tür etiketleri yaklaşık sınıflandırmadır. Tarama hataları kalabilir.
- Kısa öyküler umarigan/tinystories_tr çevirilerinden (59.999.941 token), roman bölümü ezfiez/turkish_novel kaynağından alınmıştır. İkinci kaynak yetişkin içeriği etiketi taşır. Anahtar kelime filtreleri güvenli içerik garantisi vermez. Edebiyat içinde çevirilerin ve sentetik öykülerin payı yüksektir.
- Ek sohbetler malhajar/OpenOrca-tr çevirilerinden gelir. Yeni web metinleri FineWeb-2 tur_Latn ikinci dosyasının ilk 900 satır grubundan seçildi. İndirme boyutunu sınırlamak için bu dosyanın ilgili bayt aralığı ve Parquet üst verisi kullanıldı.
- Kaynak kartları ve revizyonlar veri/atif altında. kaynak.json araştırılan adayları da içerir. İndirilen kaynak numaraları 0, 2, 4, 5, 6, 7, 8 ve tiny.json içindeki ek kaynaktır. Kaynak etiketleri tek tek eserlerin haklarını doğrulamaz. Yalnızca yerel çalışma için hazırlanan veri dışarıya paylaşılmadı.
- YouTube derlemi ve kanal dökümleri kullanılmadı. Genel web içeriğinde platforma atıf bulunabilir. Mevcut UMAY sözlüğü ve önceki ağırlıklar tarihsel olarak YouTube örnekleri görmüştür.
- Boşlukları normalleştirilmiş belge özetleriyle birebir tekrarlar kontrol edildi. Yakın tekrarlar, farklı baskılar, çeviri hataları ve kişisel bilgi kalabilir. V0.6 doğrulama bölümleri korundu. Yeni edebiyat kaynakları için ayrıca ayrılmış bir doğrulama kümesi yoktur.

## Kullanım

veri/meta.json eğitim ve doğrulama dosyalarını, token sayılarını ve SHA-256 özetlerini listeler. Dosyalar little-endian uint16, belge sonu 0, UMAY BPE sözlüğü 29.584 parçadır. Aynı klasörde çalışan aşağıdaki komut kaynak kopyaları yerindeyken paketi denetler.

~~~powershell
../.venv/Scripts/python -X utf8 paket.py --check
~~~

Bu bir veri paketidir. V0.5 eğiticisi sabit YouTube payı ve eski derlem imzası bekler. Yeni dağılım için veri yükleyicisi uyarlanmalı ve yeni deney klasörü kullanılmalıdır. Model eğitimi başlatılmadı.
