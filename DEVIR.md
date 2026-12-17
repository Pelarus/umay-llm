# Deney durumu

Eldeki doğrulanmış başlangıç kaydı 1.500 adım, 10.101.760 parametre. Önceden eğitilmiş ağırlık yok. 6 katman, 5 başlık, 320 gizli boyut, 256 bağlam, 8.192 BPE sözlüğü. Giriş ve çıkış ağırlıkları ortak. AdamW durumu kayıtlı. V0.3 genişletilmiş veri aşamasıdır. Modelin yeni veriyle uzun süre eğitildiği varsayılmamalı.

| Bölüm | Eğitim token sayısı |
|---|---:|
| Eski ve yeni Vikipedi | 243.707.935 |
| Sohbet ve talimatlar | 58.302.094 |
| DergiPark | 22.968 |
| Toplam | 302.032.997 |

Doğrulama için 3.173.236 token ayrıldı. 79.804 sohbet eğitimde. Eski kayıtta bulunan ilk 14.000 Vikipedi belgesi yeni derlemeden çıkarıldı. Eski doğrulama ayrı ölçülür. Her adım 16 × 256 tahmindir. 3 dizi sohbet, diğer 13 dizi ağırlıklı Vikipedi. Aralıklı olarak bir akademik dizi girer. Yaklaşık 73.739 adım toplam veri hacmine eşittir. Bu bir ezberleme eşiği değildir.

Karma hata yeni Vikipedi hatasının %60'ı ve sohbet hatasının %40'ıdır. Her 500 adımda ve hedefte ölçülür. Altı ölçüm boyunca iyileşme yoksa duraklar. Bu kural ezberlemeyi kanıtlamaz. metrics.csv içinde train_loss son ölçümden beri ortalama, grad_norm son güncellemenin kırpma öncesi normudur. Başlangıçta ikisi de boştur. Eğitim kaybı ile doğrulama kaybının örnek karışımları farklıdır.

## Sonraki deney

- 10.000 adımda aynı sorular ve aynı örnekleme ayarlarıyla son ve en iyi kayıtları karşılaştır. Sohbet ve Vikipedi ölçümlerini ayrı incele.
- Eğitim ve doğrulama eğrilerini çiz. Yeni sohbetlerde 4-gram tekrarını ve eğitimden alınan kısa başlangıçların devamında birebir eşleşme oranını, daha önce görülmemiş kontrol metinleriyle karşılaştır. Bu ölçümler henüz eklenmedi.
- Sohbet biçimi, dil bilgisi ve bağlam takibini ayrı değerlendir. Dropout veya yeni mimariyi yalnızca ayrı bir deney olarak değerlendir. Tam metin ön eğitiminden sonra asistan yanıtlarına odaklanan eğitim denenebilir.
- 75 bin, 150 bin ve 225 bin adımlar olası değerlendirme noktalarıdır. Ölçümler kötüleşirse sırf hedefi doldurmak için eğitimi sürdürme.
