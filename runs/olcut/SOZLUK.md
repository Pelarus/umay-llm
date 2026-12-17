# Sözlük karşılaştırması

`runs/olcut/sozluk.py` üretir. Metinler `metinler.jsonl` (hiçbir sözlüğün eğitiminde yok, alan başına 40 belge).
İki sözlük de ByteLevel BPE, NFC normalizasyonu, tek özel token `<|son|>`; bilinmeyen karakter oluşmaz.

## Verimlilik

| Ölçüt | Eski · 8.192 (V0.1–V0.4) | Yeni · 29.584 (V0.5) | Değişim |
|---|---:|---:|---:|
| Karakter/token · Vikipedi | 3,51 | 4,33 | %+23 |
| Karakter/token · Web | 3,56 | 4,55 | %+28 |
| Karakter/token · Sohbet | 3,22 | 4,43 | %+37 |
| Karakter/token · YouTube | 3,69 | 5,04 | %+37 |
| Karakter/token · Tümü | 3,47 | 4,58 | %+32 |
| Token/kelime · Tümü | 1,80 | 1,32 | %-27 |
| Tek tokenlık kelime · Tümü | %49 | %75 | +26 puan |
| Bağlamın kapsadığı metin | 256 token ≈ 889 karakter | 1024 token ≈ 4.685 karakter | ×5,3 |

## Sözlük içeriği

| | Eski · 8.192 (V0.1–V0.4) | Yeni · 29.584 (V0.5) |
|---|---:|---:|
| Toplam parça | 8.192 | 29.584 |
| Boşlukla başlayan tam kelime | 4.596 | 19.643 |
| Türkçe harf içeren parça | 2.716 | 10.622 |

## Örnek bölünmeler

| Kelime | Eski · 8.192 (V0.1–V0.4) | Yeni · 29.584 (V0.5) |
|---|---|---|
| gidiyorum | gid·iy·orum | gidiyorum |
| üniversiteye | üniversit·eye | üniversiteye |
| kitaplarımızdan | kitapları·m·ız·dan | kitap·larımızdan |
| İstanbul'da | İstanbul·'d·a | İstanbul·'d·a |
| arkadaşlarımla | arkadaş·ları·m·la | arkadaşlarım·la |
| öğretmenlerimizden | öğretmen·ler·imiz·den | öğretmen·lerimizden |
| dirençlerin | diren·ç·lerin | direnç·lerin |
| fotosentez | fot·os·ent·ez | fotosentez |
| Cumhuriyeti | Cumhuriyeti | Cumhuriyeti |
| Merhaba arkadaşlar, | Mer·h·aba·arkadaş·lar·, | Merhaba·arkadaşlar·, |
| geliyorsunuz | gel·iyor·sun·uz | geliyor·sunuz |
| anlayamadım | anlay·am·ad·ım | anlayamadım |
| Çekoslovakyalılaştıramadıklarımızdan | Çek·os·lov·ak·yal·ıl·aştır·am·adıkları·m·ız·dan | Çekoslovak·yal·ılaştır·amadık·larımızdan |
